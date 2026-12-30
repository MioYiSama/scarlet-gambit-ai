"""Stage 2 PyTorch Lightning Pipeline (`LightningModule` + `Trainer`):
Search-Guided Expert Iteration / Distillation + Targeted Weak-Character Fine-Tuning
+ Offline Test-Time Deep Search (Neural-Guided SO-ISMCTS + Value-Guided Shop Tree Search).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.eval_bench import (
    BENCH_SEED_BASE,
    CHAR_NAMES,
    evaluate_policy_600,
    format_report_table,
    save_report,
    summarize_outcomes,
)
from scarlet_gambit_ai.model import ScarletGambitNet, count_parameters, unpack_obs_dict
from scarlet_gambit_ai.ppo import (
    DummyValLoader,
    RolloutMinibatchLoader,
    compute_episode_targets_for_rollout,
    load_model_from_checkpoint,
    stack_rollout_obs,
)


@dataclass
class Stage2Config:
    init_ckpt: str = "runs/stage1_ppo/ckpt_stage1_best.ckpt"
    run_dir: str = "runs/stage2_distill"
    seed: int = 1234
    d_model: int = 224
    n_layers: int = 4
    n_heads: int = 8

    # Search-guided expert iteration
    num_envs: int = 64
    rollout_steps: int = 48
    distill_iters: int = 20
    distill_epochs: int = 3
    minibatch_size: int = 512
    lr: float = 1.5e-4
    # Lightweight Rust search teacher config (runs in parallel on 24 threads)
    teacher_play_sims: int = 48
    teacher_shop_rollouts: int = 4
    teacher_shop_refresh: int = 6
    teacher_shop_leaves: int = 16

    # Targeted weak-character fine-tuning
    finetune_iters: int = 10
    finetune_lr: float = 8e-5
    max_grad_norm: float = 0.8


@torch.no_grad()
def evaluate_neural_deep_search(
    model: ScarletGambitNet,
    device: torch.device,
    label: str = "Neural_SOISMCTS_ShopTree",
    seeds_per_char: int = 100,
    play_sims: int = 160,
    shop_rollouts: int = 6,
    shop_refresh_samples: int = 10,
    shop_max_leaves: int = 20,
    time_budget_ms: int = 0,
    batch_games: int = 96,
) -> dict[str, Any]:
    """Run fixed Tier VIII benchmark (up to 600 games) using Hybrid Neural-Guided SO-ISMCTS +
    Value-Guided Shop Tree Search with batched GPU Critic V_R24 leaf evaluation & pointer Top-K discard beam!"""
    was_training = model.training
    model.eval()
    t0 = time.time()

    all_specs = []
    for ch in range(6):
        for s in range(seeds_per_char):
            all_specs.append((ch, 8, BENCH_SEED_BASE + s))

    all_outcomes: list[dict[str, Any]] = []
    total_steps = 0

    for chunk_start in range(0, len(all_specs), batch_games):
        chunk = all_specs[chunk_start : chunk_start + batch_games]
        b = len(chunk)
        env = _core.PyVecEnv(b, 7777 + chunk_start, 8, 8, 1.0)
        env.reset_exact(chunk)
        done_set = set()

        for _ in range(1200):
            if len(done_set) >= b:
                break

            raw = env.get_obs()
            obs = unpack_obs_dict(raw, device)
            is_shop = obs["is_shop"].cpu().numpy()

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                bb = model.encode(obs)
                vals = model.value_heads(bb.global_ctx)
                v_r24 = torch.sigmoid(vals["v_r24_logit"]).float().cpu().tolist()
                play_t_probs = F.softmax(model.play_type_logits(bb, obs), dim=-1).float()
                cand_probs = F.softmax(model.play_cand_logits(bb, obs), dim=-1).float()
                shop_probs = F.softmax(model.shop_logits(bb, obs), dim=-1).float().cpu().tolist()

            play_cand_priors: list[list[tuple[int, float]]] = []
            extra_discards: list[list[tuple[int, float]]] = []

            play_t_cpu = play_t_probs.cpu().numpy()
            cand_p_cpu = cand_probs.cpu().numpy()
            cand_v_cpu = obs["cand_valid"].cpu().numpy()
            hand_mask_bool = obs["hand_mask"] > 0

            for i in range(b):
                if i in done_set or is_shop[i] > 0:
                    play_cand_priors.append([])
                    extra_discards.append([])
                    continue

                p_play = float(play_t_cpu[i, 0])
                p_disc = float(play_t_cpu[i, 1])

                valid_c = np.where(cand_v_cpu[i] > 0)[0]
                if len(valid_c) > 0:
                    top_order = valid_c[np.argsort(-cand_p_cpu[i, valid_c])[:12]]
                    play_cand_priors.append([(int(ci), float(p_play * cand_p_cpu[i, ci])) for ci in top_order])
                else:
                    play_cand_priors.append([])

                if p_disc > 0.03 and obs["play_type_mask"][i, 1].item() > 0:
                    beam = model.pointer_head.topk_beam_masks(
                        bb.global_ctx[i : i + 1].float(),
                        bb.hand_tokens[i : i + 1].float(),
                        hand_mask_bool[i : i + 1],
                        mode_id=0,
                        min_targets=1,
                        max_targets=5,
                        beam_k=4,
                    )
                    extra_discards.append([(m, float(p_disc * pr)) for m, pr in beam])
                else:
                    extra_discards.append([])

            leaf_counts, leaves_raw = env.get_shop_leaves_obs(shop_max_leaves)
            shop_leaf_vals: list[list[tuple[float, float, float, float]]] = [[] for _ in range(b)]
            if leaves_raw is not None:
                l_obs = unpack_obs_dict(leaves_raw, device)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    l_bb = model.encode(l_obs)
                    l_vh = model.value_heads(l_bb.global_ctx)
                    l_vr24 = torch.sigmoid(l_vh["v_r24_logit"]).float().cpu().tolist()
                    l_vrnd = l_vh["v_rounds"].float().cpu().tolist()
                    l_vret = l_vh["v_return"].float().cpu().tolist()
                    l_vmax = l_vh["v_log_max"].float().cpu().tolist()
                cursor = 0
                for i, cnt in enumerate(leaf_counts):
                    if cnt > 0:
                        shop_leaf_vals[i] = [
                            (l_vr24[j], l_vrnd[j], l_vret[j], l_vmax[j])
                            for j in range(cursor, cursor + cnt)
                        ]
                        cursor += cnt

            p_raw, s_list = env.neural_search_actions(
                v_r24,
                play_cand_priors,
                extra_discards,
                shop_probs,
                shop_leaf_vals,
                play_sims,
                shop_rollouts,
                shop_refresh_samples,
                shop_max_leaves,
                time_budget_ms,
            )
            _, _, outcomes = env.step(list(p_raw), list(s_list))
            total_steps += b - len(done_set)
            for o in outcomes:
                if o["env_idx"] not in done_set:
                    done_set.add(o["env_idx"])
                    all_outcomes.append(o)

        print(
            f"  [DeepSearch {label}] finished {len(all_outcomes)}/{len(all_specs)} games "
            f"(elapsed {time.time() - t0:.1f}s)",
            flush=True,
        )

    dt = time.time() - t0
    if was_training:
        model.train()

    report = summarize_outcomes(label, all_outcomes)
    report["elapsed_sec"] = round(dt, 2)
    report["avg_ms_per_step"] = round(1000.0 * dt / max(1, total_steps), 2)
    return report


class ScarletDistillModule(pl.LightningModule):
    """PyTorch Lightning Module for Stage 2 Search-Guided Expert Iteration / Distillation."""

    def __init__(
        self,
        model: ScarletGambitNet,
        cfg: Stage2Config,
        lr: float,
        char_weights: list[float],
        phase_name: str,
        seed_offset: int = 0,
    ):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.cfg = cfg
        self.lr = lr
        self.char_weights = char_weights
        self.phase_name = phase_name
        self.save_hyperparameters(asdict(cfg))

        self.env = _core.PyVecEnv(cfg.num_envs, cfg.seed + seed_offset * 31, 8, 8, 1.0)
        self.env.set_curriculum(8, 8, 1.0, 0.25, char_weights)
        self.run_dir = Path(cfg.run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self._t0 = time.time()
        self._pi_losses: list[float] = []
        self._v_losses: list[float] = []
        self._last_teacher_r24 = 0.0
        self._last_teacher_avg_r = 0.0

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

    def train_dataloader(self):
        was_training = self.model.training
        self.model.eval()
        obs_steps, prim_steps, sub_steps = [], [], []
        rew_np = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        dones_np = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        outcomes_by_step: list[list[dict[str, Any]]] = []
        all_out: list[dict[str, Any]] = []

        for t in range(self.cfg.rollout_steps):
            raw = self.env.get_obs()
            obs_cpu = unpack_obs_dict(raw, torch.device("cpu"))

            with torch.no_grad():
                obs_gpu = {k: v.to(device=self.device, non_blocking=True) for k, v in obs_cpu.items()}
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
                ):
                    bb = self.model.encode(obs_gpu)
                    v_r24 = torch.sigmoid(self.model.value_heads(bb.global_ctx)["v_r24_logit"]).float().cpu().tolist()
                    play_t_p = F.softmax(self.model.play_type_logits(bb, obs_gpu), dim=-1).float().cpu().numpy()
                    cand_p = F.softmax(self.model.play_cand_logits(bb, obs_gpu), dim=-1).float().cpu().numpy()
                    shop_p = F.softmax(self.model.shop_logits(bb, obs_gpu), dim=-1).float().cpu().tolist()
                cand_v = obs_cpu["cand_valid"].numpy()
                is_shop = obs_cpu["is_shop"].numpy()
                play_cand_priors = []
                extra_discards = [[] for _ in range(self.cfg.num_envs)]
                for i in range(self.cfg.num_envs):
                    if is_shop[i] > 0:
                        play_cand_priors.append([])
                        continue
                    vc = np.where(cand_v[i] > 0)[0]
                    if len(vc) > 0:
                        top_c = vc[np.argsort(-cand_p[i, vc])[:10]]
                        play_cand_priors.append([(int(ci), float(play_t_p[i, 0] * cand_p[i, ci])) for ci in top_c])
                    else:
                        play_cand_priors.append([])

                l_counts, l_raw = self.env.get_shop_leaves_obs(self.cfg.teacher_shop_leaves)
                shop_leaf_vals: list[list[tuple[float, float, float, float]]] = [[] for _ in range(self.cfg.num_envs)]
                if l_raw is not None:
                    l_obs = unpack_obs_dict(l_raw, self.device)
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
                    ):
                        l_bb = self.model.encode(l_obs)
                        l_vh = self.model.value_heads(l_bb.global_ctx)
                        l_vr24 = torch.sigmoid(l_vh["v_r24_logit"]).float().cpu().tolist()
                        l_vrnd = l_vh["v_rounds"].float().cpu().tolist()
                        l_vret = l_vh["v_return"].float().cpu().tolist()
                        l_vmax = l_vh["v_log_max"].float().cpu().tolist()
                    cur = 0
                    for i, cnt in enumerate(l_counts):
                        if cnt > 0:
                            shop_leaf_vals[i] = [
                                (l_vr24[j], l_vrnd[j], l_vret[j], l_vmax[j])
                                for j in range(cur, cur + cnt)
                            ]
                            cur += cnt

            p_raw, s_raw = self.env.neural_search_actions(
                v_r24,
                play_cand_priors,
                extra_discards,
                shop_p,
                shop_leaf_vals,
                self.cfg.teacher_play_sims,
                self.cfg.teacher_shop_rollouts,
                self.cfg.teacher_shop_refresh,
                self.cfg.teacher_shop_leaves,
                0,
            )

            p_list, s_list = list(p_raw), list(s_raw)
            rew_b, done_b, outcomes = self.env.step(p_list, s_list)

            obs_steps.append(obs_cpu)
            prim_steps.append(torch.tensor(p_list, dtype=torch.long))
            sub_steps.append(torch.tensor(s_list, dtype=torch.long))
            rew_np[t] = np.frombuffer(rew_b, dtype=np.float32)
            dones_np[t] = np.frombuffer(done_b, dtype=np.uint8).astype(np.float32)
            outcomes_by_step.append(outcomes)
            all_out.extend(outcomes)

        if was_training:
            self.model.train()

        ret_np = np.zeros_like(rew_np)
        running = np.zeros(self.cfg.num_envs, dtype=np.float32)
        for t in reversed(range(self.cfg.rollout_steps)):
            running = rew_np[t] + 0.995 * running * (1.0 - dones_np[t])
            ret_np[t] = running

        aux = compute_episode_targets_for_rollout(
            dones_np, outcomes_by_step, self.cfg.num_envs, self.cfg.rollout_steps
        )
        fresh = [o for o in all_out if not o["from_failure_restart"]]
        self._last_teacher_r24 = float(np.mean([1.0 if o["won_r24"] else 0.0 for o in fresh])) if fresh else 0.0
        self._last_teacher_avg_r = float(np.mean([o["rounds_reached"] for o in fresh])) if fresh else 0.0

        flat_obs = stack_rollout_obs(obs_steps)
        extras = {
            "prim": torch.cat(prim_steps, dim=0),
            "sub": torch.cat(sub_steps, dim=0),
            "ret": torch.from_numpy(ret_np.reshape(-1)),
            "r14": torch.from_numpy(aux["r14"].reshape(-1)),
            "r24": torch.from_numpy(aux["r24"].reshape(-1)),
            "rnd": torch.from_numpy(aux["rnd"].reshape(-1)),
            "lmax": torch.from_numpy(aux["lmax"].reshape(-1)),
            "val": torch.from_numpy(aux["valid"].reshape(-1)),
            "vc": torch.from_numpy(aux["valid_clear"].reshape(-1)),
        }
        return RolloutMinibatchLoader(flat_obs, extras, self.cfg.distill_epochs, self.cfg.minibatch_size)

    def val_dataloader(self):
        return DummyValLoader()

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        opt = self.optimizers()
        assert not isinstance(opt, list)
        ev = self.model.evaluate_actions(batch["obs"], batch["prim"], batch["sub"], ptr_seq=None)
        # Filter policy distillation strictly to high-quality (R14+/R24 cleared) trajectories!
        # Never imitate losing trajectories.
        mb_val = batch["val"]
        good_mask = ((batch["r24"] > 0.5) | (batch["r14"] > 0.5)).float() * mb_val
        if good_mask.sum() > 0:
            pi_loss = -(ev["log_prob"] * good_mask).sum() / good_mask.sum().clamp(min=1.0)
        else:
            pi_loss = torch.zeros((), device=self.device)
        v_loss = 0.3 * F.smooth_l1_loss(ev["v_return"], batch["ret"])
        if mb_val.sum() > 0:
            denom = mb_val.sum().clamp(min=1.0)
            v_loss = v_loss + (
                F.binary_cross_entropy_with_logits(ev["v_r14_logit"], batch["r14"], reduction="none") * mb_val
            ).sum() / denom
            v_loss = v_loss + (
                F.binary_cross_entropy_with_logits(ev["v_r24_logit"], batch["r24"], reduction="none") * mb_val
            ).sum() / denom
            v_loss = v_loss + (
                F.smooth_l1_loss(ev["v_rounds"], batch["rnd"], reduction="none") * mb_val
            ).sum() / denom
        mb_vc = batch["vc"]
        if mb_vc.sum() > 0:
            v_loss = v_loss + 0.25 * (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * mb_vc
            ).sum() / mb_vc.sum().clamp(min=1.0)

        loss = pi_loss + 0.6 * v_loss - 0.005 * ev["entropy"].mean()
        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt.optimizer, gradient_clip_val=self.cfg.max_grad_norm, gradient_clip_algorithm="norm")
        opt.step()

        self._pi_losses.append(float(pi_loss.item()))
        self._v_losses.append(float(v_loss.item()))

    def on_train_epoch_end(self):
        it = self.current_epoch + 1
        avg_pi = float(np.mean(self._pi_losses)) if self._pi_losses else 0.0
        avg_v = float(np.mean(self._v_losses)) if self._v_losses else 0.0
        self._pi_losses.clear()
        self._v_losses.clear()
        self.log_dict(
            {
                f"{self.phase_name}/pi_nll": avg_pi,
                f"{self.phase_name}/v_loss": avg_v,
                f"{self.phase_name}/teacher_r24": self._last_teacher_r24,
                f"{self.phase_name}/teacher_avg_r": self._last_teacher_avg_r,
            }
        )
        if it % 4 == 0 or it == 1 or it == self.trainer.max_epochs:
            rec = {
                "phase": self.phase_name,
                "iter": it,
                "pi_nll": round(avg_pi, 4),
                "v_loss": round(avg_v, 4),
                "teacher_r24": round(self._last_teacher_r24, 3),
                "teacher_avg_r": round(self._last_teacher_avg_r, 2),
                "elapsed": round(time.time() - self._t0, 1),
            }
            print(
                f"[Lightning {self.phase_name} {it:02d}/{self.trainer.max_epochs}] "
                f"pi_nll={rec['pi_nll']:.4f} v_loss={rec['v_loss']:.4f} "
                f"teacher_R24={self._last_teacher_r24*100:5.1f}% AvgR={self._last_teacher_avg_r:5.2f} "
                f"elapsed={rec['elapsed']:.1f}s",
                flush=True,
            )
            with open(self.metrics_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")

    def validation_step(self, batch, batch_idx: int):
        rep = evaluate_policy_600(
            self.model, self.device, label=f"{self.phase_name}_ep{self.current_epoch+1}", seeds_per_char=100
        )
        print(format_report_table(rep), flush=True)
        save_report(rep, self.run_dir / f"bench_{self.phase_name}_ep{self.current_epoch+1}_600.json")
        self.log_dict(
            {
                "bench600/r14": rep["r14_clear_rate"],
                "bench600/r24": rep["r24_clear_rate"],
                "bench600/avg_rounds": rep["avg_rounds"],
            },
            on_step=False,
            on_epoch=True,
        )


def train_stage2(cfg: Stage2Config) -> Path:
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = "bf16-mixed" if device.type == "cuda" else "32-true"

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    init_path = Path(cfg.init_ckpt)
    if init_path.exists():
        model = load_model_from_checkpoint(init_path, device)
        print(f"[Stage 2 PyTorch Lightning] Loaded {init_path} ({count_parameters(model):,} params)", flush=True)
    else:
        model = ScarletGambitNet(d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads).to(device)
        print(f"[Stage 2 PyTorch Lightning] Starting fresh ({count_parameters(model):,} params)", flush=True)

    tb_logger = TensorBoardLogger(save_dir=str(run_dir), name="tb", version="stage2")
    csv_logger = CSVLogger(save_dir=str(run_dir), name="csv", version="stage2")

    # Phase 2A: Search-Guided Expert Iteration
    ckpt_2a = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="stage2a-ep{epoch:02d}-r24{bench600/r24:.4f}",
        monitor="bench600/r24",
        mode="max",
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    mod_2a = ScarletDistillModule(
        model, cfg, lr=cfg.lr, char_weights=[1.0, 1.8, 1.0, 1.0, 1.0, 1.0], phase_name="stage2_distill", seed_offset=1
    )
    trainer_2a = pl.Trainer(
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        precision=precision,
        max_epochs=cfg.distill_iters,
        reload_dataloaders_every_n_epochs=1,
        check_val_every_n_epoch=cfg.distill_iters,
        logger=[tb_logger, csv_logger],
        callbacks=[ckpt_2a],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer_2a.fit(mod_2a)

    # Read Phase 2A per-character report to compute targeted weak-character fine-tune weights
    rep_2a_path = run_dir / f"bench_stage2_distill_ep{cfg.distill_iters}_600.json"
    rep_2a = json.loads(rep_2a_path.read_text(encoding="utf-8"))
    rates = [c["r24_clear_rate"] for c in rep_2a["per_character"]]
    max_rate = max(rates)
    weak_weights = [float(np.clip(1.0 + 3.0 * (max_rate - r), 0.7, 3.5)) for r in rates]
    print(f"[Stage 2B] Weak-char fine-tune weights: {dict(zip(CHAR_NAMES, [round(w, 2) for w in weak_weights]))}", flush=True)

    # Phase 2B: Weak-Character Fine-Tuning
    ckpt_2b = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="stage2b-ep{epoch:02d}-r24{bench600/r24:.4f}",
        monitor="bench600/r24",
        mode="max",
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    mod_2b = ScarletDistillModule(
        model, cfg, lr=cfg.finetune_lr, char_weights=weak_weights, phase_name="stage2_weak_ft", seed_offset=99
    )
    trainer_2b = pl.Trainer(
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        precision=precision,
        max_epochs=cfg.finetune_iters,
        reload_dataloaders_every_n_epochs=1,
        check_val_every_n_epoch=cfg.finetune_iters,
        logger=[tb_logger, csv_logger],
        callbacks=[ckpt_2b],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer_2b.fit(mod_2b)

    score_2a = float(ckpt_2a.best_model_score) if ckpt_2a.best_model_score is not None else -1.0
    score_2b = float(ckpt_2b.best_model_score) if ckpt_2b.best_model_score is not None else -1.0
    best_src = Path(ckpt_2b.best_model_path if score_2b >= score_2a else ckpt_2a.best_model_path)
    canonical_best = run_dir / "ckpt_stage2_best.ckpt"
    if best_src.exists():
        shutil.copy2(best_src, canonical_best)
    print(f"[Stage 2 Done] Best Lightning checkpoint: {canonical_best} (R24={max(score_2a, score_2b)*100:.2f}%)", flush=True)
    return canonical_best


if __name__ == "__main__":
    train_stage2(Stage2Config())
