"""Controlled Experiment: Pure MaxHandScore Objective (Zero Clear/Survival Reward).

Starts from our best generalist checkpoint (`runs/stage1_ppo/ckpt_stage1_best.ckpt`),
strips out ALL survival / round-clear / R14 / R24 / target-progress / loss rewards
(`reward_mode = 1`: strictly `Δ ln(1 + MaxHandScore)` only), disables R14/R24/rounds
critic auxiliary losses, and trains dual-policy PPO via PyTorch Lightning on pure Tier VIII
(all 6 characters uniform, zero failure restarts) to observe whether clear rates
plummet, skyrocket, or stay unchanged — and how much MaxHandScore moves.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.eval_bench import (
    CHAR_NAMES,
    evaluate_policy_600,
    format_report_table,
    save_report,
)
from scarlet_gambit_ai.model import ScarletGambitNet, unpack_obs_dict
from scarlet_gambit_ai.ppo import (
    DummyValLoader,
    RolloutMinibatchLoader,
    load_model_from_checkpoint,
    stack_rollout_obs,
)


@dataclass
class PureMaxScoreConfig:
    init_ckpt: str = "runs/stage1_ppo/ckpt_stage1_best.ckpt"
    run_dir: str = "runs/pure_max_score"
    seed: int = 2026
    d_model: int = 224
    n_layers: int = 4
    n_heads: int = 8

    num_envs: int = 256
    rollout_steps: int = 64
    critic_warmup_updates: int = 5
    ppo_updates: int = 150
    ppo_epochs: int = 3
    minibatch_size: int = 1024
    lr: float = 2.0e-4
    lr_final: float = 4.0e-5
    gamma: float = 0.999
    gae_lambda: float = 0.97
    clip_eps: float = 0.18
    ent_coef: float = 0.022
    vf_coef: float = 0.5
    aux_lmax_coef: float = 0.25
    max_grad_norm: float = 0.8
    eval_every: int = 25


def compute_all_lmax_targets(
    dones_tn: np.ndarray,
    outcomes_by_step: list[list[dict[str, Any]]],
    num_envs: int,
    rollout_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign `ln(1 + final_max_hand_score)` to every step of every finished episode (cleared or not)."""
    lmax = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    for t in range(rollout_steps):
        for o in outcomes_by_step[t]:
            e = int(o["env_idx"])
            val = math.log1p(max(0, int(o["max_hand_score"])))
            cur = t
            while cur >= 0:
                valid[cur, e] = 1.0
                lmax[cur, e] = val
                if cur > 0 and dones_tn[cur - 1, e] > 0.5:
                    break
                cur -= 1
    return lmax, valid


class PureMaxScorePPOModule(pl.LightningModule):
    """PyTorch Lightning PPO optimizing strictly `ln(1 + MaxHandScore)` with zero survival reward."""

    def __init__(self, model: ScarletGambitNet, cfg: PureMaxScoreConfig):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.cfg = cfg
        self.save_hyperparameters(asdict(cfg))

        self.env = _core.PyVecEnv(cfg.num_envs, cfg.seed + 7777, 8, 8, 1.0)
        self.env.set_curriculum(8, 8, 1.0, 0.0, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.env.set_reward_mode(1)  # PURE MaxHandScore ONLY!

        self.run_dir = Path(cfg.run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.trajectory: list[dict[str, Any]] = []
        self.total_env_steps = 0
        self._t0 = time.time()
        self._last_rollout_meta: dict[str, Any] = {}
        self._epoch_stats: dict[str, list[float]] = {k: [] for k in ("pg", "vf", "lmax", "ent", "kl")}

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, eps=1e-5, weight_decay=1e-4)

    def _update_lr(self) -> float:
        upd = self.current_epoch
        frac = upd / max(1, self.cfg.ppo_updates - 1)
        cur_lr = self.cfg.lr_final + 0.5 * (self.cfg.lr - self.cfg.lr_final) * (1.0 + math.cos(math.pi * frac))
        if self.trainer is not None and self.trainer.optimizers:
            for pg in self.trainer.optimizers[0].param_groups:
                pg["lr"] = cur_lr
        return cur_lr

    def train_dataloader(self):
        cur_lr = self._update_lr()
        was_training = self.model.training
        self.model.eval()

        obs_steps, prim_steps, sub_steps, ptr_steps, lp_steps, val_steps = [], [], [], [], [], []
        rew_np = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        dones_np = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        outcomes_by_step: list[list[dict[str, Any]]] = []
        ep_outcomes_all: list[dict[str, Any]] = []

        with torch.no_grad():
            for t in range(self.cfg.rollout_steps):
                raw = self.env.get_obs()
                obs_cpu = unpack_obs_dict(raw, torch.device("cpu"))
                obs_gpu = {k: v.to(device=self.device, non_blocking=True) for k, v in obs_cpu.items()}
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
                ):
                    out = self.model.act(obs_gpu, deterministic=False)

                p_cpu = out["primary"].cpu()
                s_cpu = out["sub_arg"].cpu()
                rew_b, done_b, outcomes = self.env.step(p_cpu.tolist(), s_cpu.tolist())

                obs_steps.append(obs_cpu)
                prim_steps.append(p_cpu)
                sub_steps.append(s_cpu)
                ptr_steps.append(out["ptr_seq"].cpu())
                lp_steps.append(out["log_prob"].float().cpu())
                val_steps.append(out["v_return"].float().cpu())
                rew_np[t] = np.frombuffer(rew_b, dtype=np.float32)
                dones_np[t] = np.frombuffer(done_b, dtype=np.uint8).astype(np.float32)
                outcomes_by_step.append(outcomes)
                ep_outcomes_all.extend(outcomes)

            raw_last = self.env.get_obs()
            obs_last = unpack_obs_dict(raw_last, self.device)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
            ):
                next_val = (
                    self.model.value_heads(self.model.encode(obs_last).global_ctx)["v_return"]
                    .float()
                    .cpu()
                    .numpy()
                )

        if was_training:
            self.model.train()

        self.total_env_steps += self.cfg.rollout_steps * self.cfg.num_envs

        vals_np = torch.stack(val_steps, dim=0).numpy()
        adv_np = np.zeros_like(rew_np)
        last_gae = np.zeros(self.cfg.num_envs, dtype=np.float32)
        for t in reversed(range(self.cfg.rollout_steps)):
            next_v = next_val if t == self.cfg.rollout_steps - 1 else vals_np[t + 1]
            non_term = 1.0 - dones_np[t]
            delta = rew_np[t] + self.cfg.gamma * next_v * non_term - vals_np[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_term * last_gae
            adv_np[t] = last_gae
        ret_np = adv_np + vals_np

        lmax_np, val_mask_np = compute_all_lmax_targets(
            dones_np, outcomes_by_step, self.cfg.num_envs, self.cfg.rollout_steps
        )
        flat_obs = stack_rollout_obs(obs_steps)
        flat_adv = torch.from_numpy(adv_np.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        ep_scores = [int(o["max_hand_score"]) for o in ep_outcomes_all]
        self._last_rollout_meta = {
            "lr": cur_lr,
            "n_ep": len(ep_outcomes_all),
            "train_r14": float(np.mean([1.0 if o["won_r14"] else 0.0 for o in ep_outcomes_all])) if ep_outcomes_all else 0.0,
            "train_r24": float(np.mean([1.0 if o["won_r24"] else 0.0 for o in ep_outcomes_all])) if ep_outcomes_all else 0.0,
            "train_avg_r": float(np.mean([o["rounds_reached"] for o in ep_outcomes_all])) if ep_outcomes_all else 0.0,
            "train_mean_log_max": float(np.mean([math.log1p(max(0, s)) for s in ep_scores])) if ep_scores else 0.0,
            "train_med_max": int(np.median(ep_scores)) if ep_scores else 0,
            "train_max": max(ep_scores) if ep_scores else 0,
        }

        extras = {
            "prim": torch.cat(prim_steps, dim=0),
            "sub": torch.cat(sub_steps, dim=0),
            "ptr": torch.cat(ptr_steps, dim=0),
            "old_lp": torch.cat(lp_steps, dim=0),
            "adv": flat_adv,
            "ret": torch.from_numpy(ret_np.reshape(-1)),
            "lmax": torch.from_numpy(lmax_np.reshape(-1)),
            "val": torch.from_numpy(val_mask_np.reshape(-1)),
        }
        return RolloutMinibatchLoader(flat_obs, extras, self.cfg.ppo_epochs, self.cfg.minibatch_size)

    def val_dataloader(self):
        return DummyValLoader()

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        opt = self.optimizers()
        assert not isinstance(opt, list)

        ev = self.model.evaluate_actions(batch["obs"], batch["prim"], batch["sub"], ptr_seq=batch["ptr"])
        log_ratio = (ev["log_prob"] - batch["old_lp"]).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv = batch["adv"]
        pg1 = -adv * ratio
        pg2 = -adv * torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
        pg_loss = torch.max(pg1, pg2).mean()

        vf_loss = F.smooth_l1_loss(ev["v_return"], batch["ret"])

        # Pure score auxiliary critic ONLY (ZERO r14/r24/rounds loss!)
        mb_val = batch["val"]
        if mb_val.sum() > 0:
            lmax_loss = (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * mb_val
            ).sum() / mb_val.sum().clamp(min=1.0)
        else:
            lmax_loss = torch.zeros((), device=self.device)

        ent_loss = ev["entropy"].mean()
        in_critic_warmup = self.current_epoch < self.cfg.critic_warmup_updates
        if in_critic_warmup:
            loss = self.cfg.vf_coef * vf_loss + self.cfg.aux_lmax_coef * lmax_loss
        else:
            loss = pg_loss + self.cfg.vf_coef * vf_loss + self.cfg.aux_lmax_coef * lmax_loss - self.cfg.ent_coef * ent_loss

        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt.optimizer, gradient_clip_val=self.cfg.max_grad_norm, gradient_clip_algorithm="norm")
        opt.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
        self._epoch_stats["pg"].append(float(pg_loss.item()))
        self._epoch_stats["vf"].append(float(vf_loss.item()))
        self._epoch_stats["lmax"].append(float(lmax_loss.item()))
        self._epoch_stats["ent"].append(float(ent_loss.item()))
        self._epoch_stats["kl"].append(float(approx_kl))

    def on_train_epoch_end(self):
        upd = self.current_epoch + 1
        meta = self._last_rollout_meta
        stats = {k: (float(np.mean(v)) if v else 0.0) for k, v in self._epoch_stats.items()}
        for v in self._epoch_stats.values():
            v.clear()

        self.log("train/r24", meta.get("train_r24", 0.0), prog_bar=True)
        self.log("train/mean_log_max", meta.get("train_mean_log_max", 0.0), prog_bar=True)
        self.log("train/ent", stats["ent"])

        if upd % 10 == 0 or upd == 1 or upd == self.cfg.ppo_updates:
            print(
                f"[PureMaxScore {upd:03d}/{self.cfg.ppo_updates}] steps={self.total_env_steps:,} "
                f"train_r14={meta.get('train_r14', 0)*100:4.1f}% train_r24={meta.get('train_r24', 0)*100:4.1f}% "
                f"avg_r={meta.get('train_avg_r', 0):4.1f} logM={meta.get('train_mean_log_max', 0):.2f} "
                f"medM={meta.get('train_med_max', 0):>9,} maxM={meta.get('train_max', 0):>10,} "
                f"ent={stats['ent']:.3f} t={time.time()-self._t0:.0f}s",
                flush=True,
            )

        with open(self.metrics_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps({"upd": upd, "steps": self.total_env_steps, **meta, **stats}) + "\n")

    def validation_step(self, batch: Any, batch_idx: int):
        upd = self.current_epoch + 1
        rep = evaluate_policy_600(self.model, self.device, label=f"PureMaxScore_u{upd:03d}", deterministic=True)
        # Also compute ALL-runs mean log max & quantiles on the exact 600 seeds
        self.log("bench600/r14", rep["r14_clear_rate"])
        self.log("bench600/r24", rep["r24_clear_rate"])
        self.log("bench600/med_max", float(rep["clear_max_hand_median"]))
        self.log("bench600/p90_max", float(rep["clear_max_hand_p90"]))
        self.log("bench600/max_hand", float(rep["clear_max_hand_max"]))

        print("\n" + format_report_table(rep) + "\n", flush=True)
        save_report(rep, self.run_dir / f"bench600_u{upd:03d}.json")
        self.trajectory.append(
            {
                "upd": upd,
                "steps": self.total_env_steps,
                "r14": rep["r14_clear_rate"],
                "r24": rep["r24_clear_rate"],
                "avg_rounds": rep["avg_rounds"],
                "clear_med": rep["clear_max_hand_median"],
                "clear_p90": rep["clear_max_hand_p90"],
                "clear_max": rep["clear_max_hand_max"],
                "per_char": {
                    c["character"]: {
                        "r14": c["r14_clear_rate"],
                        "r24": c["r24_clear_rate"],
                        "avg_r": c["avg_rounds"],
                        "med": c["clear_max_hand_median"],
                        "max": c["clear_max_hand_max"],
                    }
                    for c in rep["per_character"]
                },
            }
        )
        (self.run_dir / "trajectory.json").write_text(json.dumps(self.trajectory, indent=2), encoding="utf-8")


@torch.inference_mode()
def probe_50k_games(model: ScarletGambitNet, device: torch.device, label: str, n_games: int = 50_000) -> dict[str, Any]:
    """Quick 50k-game Tier VIII probe (bf16 autocast) to measure heavy-tail max hand score & clear rates."""
    m = model.eval().to(device)
    batch_size = 2048
    env = _core.PyVecEnv(batch_size, 424_242, 8, 8, 1.0)
    env.set_curriculum(8, 8, 1.0, 0.0, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    done = 0
    char_n = [0] * 6
    char_r14 = [0] * 6
    char_r24 = [0] * 6
    char_rnd = [0] * 6
    char_max = [0] * 6
    all_scores: list[int] = []
    clr_scores: list[int] = []
    buckets = {">=1M": 0, ">=2M": 0, ">=5M": 0, ">=10M": 0, ">=50M": 0, ">=100M": 0, ">=1B": 0}
    t0 = time.time()

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        while done < n_games:
            raw = env.get_obs()
            obs = unpack_obs_dict(raw, device)
            out = m.act(obs, deterministic=True)
            _, _, outcomes = env.step(out["primary"].cpu().tolist(), out["sub_arg"].cpu().tolist())
            for o in outcomes:
                if done >= n_games:
                    break
                done += 1
                ch = int(o["character"])
                mh = int(o["max_hand_score"])
                char_n[ch] += 1
                char_r14[ch] += int(bool(o["won_r14"]))
                char_r24[ch] += int(bool(o["won_r24"]))
                char_rnd[ch] += int(o["rounds_reached"])
                char_max[ch] = max(char_max[ch], mh)
                all_scores.append(mh)
                if o["won_r24"]:
                    clr_scores.append(mh)
                if mh >= 1_000_000:
                    buckets[">=1M"] += 1
                    if mh >= 2_000_000:
                        buckets[">=2M"] += 1
                        if mh >= 5_000_000:
                            buckets[">=5M"] += 1
                            if mh >= 10_000_000:
                                buckets[">=10M"] += 1
                                if mh >= 50_000_000:
                                    buckets[">=50M"] += 1
                                    if mh >= 100_000_000:
                                        buckets[">=100M"] += 1
                                        if mh >= 1_000_000_000:
                                            buckets[">=1B"] += 1

    arr_all = np.asarray(all_scores, dtype=np.int64)
    arr_clr = np.asarray(clr_scores, dtype=np.int64) if clr_scores else np.zeros(1, dtype=np.int64)
    return {
        "label": label,
        "games": done,
        "elapsed_sec": round(time.time() - t0, 1),
        "r14_clear_rate": sum(char_r14) / max(1, done),
        "r24_clear_rate": sum(char_r24) / max(1, done),
        "avg_rounds": sum(char_rnd) / max(1, done),
        "mean_log_max": float(np.mean(np.log1p(np.maximum(0, arr_all)))),
        "all_p50": int(np.percentile(arr_all, 50)),
        "all_p90": int(np.percentile(arr_all, 90)),
        "all_p99": int(np.percentile(arr_all, 99)),
        "all_max": int(arr_all.max()),
        "clr_p50": int(np.percentile(arr_clr, 50)),
        "clr_p90": int(np.percentile(arr_clr, 90)),
        "clr_p99": int(np.percentile(arr_clr, 99)),
        "clr_max": int(arr_clr.max()),
        "buckets": buckets,
        "per_character": [
            {
                "character": CHAR_NAMES[ci],
                "games": char_n[ci],
                "r14": char_r14[ci] / max(1, char_n[ci]),
                "r24": char_r24[ci] / max(1, char_n[ci]),
                "avg_r": char_rnd[ci] / max(1, char_n[ci]),
                "max_hand": char_max[ci],
            }
            for ci in range(6)
        ],
    }


def run_experiment(cfg: PureMaxScoreConfig) -> None:
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model_from_checkpoint(cfg.init_ckpt, device)
    print(f"Loaded initial weights from {cfg.init_ckpt} onto {device}", flush=True)

    # Baseline Update 0 evaluation on exact fixed 600-game Tier VIII suite
    base_rep = evaluate_policy_600(model, device, label="Baseline_ClearFirst_u000", deterministic=True)
    print("\n=== BASELINE (Update 0, Clear-First Objective) ===", flush=True)
    print(format_report_table(base_rep) + "\n", flush=True)
    save_report(base_rep, run_dir / "bench600_u000_baseline.json")

    module = PureMaxScorePPOModule(model, cfg)
    module.trajectory.append(
        {
            "upd": 0,
            "steps": 0,
            "r14": base_rep["r14_clear_rate"],
            "r24": base_rep["r24_clear_rate"],
            "avg_rounds": base_rep["avg_rounds"],
            "clear_med": base_rep["clear_max_hand_median"],
            "clear_p90": base_rep["clear_max_hand_p90"],
            "clear_max": base_rep["clear_max_hand_max"],
            "per_char": {
                c["character"]: {
                    "r14": c["r14_clear_rate"],
                    "r24": c["r24_clear_rate"],
                    "avg_r": c["avg_rounds"],
                    "med": c["clear_max_hand_median"],
                    "max": c["clear_max_hand_max"],
                }
                for c in base_rep["per_character"]
            },
        }
    )

    ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir),
        filename="ckpt_pure_max_best",
        monitor="bench600/p90_max",
        mode="max",
        save_top_k=1,
        save_last=True,
        save_on_train_epoch_end=False,
        enable_version_counter=False,
    )
    trainer = pl.Trainer(
        max_epochs=cfg.ppo_updates,
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        precision="bf16-mixed" if device.type == "cuda" else "32-true",
        reload_dataloaders_every_n_epochs=1,
        check_val_every_n_epoch=cfg.eval_every,
        enable_progress_bar=False,
        logger=[
            TensorBoardLogger(save_dir=str(run_dir), name="tb"),
            CSVLogger(save_dir=str(run_dir), name="csv"),
        ],
        callbacks=[ckpt_cb],
        num_sanity_val_steps=0,
    )
    trainer.fit(module)

    # Save final checkpoint explicitly
    trainer.save_checkpoint(str(run_dir / "ckpt_pure_max_final.ckpt"))

    # Run 50,000-game heavy-tail probe on final pure-score weights
    print("\nRunning 50,000-game Tier VIII probe on final PureMaxScore weights...", flush=True)
    probe = probe_50k_games(module.model.to(device), device, label="PureMaxScore_Final_50k", n_games=50_000)
    (run_dir / "probe_50k.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    print(json.dumps(probe, indent=2), flush=True)


if __name__ == "__main__":
    run_experiment(PureMaxScoreConfig())
