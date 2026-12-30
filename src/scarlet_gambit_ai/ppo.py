"""Stage 1 PyTorch Lightning Training Pipeline (`LightningModule` + `Trainer`):
1. `ScarletBCModule`: Fast Behavioral Cloning + Lexicographic Critic Warm-Start from Rust teacher.
2. `ScarletPPOModule`: High-Speed Dual-Policy PPO on 24-thread Rust VecEnv + RTX 4070 (`bf16-mixed`):
   - 6-character joint training with adaptive weak-character weighting (e.g., Alf boost)
   - Difficulty curriculum (Tier V-VIII -> Tier VII-VIII -> Tier VIII pure)
   - Failure-Driven Restarts (replaying hard R10-R24 pre-death shop snapshots)
   - Multi-head Lexicographic Value Critic (V_R14, V_R24, E[rounds], E[log(1+MaxHandScore)|clear])
   - Lightning `TensorBoardLogger`, `CSVLogger`, `ModelCheckpoint(monitor='bench600/r24')`,
     plus structured `metrics.jsonl` and 600-game Tier VIII benchmark reports.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.eval_bench import (
    evaluate_policy_600,
    format_report_table,
    save_report,
)
from scarlet_gambit_ai.model import (
    ScarletGambitNet,
    count_parameters,
    unpack_obs_dict,
)


@dataclass
class Stage1Config:
    run_dir: str = "runs/stage1_ppo"
    resume_ckpt: str | None = None
    seed: int = 42
    d_model: int = 224
    n_layers: int = 4
    n_heads: int = 8

    # Fast BC + Value warm-start (Lightning epochs)
    bc_updates: int = 36
    bc_num_envs: int = 128
    bc_rollout_steps: int = 32
    bc_epochs: int = 3
    bc_lr: float = 5e-4

    # Stage 1 PPO (Lightning epochs)
    num_envs: int = 192
    rollout_steps: int = 64
    ppo_updates: int = 120
    ppo_epochs: int = 3
    minibatch_size: int = 1024
    lr: float = 2.5e-4
    lr_final: float = 5e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.18
    ent_coef: float = 0.012
    vf_coef: float = 0.5
    aux_v_coef: float = 0.6
    max_grad_norm: float = 0.8
    eval_every: int = 30


def load_model_from_checkpoint(ckpt_path: str | Path, device: torch.device) -> ScarletGambitNet:
    """Load `ScarletGambitNet` cleanly from either a PyTorch Lightning `.ckpt` or plain `.pt` file."""
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    hparams = ckpt.get("hyper_parameters", ckpt.get("cfg", {}))
    model = ScarletGambitNet(
        d_model=int(hparams.get("d_model", 224)),
        n_layers=int(hparams.get("n_layers", 4)),
        n_heads=int(hparams.get("n_heads", 8)),
    ).to(device)
    if "state_dict" in ckpt:
        sd = {
            (k.removeprefix("model.")): v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("model.")
        }
        model.load_state_dict(sd)
    else:
        model.load_state_dict(ckpt["model"])
    return model


def stack_rollout_obs(obs_steps: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = obs_steps[0].keys()
    return {k: torch.cat([step[k] for step in obs_steps], dim=0) for k in keys}


def compute_episode_targets_for_rollout(
    dones_tn: np.ndarray,
    outcomes_by_step: list[list[dict[str, Any]]],
    num_envs: int,
    rollout_steps: int,
) -> dict[str, np.ndarray]:
    """Back-assign exact terminal episode outcomes (`won_r14`, `won_r24`, `rounds/24`, `log1p(max_hand)`)
    to all steps of completed episodes in the rollout window for supervised lexicographic critic calibration."""
    r14 = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    r24 = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    rnd = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    lmax = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    valid_clear = np.zeros((rollout_steps, num_envs), dtype=np.float32)

    for t in range(rollout_steps):
        for o in outcomes_by_step[t]:
            e = int(o["env_idx"])
            cur = t
            while cur >= 0:
                valid[cur, e] = 1.0
                r14[cur, e] = 1.0 if o["won_r14"] else 0.0
                r24[cur, e] = 1.0 if o["won_r24"] else 0.0
                rnd[cur, e] = float(o["rounds_reached"]) / 24.0
                if o["won_r24"]:
                    valid_clear[cur, e] = 1.0
                    lmax[cur, e] = math.log1p(max(0, int(o["max_hand_score"])))
                if cur > 0 and dones_tn[cur - 1, e] > 0.5:
                    break
                cur -= 1

    return {
        "r14": r14,
        "r24": r24,
        "rnd": rnd,
        "lmax": lmax,
        "valid": valid,
        "valid_clear": valid_clear,
    }


class RolloutMinibatchLoader:
    """Zero-overhead minibatch iterator over flat rollout tensors for Lightning `Trainer`."""

    def __init__(self, flat_obs: dict[str, torch.Tensor], extras: dict[str, torch.Tensor], epochs: int, batch_size: int):
        self.flat_obs = flat_obs
        self.extras = extras
        self.epochs = epochs
        self.batch_size = batch_size
        self.n = next(iter(extras.values())).shape[0]
        self.batches_per_epoch = math.ceil(self.n / batch_size)

    def __len__(self) -> int:
        return self.epochs * self.batches_per_epoch

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for _ in range(self.epochs):
            perm = torch.randperm(self.n)
            for start in range(0, self.n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                batch: dict[str, Any] = {k: v[idx] for k, v in self.extras.items()}
                batch["obs"] = {k: v[idx] for k, v in self.flat_obs.items()}
                yield batch


class DummyValLoader:
    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[torch.Tensor]:
        yield torch.zeros(1)


class ScarletBCModule(pl.LightningModule):
    """PyTorch Lightning Module for fast BC + Lexicographic Critic Warm-Start."""

    def __init__(self, model: ScarletGambitNet, cfg: Stage1Config):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.cfg = cfg
        self.save_hyperparameters(asdict(cfg))
        self.env = _core.PyVecEnv(cfg.bc_num_envs, cfg.seed + 1000, 6, 8, 1.0)
        self.env.set_curriculum(6, 8, 1.0, 0.15, [1.0, 1.8, 1.0, 1.0, 1.0, 1.0])
        self.run_dir = Path(cfg.run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self._t0 = time.time()
        self._bc_losses: list[float] = []
        self._v_losses: list[float] = []

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.bc_lr, weight_decay=1e-4)

    def train_dataloader(self):
        # Collect fresh Rust teacher transitions on 24 threads (mix of fast heuristic & local-search)
        use_ls = (self.current_epoch % 2 == 1)
        obs_steps, prim_steps, sub_steps = [], [], []
        rew_np = np.zeros((self.cfg.bc_rollout_steps, self.cfg.bc_num_envs), dtype=np.float32)
        dones_np = np.zeros((self.cfg.bc_rollout_steps, self.cfg.bc_num_envs), dtype=np.float32)
        outcomes_by_step: list[list[dict[str, Any]]] = []

        for t in range(self.cfg.bc_rollout_steps):
            raw = self.env.get_obs()
            obs_cpu = unpack_obs_dict(raw, torch.device("cpu"))
            p_raw, s_raw = self.env.heuristic_actions(use_ls)
            p_list, s_list = list(p_raw), list(s_raw)
            rew_b, done_b, outcomes = self.env.step(p_list, s_list)

            obs_steps.append(obs_cpu)
            prim_steps.append(torch.tensor(p_list, dtype=torch.long))
            sub_steps.append(torch.tensor(s_list, dtype=torch.long))
            rew_np[t] = np.frombuffer(rew_b, dtype=np.float32)
            dones_np[t] = np.frombuffer(done_b, dtype=np.uint8).astype(np.float32)
            outcomes_by_step.append(outcomes)

        ret_np = np.zeros_like(rew_np)
        running = np.zeros(self.cfg.bc_num_envs, dtype=np.float32)
        for t in reversed(range(self.cfg.bc_rollout_steps)):
            running = rew_np[t] + self.cfg.gamma * running * (1.0 - dones_np[t])
            ret_np[t] = running

        aux = compute_episode_targets_for_rollout(
            dones_np, outcomes_by_step, self.cfg.bc_num_envs, self.cfg.bc_rollout_steps
        )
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
        return RolloutMinibatchLoader(flat_obs, extras, self.cfg.bc_epochs, self.cfg.minibatch_size)

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        opt = self.optimizers()
        assert not isinstance(opt, list)
        ev = self.model.evaluate_actions(batch["obs"], batch["prim"], batch["sub"], ptr_seq=None)
        bc_loss = -ev["log_prob"].mean()
        v_ret_loss = F.smooth_l1_loss(ev["v_return"], batch["ret"])

        v_aux_loss = torch.zeros((), device=self.device)
        mb_val = batch["val"]
        if mb_val.sum() > 0:
            denom = mb_val.sum().clamp(min=1.0)
            v_aux_loss = v_aux_loss + (
                F.binary_cross_entropy_with_logits(ev["v_r14_logit"], batch["r14"], reduction="none") * mb_val
            ).sum() / denom
            v_aux_loss = v_aux_loss + (
                F.binary_cross_entropy_with_logits(ev["v_r24_logit"], batch["r24"], reduction="none") * mb_val
            ).sum() / denom
            v_aux_loss = v_aux_loss + (
                F.smooth_l1_loss(ev["v_rounds"], batch["rnd"], reduction="none") * mb_val
            ).sum() / denom
        mb_vc = batch["vc"]
        if mb_vc.sum() > 0:
            v_aux_loss = v_aux_loss + 0.25 * (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * mb_vc
            ).sum() / mb_vc.sum().clamp(min=1.0)

        loss = bc_loss + 0.3 * v_ret_loss + 0.5 * v_aux_loss

        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt.optimizer, gradient_clip_val=self.cfg.max_grad_norm, gradient_clip_algorithm="norm")
        opt.step()

        self._bc_losses.append(float(bc_loss.item()))
        self._v_losses.append(float((v_ret_loss + v_aux_loss).item()))

    def on_train_epoch_end(self):
        avg_bc = float(np.mean(self._bc_losses)) if self._bc_losses else 0.0
        avg_v = float(np.mean(self._v_losses)) if self._v_losses else 0.0
        self._bc_losses.clear()
        self._v_losses.clear()
        self.log("bc/nll", avg_bc, prog_bar=True)
        self.log("bc/v_loss", avg_v, prog_bar=True)
        upd = self.current_epoch + 1
        if upd % 10 == 0 or upd == self.cfg.bc_updates:
            print(
                f"  [Lightning BC {upd:03d}/{self.cfg.bc_updates}] "
                f"bc_nll={avg_bc:.4f} v_loss={avg_v:.4f} elapsed={time.time()-self._t0:.1f}s",
                flush=True,
            )
            with open(self.metrics_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps({"phase": "bc", "upd": upd, "bc_nll": avg_bc, "v_loss": avg_v}) + "\n")


class ScarletPPOModule(pl.LightningModule):
    """PyTorch Lightning Module for Stage 1 Dual-Policy PPO with Difficulty Curriculum,
    Failure-Driven Restarts, Multi-Head Lexicographic Critic, and 600-Game Validation."""

    def __init__(self, model: ScarletGambitNet, cfg: Stage1Config):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.cfg = cfg
        self.save_hyperparameters(asdict(cfg))

        self.env = _core.PyVecEnv(cfg.num_envs, cfg.seed + 5000, 5, 8, 0.92)
        self.run_dir = Path(cfg.run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.char_recent_r24: list[list[float]] = [[] for _ in range(6)]
        self.total_env_steps = 0
        self._t0 = time.time()
        self._last_rollout_meta: dict[str, Any] = {}
        self._epoch_stats: dict[str, list[float]] = {k: [] for k in ("pg", "vf", "aux", "ent", "kl")}

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, eps=1e-5, weight_decay=1e-4)

    def _update_lr_and_curriculum(self) -> tuple[float, int, int, float]:
        upd = self.current_epoch
        frac = upd / max(1, self.cfg.ppo_updates - 1)
        cur_lr = self.cfg.lr_final + 0.5 * (self.cfg.lr - self.cfg.lr_final) * (1.0 + math.cos(math.pi * frac))
        if self.trainer is not None and self.trainer.optimizers:
            for pg in self.trainer.optimizers[0].param_groups:
                pg["lr"] = cur_lr

        if frac < 0.25:
            min_t, max_t, g_scale, fail_p = 5, 8, 0.92, 0.10
        elif frac < 0.55:
            min_t, max_t, g_scale, fail_p = 7, 8, 0.98, 0.20
        else:
            min_t, max_t, g_scale, fail_p = 8, 8, 1.00, 0.25

        c_weights = [1.0] * 6
        for ci in range(6):
            if len(self.char_recent_r24[ci]) >= 10:
                rate = float(np.mean(self.char_recent_r24[ci][-50:]))
                c_weights[ci] = float(np.clip(1.65 - rate, 0.75, 2.3))
            elif ci == 1:
                c_weights[ci] = 1.9
        self.env.set_curriculum(min_t, max_t, g_scale, fail_p, c_weights)
        return cur_lr, min_t, max_t, g_scale

    def train_dataloader(self):
        cur_lr, min_t, max_t, g_scale = self._update_lr_and_curriculum()

        # Collect on-policy rollout from 24-thread Rust VecEnv + GPU bf16 inference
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
                next_val = self.model.value_heads(self.model.encode(obs_last).global_ctx)["v_return"].float().cpu().numpy()

        if was_training:
            self.model.train()

        self.total_env_steps += self.cfg.rollout_steps * self.cfg.num_envs
        for o in ep_outcomes_all:
            if not o["from_failure_restart"] and int(o["tier"]) >= 7:
                ci = int(o["character"])
                self.char_recent_r24[ci].append(1.0 if o["won_r24"] else 0.0)
                if len(self.char_recent_r24[ci]) > 100:
                    self.char_recent_r24[ci] = self.char_recent_r24[ci][-100:]

        # GAE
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

        aux = compute_episode_targets_for_rollout(
            dones_np, outcomes_by_step, self.cfg.num_envs, self.cfg.rollout_steps
        )
        flat_obs = stack_rollout_obs(obs_steps)
        flat_adv = torch.from_numpy(adv_np.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        fresh = [o for o in ep_outcomes_all if not o["from_failure_restart"]]
        self._last_rollout_meta = {
            "lr": cur_lr,
            "tier_range": [min_t, max_t],
            "goal_scale": g_scale,
            "fail_buf": self.env.failure_buffer_len(),
            "train_r14": float(np.mean([1.0 if o["won_r14"] else 0.0 for o in fresh])) if fresh else 0.0,
            "train_r24": float(np.mean([1.0 if o["won_r24"] else 0.0 for o in fresh])) if fresh else 0.0,
            "train_avg_r": float(np.mean([o["rounds_reached"] for o in fresh])) if fresh else 0.0,
        }

        extras = {
            "prim": torch.cat(prim_steps, dim=0),
            "sub": torch.cat(sub_steps, dim=0),
            "ptr": torch.cat(ptr_steps, dim=0),
            "old_lp": torch.cat(lp_steps, dim=0),
            "adv": flat_adv,
            "ret": torch.from_numpy(ret_np.reshape(-1)),
            "r14": torch.from_numpy(aux["r14"].reshape(-1)),
            "r24": torch.from_numpy(aux["r24"].reshape(-1)),
            "rnd": torch.from_numpy(aux["rnd"].reshape(-1)),
            "lmax": torch.from_numpy(aux["lmax"].reshape(-1)),
            "val": torch.from_numpy(aux["valid"].reshape(-1)),
            "vc": torch.from_numpy(aux["valid_clear"].reshape(-1)),
        }
        return RolloutMinibatchLoader(flat_obs, extras, self.cfg.ppo_epochs, self.cfg.minibatch_size)

    def val_dataloader(self):
        return DummyValLoader()

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        opt = self.optimizers()
        assert not isinstance(opt, list)
        ev = self.model.evaluate_actions(batch["obs"], batch["prim"], batch["sub"], ptr_seq=batch["ptr"])
        log_ratio = (ev["log_prob"] - batch["old_lp"]).clamp(-10.0, 10.0)
        ratio = log_ratio.exp()
        mb_adv = batch["adv"]
        surr1 = ratio * mb_adv
        surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
        pg_loss = -torch.min(surr1, surr2).mean()

        vf_loss = F.smooth_l1_loss(ev["v_return"], batch["ret"])
        aux_loss = torch.zeros((), device=self.device)
        mb_val = batch["val"]
        if mb_val.sum() > 0:
            denom = mb_val.sum().clamp(min=1.0)
            aux_loss = aux_loss + (
                F.binary_cross_entropy_with_logits(ev["v_r14_logit"], batch["r14"], reduction="none") * mb_val
            ).sum() / denom
            aux_loss = aux_loss + (
                F.binary_cross_entropy_with_logits(ev["v_r24_logit"], batch["r24"], reduction="none") * mb_val
            ).sum() / denom
            aux_loss = aux_loss + (
                F.smooth_l1_loss(ev["v_rounds"], batch["rnd"], reduction="none") * mb_val
            ).sum() / denom
        mb_vc = batch["vc"]
        if mb_vc.sum() > 0:
            aux_loss = aux_loss + 0.2 * (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * mb_vc
            ).sum() / mb_vc.sum().clamp(min=1.0)

        ent = ev["entropy"].mean()
        loss = pg_loss + self.cfg.vf_coef * vf_loss + self.cfg.aux_v_coef * aux_loss - self.cfg.ent_coef * ent

        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt.optimizer, gradient_clip_val=self.cfg.max_grad_norm, gradient_clip_algorithm="norm")
        opt.step()

        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
        self._epoch_stats["pg"].append(float(pg_loss.item()))
        self._epoch_stats["vf"].append(float(vf_loss.item()))
        self._epoch_stats["aux"].append(float(aux_loss.item()))
        self._epoch_stats["ent"].append(float(ent.item()))
        self._epoch_stats["kl"].append(approx_kl)

    def on_train_epoch_end(self):
        upd = self.current_epoch + 1
        meta = self._last_rollout_meta
        stats = {k: (float(np.mean(v)) if v else 0.0) for k, v in self._epoch_stats.items()}
        for v in self._epoch_stats.values():
            v.clear()

        sps = self.total_env_steps / max(1e-3, time.time() - self._t0)
        self.log_dict(
            {
                "ppo/pg_loss": stats["pg"],
                "ppo/vf_loss": stats["vf"],
                "ppo/aux_loss": stats["aux"],
                "ppo/ent": stats["ent"],
                "ppo/kl": stats["kl"],
                "ppo/train_r14": meta["train_r14"],
                "ppo/train_r24": meta["train_r24"],
                "ppo/train_avg_r": meta["train_avg_r"],
                "ppo/sps": sps,
            },
            prog_bar=False,
        )

        if upd % 10 == 0 or upd == 1 or upd == self.cfg.ppo_updates:
            rec = {
                "phase": "ppo",
                "upd": upd,
                "steps": self.total_env_steps,
                "sps": round(sps, 1),
                "lr": round(meta["lr"], 6),
                "tier_range": meta["tier_range"],
                "goal_scale": meta["goal_scale"],
                "fail_buf": meta["fail_buf"],
                "pg_loss": round(stats["pg"], 4),
                "vf_loss": round(stats["vf"], 4),
                "aux_loss": round(stats["aux"], 4),
                "ent": round(stats["ent"], 4),
                "kl": round(stats["kl"], 4),
                "train_r14": round(meta["train_r14"], 3),
                "train_r24": round(meta["train_r24"], 3),
                "train_avg_r": round(meta["train_avg_r"], 2),
            }
            print(
                f"[Lightning PPO {upd:03d}/{self.cfg.ppo_updates}] steps={self.total_env_steps:,} ({sps:.0f}/s) "
                f"T{meta['tier_range'][0]}-T{meta['tier_range'][1]}({meta['goal_scale']:.2f}) "
                f"R14={meta['train_r14']*100:4.1f}% R24={meta['train_r24']*100:4.1f}% "
                f"AvgR={meta['train_avg_r']:5.2f} ent={rec['ent']:.3f} kl={rec['kl']:.4f} failBuf={rec['fail_buf']}",
                flush=True,
            )
            with open(self.metrics_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")

    def validation_step(self, batch, batch_idx: int):
        upd = self.current_epoch + 1
        rep = evaluate_policy_600(
            self.model, self.device, label=f"Stage1_PPO_upd{upd}", seeds_per_char=100
        )
        print(format_report_table(rep), flush=True)
        save_report(rep, self.run_dir / f"bench_upd{upd}_600.json")

        val_logs = {
            "bench600/r14": rep["r14_clear_rate"],
            "bench600/r24": rep["r24_clear_rate"],
            "bench600/avg_rounds": rep["avg_rounds"],
            "bench600/med_max_hand": float(rep["clear_max_hand_median"]),
        }
        for c in rep["per_character"]:
            val_logs[f"bench600/r24_{c['character']}"] = c["r24_clear_rate"]
        self.log_dict(val_logs, prog_bar=True, on_step=False, on_epoch=True)


def train_stage1(cfg: Stage1Config) -> Path:
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = "bf16-mixed" if device.type == "cuda" else "32-true"
    model = ScarletGambitNet(d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads)
    print(f"[Stage 1 PyTorch Lightning] Device={device}, precision={precision}, params={count_parameters(model):,}", flush=True)

    tb_logger = TensorBoardLogger(save_dir=str(run_dir), name="tb", version="stage1")
    csv_logger = CSVLogger(save_dir=str(run_dir), name="csv", version="stage1")

    # 1. BC + Lexicographic Critic Warm-Start via Lightning Trainer (skip if resuming PPO ckpt)
    if cfg.bc_updates > 0 and cfg.resume_ckpt is None:
        bc_mod = ScarletBCModule(model, cfg)
        bc_trainer = pl.Trainer(
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=1,
            precision=precision,
            max_epochs=cfg.bc_updates,
            reload_dataloaders_every_n_epochs=1,
            logger=[tb_logger, csv_logger],
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        bc_trainer.fit(bc_mod)
        model.to(device)
        bc_rep = evaluate_policy_600(model, device, label="Stage1_BC_WarmStart", seeds_per_char=100)
        print(format_report_table(bc_rep), flush=True)
        save_report(bc_rep, run_dir / "bench_bc_600.json")
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "report": bc_rep}, run_dir / "ckpt_bc_warmstart.pt")

    # 2. Stage 1 Dual-Policy PPO via Lightning Trainer + ModelCheckpoint
    ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="stage1-ep{epoch:03d}-r24{bench600/r24:.4f}",
        monitor="bench600/r24",
        mode="max",
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")

    ppo_mod = ScarletPPOModule(model, cfg)
    ppo_trainer = pl.Trainer(
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        precision=precision,
        max_epochs=cfg.ppo_updates,
        reload_dataloaders_every_n_epochs=1,
        check_val_every_n_epoch=cfg.eval_every,
        logger=[tb_logger, csv_logger],
        callbacks=[ckpt_cb, lr_cb],
        enable_progress_bar=False,
        enable_model_summary=True,
        num_sanity_val_steps=0,
    )
    ppo_trainer.fit(ppo_mod, ckpt_path=cfg.resume_ckpt)

    best_path = Path(ckpt_cb.best_model_path) if ckpt_cb.best_model_path else (run_dir / "checkpoints" / "last.ckpt")
    # Also save a convenient canonical symlink/copy `ckpt_stage1_best.ckpt`
    canonical_best = run_dir / "ckpt_stage1_best.ckpt"
    if best_path.exists():
        import shutil
        shutil.copy2(best_path, canonical_best)
    print(f"[Stage 1 Done] Best Lightning checkpoint: {canonical_best} (R24={ckpt_cb.best_model_score})", flush=True)
    return canonical_best


if __name__ == "__main__":
    train_stage1(Stage1Config())
