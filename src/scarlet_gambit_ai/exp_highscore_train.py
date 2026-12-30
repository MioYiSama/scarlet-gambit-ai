"""Exponential High-Score Hunter Training Pipeline (PyTorch Lightning).

Breaks out of the ~80M PerJoker local optimum by:
1. Phase A (`ExpBCModule`): Fresh randomly initialized `ScarletGambitNet` (zero conservative
   survival prior!) distilled from our Rust Exponential High-Score Teacher (`highscore_actions()`,
   which reaches 241.5 Trillion & 8.7% >=100M rate on Tier VIII).
2. Phase B (`ExpConvexPPOModule`): Pure Convex High-Score PPO (`reward_mode = 2`, ZERO
   survival/clear/loss rewards: telescoping `phi(M) = ln(1+M) + 0.08 * max(0, ln(1+M) - 12)^2`),
   letting PPO push BOTH survival into R24 AND exponential ceiling beyond the heuristic teacher!
3. Phase C: 50,000-game heavy-tail Tier VIII probe + full 6-dimension interpretability suite.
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
from scarlet_gambit_ai.interpret import run_interpretability_suite
from scarlet_gambit_ai.max_score_exp import compute_all_lmax_targets
from scarlet_gambit_ai.model import (
    MAX_HAND,
    MAX_PTR_STEPS,
    PTR_STOP_IDX,
    ScarletGambitNet,
    count_parameters,
    unpack_obs_dict,
)
from scarlet_gambit_ai.ppo import (
    DummyValLoader,
    RolloutMinibatchLoader,
    stack_rollout_obs,
)


@dataclass
class ExpHighScoreConfig:
    run_dir: str = "runs/exp_highscore"
    seed: int = 7777
    d_model: int = 224
    n_layers: int = 4
    n_heads: int = 8

    # Phase A: Exponential Teacher BC Warm-Start (fresh network!)
    bc_updates: int = 45
    bc_num_envs: int = 192
    bc_rollout_steps: int = 32
    bc_epochs: int = 3
    bc_lr: float = 6e-4

    # Phase B: Convex High-Score PPO (reward_mode = 2, zero clear reward!)
    num_envs: int = 256
    rollout_steps: int = 64
    ppo_updates: int = 150
    ppo_epochs: int = 3
    minibatch_size: int = 1024
    lr: float = 2.2e-4
    lr_final: float = 4.0e-5
    gamma: float = 0.999
    gae_lambda: float = 0.97
    clip_eps: float = 0.18
    ent_coef: float = 0.018
    vf_coef: float = 0.5
    aux_lmax_coef: float = 0.25
    max_grad_norm: float = 0.8
    eval_every: int = 25


class ExpBCModule(pl.LightningModule):
    """Phase A: Distill Rust Exponential High-Score Teacher into a fresh `ScarletGambitNet`."""

    def __init__(self, model: ScarletGambitNet, cfg: ExpHighScoreConfig):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.cfg = cfg
        self.save_hyperparameters(asdict(cfg))

        self.env = _core.PyVecEnv(cfg.bc_num_envs, cfg.seed + 100, 8, 8, 1.0)
        self.env.set_curriculum(8, 8, 1.0, 0.0, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.env.set_reward_mode(2)  # Convex High-Score Potential!
        self.run_dir = Path(cfg.run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self._t0 = time.time()
        self._bc_losses: list[float] = []
        self._v_losses: list[float] = []

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.bc_lr, weight_decay=1e-4)

    def train_dataloader(self):
        obs_steps, prim_steps, sub_steps = [], [], []
        rew_np = np.zeros((self.cfg.bc_rollout_steps, self.cfg.bc_num_envs), dtype=np.float32)
        dones_np = np.zeros((self.cfg.bc_rollout_steps, self.cfg.bc_num_envs), dtype=np.float32)
        outcomes_by_step: list[list[dict[str, Any]]] = []

        for t in range(self.cfg.bc_rollout_steps):
            raw = self.env.get_obs()
            obs_cpu = unpack_obs_dict(raw, torch.device("cpu"))
            p_raw, s_raw = self.env.highscore_actions()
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

        lmax_np, val_mask_np = compute_all_lmax_targets(
            dones_np, outcomes_by_step, self.cfg.bc_num_envs, self.cfg.bc_rollout_steps
        )
        flat_obs = stack_rollout_obs(obs_steps)
        extras = {
            "prim": torch.cat(prim_steps, dim=0),
            "sub": torch.cat(sub_steps, dim=0),
            "ret": torch.from_numpy(ret_np.reshape(-1)),
            "lmax": torch.from_numpy(lmax_np.reshape(-1)),
            "val": torch.from_numpy(val_mask_np.reshape(-1)),
        }
        return RolloutMinibatchLoader(flat_obs, extras, self.cfg.bc_epochs, self.cfg.minibatch_size)

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        opt = self.optimizers()
        assert not isinstance(opt, list)
        ev = self.model.evaluate_actions(batch["obs"], batch["prim"], batch["sub"], ptr_seq=None)
        bc_loss = -ev["log_prob"].mean()
        v_ret_loss = F.smooth_l1_loss(ev["v_return"], batch["ret"])

        mb_val = batch["val"]
        if mb_val.sum() > 0:
            lmax_loss = (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * mb_val
            ).sum() / mb_val.sum().clamp(min=1.0)
        else:
            lmax_loss = torch.zeros((), device=self.device)

        loss = bc_loss + 0.3 * v_ret_loss + 0.25 * lmax_loss
        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt.optimizer, gradient_clip_val=self.cfg.max_grad_norm, gradient_clip_algorithm="norm")
        opt.step()

        self._bc_losses.append(float(bc_loss.item()))
        self._v_losses.append(float((v_ret_loss + lmax_loss).item()))

    def on_train_epoch_end(self):
        avg_bc = float(np.mean(self._bc_losses)) if self._bc_losses else 0.0
        avg_v = float(np.mean(self._v_losses)) if self._v_losses else 0.0
        self._bc_losses.clear()
        self._v_losses.clear()
        self.log("bc/nll", avg_bc)
        self.log("bc/v_loss", avg_v)
        upd = self.current_epoch + 1
        if upd % 10 == 0 or upd == 1 or upd == self.cfg.bc_updates:
            print(
                f"  [ExpBC {upd:03d}/{self.cfg.bc_updates}] bc_nll={avg_bc:.4f} v_loss={avg_v:.4f} t={time.time()-self._t0:.1f}s",
                flush=True,
            )
            with open(self.metrics_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps({"phase": "bc", "upd": upd, "bc_nll": avg_bc, "v_loss": avg_v}) + "\n")


class ExpConvexPPOModule(pl.LightningModule):
    """Phase B: Pure Convex High-Score PPO (`reward_mode = 2`, ZERO clear/survival reward!)."""

    def __init__(self, model: ScarletGambitNet, cfg: ExpHighScoreConfig):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.cfg = cfg
        self.save_hyperparameters(asdict(cfg))

        self.env = _core.PyVecEnv(cfg.num_envs, cfg.seed + 5000, 8, 8, 1.0)
        self.env.set_curriculum(8, 8, 1.0, 0.0, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.env.set_reward_mode(2)  # Convex High-Score Potential!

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
        ge_100m = sum(1 for s in ep_scores if s >= 100_000_000)
        ge_1b = sum(1 for s in ep_scores if s >= 1_000_000_000)
        self._last_rollout_meta = {
            "lr": cur_lr,
            "n_ep": len(ep_outcomes_all),
            "train_r14": float(np.mean([1.0 if o["won_r14"] else 0.0 for o in ep_outcomes_all])) if ep_outcomes_all else 0.0,
            "train_r24": float(np.mean([1.0 if o["won_r24"] else 0.0 for o in ep_outcomes_all])) if ep_outcomes_all else 0.0,
            "train_avg_r": float(np.mean([o["rounds_reached"] for o in ep_outcomes_all])) if ep_outcomes_all else 0.0,
            "train_mean_log_max": float(np.mean([math.log1p(max(0, s)) for s in ep_scores])) if ep_scores else 0.0,
            "train_ge_100m": ge_100m,
            "train_ge_1b": ge_1b,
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
        pg_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)).mean()
        vf_loss = F.smooth_l1_loss(ev["v_return"], batch["ret"])

        mb_val = batch["val"]
        if mb_val.sum() > 0:
            lmax_loss = (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * mb_val
            ).sum() / mb_val.sum().clamp(min=1.0)
        else:
            lmax_loss = torch.zeros((), device=self.device)

        ent_loss = ev["entropy"].mean()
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

        self.log("train/r24", meta.get("train_r24", 0.0))
        self.log("train/mean_log_max", meta.get("train_mean_log_max", 0.0))
        self.log("train/ent", stats["ent"])

        if upd % 10 == 0 or upd == 1 or upd == self.cfg.ppo_updates:
            print(
                f"[ExpPPO {upd:03d}/{self.cfg.ppo_updates}] steps={self.total_env_steps:,} "
                f"r14={meta.get('train_r14', 0)*100:4.1f}% r24={meta.get('train_r24', 0)*100:4.1f}% "
                f"avgR={meta.get('train_avg_r', 0):4.1f} logM={meta.get('train_mean_log_max', 0):.2f} "
                f">=100M:{meta.get('train_ge_100m', 0):2d} >=1B:{meta.get('train_ge_1b', 0):2d} "
                f"maxM={meta.get('train_max', 0):>14,} ent={stats['ent']:.2f} t={time.time()-self._t0:.0f}s",
                flush=True,
            )

        with open(self.metrics_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps({"phase": "ppo", "upd": upd, "steps": self.total_env_steps, **meta, **stats}) + "\n")

    def validation_step(self, batch: Any, batch_idx: int):
        upd = self.current_epoch + 1
        rep = evaluate_policy_600(self.model, self.device, label=f"ExpHighScore_u{upd:03d}", deterministic=True)
        # Composite monitor: reward high P90 log-score (breaks ties cleanly at 100M/1B/10B!)
        p90_log = math.log1p(max(0, int(rep["clear_max_hand_p90"])))
        med_log = math.log1p(max(0, int(rep["clear_max_hand_median"])))
        score_metric = p90_log + 0.5 * med_log + 2.0 * rep["r24_clear_rate"]
        self.log("bench600/r14", rep["r14_clear_rate"])
        self.log("bench600/r24", rep["r24_clear_rate"])
        self.log("bench600/p90_log", p90_log)
        self.log("bench600/score_metric", score_metric)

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
                        "p90": c["clear_max_hand_p90"],
                        "max": c["clear_max_hand_max"],
                    }
                    for c in rep["per_character"]
                },
            }
        )
        (self.run_dir / "trajectory.json").write_text(json.dumps(self.trajectory, indent=2), encoding="utf-8")


@torch.inference_mode()
def act_fast_greedy_bf16(m: ScarletGambitNet, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast pure-inference greedy forward matching model.act(deterministic=True) in native bf16."""
    device = obs["is_shop"].device
    bb = m.encode(obs)
    b = obs["is_shop"].shape[0]
    is_shop = obs["is_shop"] > 0
    shop_a = m.shop_logits(bb, obs).argmax(dim=-1)
    play_t_a = m.play_type_logits(bb, obs).argmax(dim=-1)
    primary = torch.where(is_shop, shop_a, play_t_a)
    sub_arg = torch.zeros(b, dtype=torch.long, device=device)

    is_play = (~is_shop) & (play_t_a == 0)
    play_idx = is_play.nonzero(as_tuple=False).squeeze(-1)
    if play_idx.numel() > 0:
        bits = obs["cand_card_bits"][play_idx]
        denom = bits.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pooled_cards = torch.bmm(bits, bb.hand_tokens[play_idx]) / denom
        cand_q = m.cand_proj(torch.cat([obs["cand_feats"][play_idx], pooled_cards], dim=-1))
        attn_out, _ = m.cand_cross_attn(
            cand_q,
            bb.all_tokens[play_idx],
            bb.all_tokens[play_idx],
            key_padding_mask=bb.all_pad_mask[play_idx],
            need_weights=False,
        )
        cand_h = m.cand_norm(cand_q + attn_out)
        g_exp = bb.global_ctx[play_idx].unsqueeze(1).expand(-1, cand_h.shape[1], -1)
        cand_l = m.cand_score_head(torch.cat([cand_h, g_exp], dim=-1)).squeeze(-1)
        valid = obs["cand_valid"][play_idx] > 0
        safe_valid = valid.clone()
        safe_valid[~safe_valid.any(dim=-1), 0] = True
        sub_arg[play_idx] = cand_l.masked_fill(~safe_valid, -1e9).argmax(dim=-1)

    bounds = obs["wax_target_bounds"].long()
    is_disc = (~is_shop) & (play_t_a == 1)
    is_wax0 = (~is_shop) & (play_t_a == 2) & (bounds[:, 1] > 0)
    is_wax1 = (~is_shop) & (play_t_a == 3) & (bounds[:, 3] > 0)
    ptr_idx = (is_disc | is_wax0 | is_wax1).nonzero(as_tuple=False).squeeze(-1)
    if ptr_idx.numel() > 0:
        n = ptr_idx.shape[0]
        mode_ids = torch.zeros(n, dtype=torch.long, device=device)
        min_t = torch.ones(n, dtype=torch.long, device=device)
        max_t = torch.full((n,), 5, dtype=torch.long, device=device)
        w0 = is_wax0[ptr_idx]
        w1 = is_wax1[ptr_idx]
        if w0.any():
            mode_ids[w0] = obs["wax_ids"][ptr_idx[w0], 0].clamp(1, 18)
            min_t[w0] = bounds[ptr_idx[w0], 0]
            max_t[w0] = bounds[ptr_idx[w0], 1]
        if w1.any():
            mode_ids[w1] = obs["wax_ids"][ptr_idx[w1], 1].clamp(1, 18)
            min_t[w1] = bounds[ptr_idx[w1], 2]
            max_t[w1] = bounds[ptr_idx[w1], 3]
        ph = m.pointer_head
        ht = bb.hand_tokens[ptr_idx]
        hm = obs["hand_mask"][ptr_idx] > 0
        h = torch.tanh(ph.init_proj(torch.cat([bb.global_ctx[ptr_idx], ph.mode_emb(mode_ids)], dim=-1)))
        card_keys = torch.cat([ph.k_proj(ht), ph.stop_key.expand(n, 1, ph.d_model)], dim=1)
        selected = torch.zeros((n, MAX_HAND), dtype=torch.bool, device=device)
        finished = max_t <= 0
        bitmask = torch.zeros(n, dtype=torch.long, device=device)
        for step in range(MAX_PTR_STEPS):
            active = ~finished
            if not active.any():
                break
            avail = hm & (~selected)
            can_stop = (step >= min_t) | (~avail.any(dim=-1))
            must_stop = (step >= max_t) | (~avail.any(dim=-1))
            valid = torch.zeros((n, MAX_HAND + 1), dtype=torch.bool, device=device)
            valid[:, :MAX_HAND] = avail & (~must_stop.unsqueeze(-1))
            valid[:, PTR_STOP_IDX] = can_stop
            valid[~active, PTR_STOP_IDX] = True
            act = ph._step_logits(h, card_keys, valid).argmax(dim=-1)
            is_stop = act == PTR_STOP_IDX
            picked = active & (~is_stop)
            if picked.any():
                safe_idx = act.clamp(0, MAX_HAND - 1)
                selected.scatter_(
                    1,
                    safe_idx.unsqueeze(1),
                    picked.unsqueeze(1) | selected.gather(1, safe_idx.unsqueeze(1)),
                )
                bitmask = bitmask | (picked.long() << safe_idx)
                card_emb = ht.gather(1, safe_idx.view(n, 1, 1).expand(n, 1, ph.d_model)).squeeze(1)
                h = torch.where(picked.unsqueeze(-1), ph.gru(card_emb, h), h)
            finished = finished | is_stop | ((step + 1) >= max_t)
        sub_arg[ptr_idx] = bitmask
    return primary, sub_arg


@torch.inference_mode()
def probe_heavy_tail_50k(model: ScarletGambitNet, device: torch.device, label: str, n_games: int = 50_000) -> dict[str, Any]:
    """Run 50,000 Tier VIII games in native bf16 to measure 100M / 1B / 10B / 100B / 1T tail!"""
    m = model.eval().to(device).to(torch.bfloat16)
    batch_size = 2048
    env = _core.PyVecEnv(batch_size, 555_555, 8, 8, 1.0)
    env.set_curriculum(8, 8, 1.0, 0.0, [1.0] * 6)

    done = 0
    char_n = [0] * 6
    char_r14 = [0] * 6
    char_r24 = [0] * 6
    char_rnd = [0] * 6
    char_max = [0] * 6
    char_100m = [0] * 6
    char_1b = [0] * 6
    all_s: list[int] = []
    clr_s: list[int] = []
    buckets = {">=1M": 0, ">=10M": 0, ">=100M": 0, ">=1B": 0, ">=10B": 0, ">=100B": 0, ">=1T": 0}
    top15: list[dict[str, Any]] = []
    t0 = time.time()

    while done < n_games:
        raw = env.get_obs()
        obs_f = unpack_obs_dict(raw, device)
        obs = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in obs_f.items()}
        p, s = act_fast_greedy_bf16(m, obs)
        _, _, outcomes = env.step(p.cpu().tolist(), s.cpu().tolist())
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
            all_s.append(mh)
            if o["won_r24"]:
                clr_s.append(mh)
            if mh >= 1_000_000:
                buckets[">=1M"] += 1
                if mh >= 10_000_000:
                    buckets[">=10M"] += 1
                    if mh >= 100_000_000:
                        buckets[">=100M"] += 1
                        char_100m[ch] += 1
                        if mh >= 1_000_000_000:
                            buckets[">=1B"] += 1
                            char_1b[ch] += 1
                            if mh >= 10_000_000_000:
                                buckets[">=10B"] += 1
                                if mh >= 100_000_000_000:
                                    buckets[">=100B"] += 1
                                    if mh >= 1_000_000_000_000:
                                        buckets[">=1T"] += 1
            if len(top15) < 15 or mh > top15[-1]["max_hand_score"]:
                top15.append(
                    {
                        "char": CHAR_NAMES[ch],
                        "max_hand_score": mh,
                        "r24": bool(o["won_r24"]),
                        "rnd": int(o["rounds_reached"]),
                    }
                )
                top15.sort(key=lambda x: x["max_hand_score"], reverse=True)
                del top15[15:]

    m.to(torch.float32)
    arr_all = np.asarray(all_s, dtype=np.int64)
    arr_clr = np.asarray(clr_s, dtype=np.int64) if clr_s else np.zeros(1, dtype=np.int64)
    return {
        "label": label,
        "games": done,
        "elapsed_sec": round(time.time() - t0, 1),
        "r14": sum(char_r14) / max(1, done),
        "r24": sum(char_r24) / max(1, done),
        "avg_r": sum(char_rnd) / max(1, done),
        "clr_p50": int(np.percentile(arr_clr, 50)),
        "clr_p90": int(np.percentile(arr_clr, 90)),
        "clr_p99": int(np.percentile(arr_clr, 99)),
        "clr_p999": int(np.percentile(arr_clr, 99.9)),
        "all_max": int(arr_all.max()),
        "buckets": buckets,
        "top15": top15,
        "per_character": [
            {
                "char": CHAR_NAMES[ci],
                "n": char_n[ci],
                "r14": char_r14[ci] / max(1, char_n[ci]),
                "r24": char_r24[ci] / max(1, char_n[ci]),
                "avg_r": char_rnd[ci] / max(1, char_n[ci]),
                "ge_100m": char_100m[ci],
                "ge_1b": char_1b[ci],
                "max": char_max[ci],
            }
            for ci in range(6)
        ],
    }


def run_exp_highscore_pipeline(cfg: ExpHighScoreConfig) -> None:
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Fresh randomly initialized ScarletGambitNet (ZERO conservative survival bias!)
    model = ScarletGambitNet(d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads).to(device)
    print(f"Created FRESH ScarletGambitNet ({count_parameters(model):,} params) on {device}", flush=True)

    # 2. Phase A: Exponential Teacher BC Warm-Start
    print(f"\n=== Phase A: Exponential High-Score BC Warm-Start ({cfg.bc_updates} updates) ===", flush=True)
    bc_mod = ExpBCModule(model, cfg)
    bc_trainer = pl.Trainer(
        max_epochs=cfg.bc_updates,
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        precision="bf16-mixed" if device.type == "cuda" else "32-true",
        reload_dataloaders_every_n_epochs=1,
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
    )
    bc_trainer.fit(bc_mod)
    bc_trainer.save_checkpoint(str(run_dir / "ckpt_exp_bc.ckpt"))

    bc_rep = evaluate_policy_600(model.to(device), device, label="ExpHighScore_AfterBC_u000", deterministic=True)
    print("\n=== AFTER EXPONENTIAL BC (Update 0 before PPO) ===", flush=True)
    print(format_report_table(bc_rep) + "\n", flush=True)
    save_report(bc_rep, run_dir / "bench600_u000_after_bc.json")

    # 3. Phase B: Convex High-Score PPO (reward_mode = 2, ZERO clear/survival reward!)
    print(f"\n=== Phase B: Convex High-Score PPO ({cfg.ppo_updates} updates, reward_mode=2) ===", flush=True)
    ppo_mod = ExpConvexPPOModule(model, cfg)
    ppo_mod.trajectory.append(
        {
            "upd": 0,
            "steps": 0,
            "r14": bc_rep["r14_clear_rate"],
            "r24": bc_rep["r24_clear_rate"],
            "avg_rounds": bc_rep["avg_rounds"],
            "clear_med": bc_rep["clear_max_hand_median"],
            "clear_p90": bc_rep["clear_max_hand_p90"],
            "clear_max": bc_rep["clear_max_hand_max"],
            "per_char": {
                c["character"]: {
                    "r14": c["r14_clear_rate"],
                    "r24": c["r24_clear_rate"],
                    "avg_r": c["avg_rounds"],
                    "med": c["clear_max_hand_median"],
                    "p90": c["clear_max_hand_p90"],
                    "max": c["clear_max_hand_max"],
                }
                for c in bc_rep["per_character"]
            },
        }
    )

    ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir),
        filename="ckpt_exp_highscore_best",
        monitor="bench600/score_metric",
        mode="max",
        save_top_k=1,
        save_last=True,
        save_on_train_epoch_end=False,
        enable_version_counter=False,
    )
    ppo_trainer = pl.Trainer(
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
    ppo_trainer.fit(ppo_mod)
    ppo_trainer.save_checkpoint(str(run_dir / "ckpt_exp_highscore_final.ckpt"))

    best_ckpt = run_dir / "ckpt_exp_highscore_best.ckpt"
    eval_ckpt = best_ckpt if best_ckpt.exists() else (run_dir / "ckpt_exp_highscore_final.ckpt")

    # 4. Phase C: 50,000-game heavy-tail probe + Interpretability!
    from scarlet_gambit_ai.ppo import load_model_from_checkpoint

    best_model = load_model_from_checkpoint(eval_ckpt, device)
    print(f"\n=== Phase C: 50,000-game Heavy-Tail Probe on {eval_ckpt} ===", flush=True)
    probe = probe_heavy_tail_50k(best_model, device, label="ExpHighScore_Best_50k", n_games=50_000)
    (run_dir / "probe_50k.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    print(json.dumps(probe, indent=2), flush=True)

    print("\n=== Phase D: 6-Dimension Interpretability Suite on ExpHighScore ===", flush=True)
    run_interpretability_suite(
        ckpt_path=str(eval_ckpt),
        out_dir_str="runs/interpretability_exp_highscore",
        seeds_per_char=100,
    )


if __name__ == "__main__":
    run_exp_highscore_pipeline(ExpHighScoreConfig())
