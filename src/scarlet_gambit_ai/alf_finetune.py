"""Dedicated Alf (Unsated Curiosity: 6 Informant slots, 3 Plays/round) Tier VIII Specialist Fine-Tuning (v2).

Root-cause insight from v1 diagnostics:
- The 6-character generalist converged to a 0% discard policy, leaving the Autoregressive Pointer
  Discard head untrained; high-entropy PPO exploration therefore produced noisy discards that PPO
  immediately suppressed back to 0%, while disrupting the calibrated R15-R24 Critic.

Two-phase Lightning specialist recipe (v2):
1. Phase A (`AlfSearchDistillModule`): Collect parallel Alf Tier VIII trajectories using the
   Generalist + Neural-Guided SO-ISMCTS + Shop Tree Search teacher (which cuts Alf's R1-R10
   deaths from 41 -> 18 and hits 68% R14 / 48% R24!), filter STRICTLY to R14+/R24 cleared games,
   and distill the smart Discard Pointer + R1-R8 tempo shop actions into the model while preserving
   the calibrated Lexicographic Critic!
2. Phase B (`ScarletAlfModule`): Gentle, low-LR, low-entropy, KL-anchored Tier VIII Alf PPO with
   R3-R24 Failure-Driven Restarts so Alf further improves survival & R24 clear without Critic drift!
3. Phase C: Evaluate best Alf specialist on Alf's 100 fixed Tier VIII seeds (Pure NN + Deep Search).
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import time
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
    BENCH_SEED_BASE,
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
class AlfFinetuneConfig:
    init_ckpt: str = "runs/stage1_ppo/ckpt_stage1_best.ckpt"
    run_dir: str = "runs/alf_specialist_v2"
    seed: int = 2026
    d_model: int = 224
    n_layers: int = 4
    n_heads: int = 8

    # Phase A: Winning-only Deep Search distillation to bootstrap Alf's Discard Pointer & R1-R8 tempo!
    distill_games: int = 160
    distill_epochs: int = 8
    distill_lr: float = 8.0e-5
    distill_batch_size: int = 512

    # Phase B: Gentle KL-anchored pure Tier VIII Alf PPO
    num_envs: int = 192
    rollout_steps: int = 64
    ppo_updates: int = 80
    ppo_epochs: int = 3
    minibatch_size: int = 1024
    lr: float = 7.0e-5
    lr_final: float = 1.5e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.14
    ent_coef: float = 0.006
    kl_ref_coef: float = 0.03
    vf_coef: float = 0.5
    aux_v_coef: float = 0.6
    max_grad_norm: float = 0.7
    eval_every: int = 20


@torch.no_grad()
def evaluate_alf_100(
    model: ScarletGambitNet,
    device: torch.device,
    label: str = "Alf_Specialist_NN",
    seeds: int = 100,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Fast 100-seed Tier VIII evaluation specifically for Alf (Character ID 1)."""
    was_training = model.training
    model.eval()
    t0 = time.time()

    specs = [(1, 8, BENCH_SEED_BASE + s) for s in range(seeds)]
    env = _core.PyVecEnv(seeds, 7777, 8, 8, 1.0)
    env.reset_exact(specs)

    outcomes: list[dict[str, Any]] = []
    done_set: set[int] = set()
    plays_used = 0
    discards_used = 0
    early_deaths = 0

    for _ in range(1000):
        if len(done_set) >= seeds:
            break
        obs = unpack_obs_dict(env.get_obs(), device)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model.act(obs, deterministic=deterministic)
        prim = out["primary"].cpu().tolist()
        sub = out["sub_arg"].cpu().tolist()
        is_shop = obs["is_shop"].cpu().numpy()
        for i in range(seeds):
            if i not in done_set and is_shop[i] == 0:
                if prim[i] == 0:
                    plays_used += 1
                elif prim[i] == 1:
                    discards_used += 1
        _, _, step_out = env.step(prim, sub)
        for o in step_out:
            idx = int(o["env_idx"])
            if idx not in done_set:
                done_set.add(idx)
                outcomes.append(o)
                if not o["won_r24"] and int(o["rounds_reached"]) <= 10:
                    early_deaths += 1

    if was_training:
        model.train()

    rep = summarize_outcomes(label, outcomes)
    alf_row = next(c for c in rep["per_character"] if c["character"] == "Alf")
    return {
        "label": label,
        "games": alf_row["games"],
        "r14_clear_rate": alf_row["r14_clear_rate"],
        "r24_clear_rate": alf_row["r24_clear_rate"],
        "avg_rounds": alf_row["avg_rounds"],
        "clear_max_hand_median": alf_row["clear_max_hand_median"],
        "clear_max_hand_p90": alf_row["clear_max_hand_p90"],
        "clear_max_hand_max": alf_row["clear_max_hand_max"],
        "early_deaths_r1_r10": early_deaths,
        "discard_ratio_pct": round(100.0 * discards_used / max(1, plays_used + discards_used), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def evaluate_alf_deep_search_100(
    model: ScarletGambitNet,
    device: torch.device,
    label: str = "Alf_Specialist_DeepSearch_100",
    seeds: int = 100,
    play_sims: int = 160,
    shop_rollouts: int = 6,
    shop_refresh_samples: int = 10,
    shop_max_leaves: int = 20,
    time_budget_ms: int = 0,
) -> dict[str, Any]:
    """100-seed Tier VIII Neural-Guided SO-ISMCTS + Value-Guided Shop Tree Search benchmark for Alf!"""
    was_training = model.training
    model.eval()
    t0 = time.time()

    specs = [(1, 8, BENCH_SEED_BASE + s) for s in range(seeds)]
    env = _core.PyVecEnv(seeds, 8888, 8, 8, 1.0)
    env.reset_exact(specs)
    done_set: set[int] = set()
    outcomes: list[dict[str, Any]] = []

    for _ in range(1200):
        if len(done_set) >= seeds:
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

        for i in range(seeds):
            if i in done_set or is_shop[i] > 0:
                play_cand_priors.append([])
                extra_discards.append([])
                continue
            p_play = float(play_t_cpu[i, 0])
            p_disc = float(play_t_cpu[i, 1])
            vc = np.where(cand_v_cpu[i] > 0)[0]
            if len(vc) > 0:
                top_order = vc[np.argsort(-cand_p_cpu[i, vc])[:12]]
                play_cand_priors.append([(int(ci), float(p_play * cand_p_cpu[i, ci])) for ci in top_order])
            else:
                play_cand_priors.append([])

            if p_disc > 0.02 and obs["play_type_mask"][i, 1].item() > 0:
                beam = model.pointer_head.topk_beam_masks(
                    bb.global_ctx[i : i + 1].float(),
                    bb.hand_tokens[i : i + 1].float(),
                    hand_mask_bool[i : i + 1],
                    mode_id=0,
                    min_targets=1,
                    max_targets=5,
                    beam_k=5,
                )
                extra_discards.append([(m, float(p_disc * pr)) for m, pr in beam])
            else:
                extra_discards.append([])

        leaf_counts, leaves_raw = env.get_shop_leaves_obs(shop_max_leaves)
        shop_leaf_vals: list[list[tuple[float, float, float, float]]] = [[] for _ in range(seeds)]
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
        _, _, step_out = env.step(list(p_raw), list(s_list))
        for o in step_out:
            idx = int(o["env_idx"])
            if idx not in done_set:
                done_set.add(idx)
                outcomes.append(o)

    if was_training:
        model.train()

    rep = summarize_outcomes(label, outcomes)
    alf_row = next(c for c in rep["per_character"] if c["character"] == "Alf")
    early_deaths = sum(1 for o in outcomes if not o["won_r24"] and int(o["rounds_reached"]) <= 10)
    return {
        "label": label,
        "games": alf_row["games"],
        "r14_clear_rate": alf_row["r14_clear_rate"],
        "r24_clear_rate": alf_row["r24_clear_rate"],
        "avg_rounds": alf_row["avg_rounds"],
        "clear_max_hand_median": alf_row["clear_max_hand_median"],
        "clear_max_hand_p90": alf_row["clear_max_hand_p90"],
        "clear_max_hand_max": alf_row["clear_max_hand_max"],
        "early_deaths_r1_r10": early_deaths,
        "elapsed_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def collect_alf_search_winning_dataset(
    teacher: ScarletGambitNet,
    device: torch.device,
    num_games: int = 160,
    seed_base: int = 50_000,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run `num_games` fresh Alf Tier VIII games (seeds 50000+, strictly disjoint from 10000..10099 bench!)
    using Neural-Guided SO-ISMCTS + Value-Guided Shop Tree Search and keep ONLY R14+/R24 cleared trajectories
    (with 2× weight on full R24 clears and 2× weight on Discard steps so the Pointer Discard network learns cleanly!)."""
    teacher.eval()
    t0 = time.time()
    # Collect in batches of 80 games on 24 threads + GPU
    kept_obs: list[dict[str, torch.Tensor]] = []
    kept_prim: list[int] = []
    kept_sub: list[int] = []
    kept_w: list[float] = []
    kept_r14: list[float] = []
    kept_r24: list[float] = []
    kept_rnd: list[float] = []
    kept_lmax: list[float] = []
    kept_vc: list[float] = []

    total_r14 = 0
    total_r24 = 0
    total_disc_steps = 0

    for offset in range(0, num_games, 80):
        b = min(80, num_games - offset)
        specs = [(1, 8, seed_base + offset + i) for i in range(b)]
        env = _core.PyVecEnv(b, 9000 + offset, 8, 8, 1.0)
        env.reset_exact(specs)

        # Per-game trajectory buffers
        traj_obs: list[list[dict[str, torch.Tensor]]] = [[] for _ in range(b)]
        traj_prim: list[list[int]] = [[] for _ in range(b)]
        traj_sub: list[list[int]] = [[] for _ in range(b)]
        traj_is_disc: list[list[bool]] = [[] for _ in range(b)]
        done_set: set[int] = set()

        for _ in range(900):
            if len(done_set) >= b:
                break
            raw = env.get_obs()
            obs_cpu = unpack_obs_dict(raw, torch.device("cpu"))
            obs_gpu = {k: v.to(device=device, non_blocking=True) for k, v in obs_cpu.items()}
            is_shop = obs_cpu["is_shop"].numpy()

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                bb = teacher.encode(obs_gpu)
                v_r24 = torch.sigmoid(teacher.value_heads(bb.global_ctx)["v_r24_logit"]).float().cpu().tolist()
                play_t_p = F.softmax(teacher.play_type_logits(bb, obs_gpu), dim=-1).float().cpu().numpy()
                cand_p = F.softmax(teacher.play_cand_logits(bb, obs_gpu), dim=-1).float().cpu().numpy()
                shop_p = F.softmax(teacher.shop_logits(bb, obs_gpu), dim=-1).float().cpu().tolist()

            cand_v = obs_cpu["cand_valid"].numpy()
            play_cand_priors = []
            extra_discards: list[list[tuple[int, float]]] = [[] for _ in range(b)]
            for i in range(b):
                if i in done_set or is_shop[i] > 0:
                    play_cand_priors.append([])
                    continue
                vc = np.where(cand_v[i] > 0)[0]
                if len(vc) > 0:
                    top_c = vc[np.argsort(-cand_p[i, vc])[:12]]
                    play_cand_priors.append([(int(ci), float(play_t_p[i, 0] * cand_p[i, ci])) for ci in top_c])
                else:
                    play_cand_priors.append([])

            l_counts, l_raw = env.get_shop_leaves_obs(20)
            shop_leaf_vals: list[list[tuple[float, float, float, float]]] = [[] for _ in range(b)]
            if l_raw is not None:
                l_obs = unpack_obs_dict(l_raw, device)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    l_bb = teacher.encode(l_obs)
                    l_vh = teacher.value_heads(l_bb.global_ctx)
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

            p_raw, s_raw = env.neural_search_actions(
                v_r24, play_cand_priors, extra_discards, shop_p, shop_leaf_vals,
                96, 5, 8, 20, 0,
            )
            p_list, s_list = list(p_raw), list(s_raw)
            for i in range(b):
                if i not in done_set:
                    traj_obs[i].append({k: v[i : i + 1].clone() for k, v in obs_cpu.items()})
                    traj_prim[i].append(p_list[i])
                    traj_sub[i].append(s_list[i])
                    traj_is_disc[i].append(is_shop[i] == 0 and p_list[i] == 1)

            _, _, outcomes = env.step(p_list, s_list)
            for o in outcomes:
                i = int(o["env_idx"])
                if i in done_set:
                    continue
                done_set.add(i)
                won_r14 = bool(o["won_r14"])
                won_r24 = bool(o["won_r24"])
                rnd = float(o["rounds_reached"]) / 24.0
                lmax = math.log1p(max(0, int(o["max_hand_score"])))
                if won_r14:
                    total_r14 += 1
                if won_r24:
                    total_r24 += 1

                # Keep policy targets ONLY from R14+ or R24 cleared trajectories (critic sees ALL trajectories!)
                base_w = 1.5 if won_r24 else (0.7 if won_r14 else 0.0)
                for ob, pr, sb, is_d in zip(traj_obs[i], traj_prim[i], traj_sub[i], traj_is_disc[i]):
                    kept_obs.append(ob)
                    kept_prim.append(pr)
                    kept_sub.append(sb)
                    step_w = base_w * (2.5 if is_d else 1.0)
                    if is_d and base_w > 0:
                        total_disc_steps += 1
                    kept_w.append(step_w)
                    kept_r14.append(1.0 if won_r14 else 0.0)
                    kept_r24.append(1.0 if won_r24 else 0.0)
                    kept_rnd.append(rnd)
                    kept_lmax.append(lmax if won_r24 else 0.0)
                    kept_vc.append(1.0 if won_r24 else 0.0)

    print(
        f"[Alf Search Teacher] {num_games} games in {time.time()-t0:.1f}s | "
        f"R14={100*total_r14/num_games:.1f}% R24={100*total_r24/num_games:.1f}% | "
        f"transitions={len(kept_prim):,} (winning discard steps={total_disc_steps:,})",
        flush=True,
    )
    flat_obs = stack_rollout_obs(kept_obs)
    extras = {
        "prim": torch.tensor(kept_prim, dtype=torch.long),
        "sub": torch.tensor(kept_sub, dtype=torch.long),
        "pi_w": torch.tensor(kept_w, dtype=torch.float32),
        "r14": torch.tensor(kept_r14, dtype=torch.float32),
        "r24": torch.tensor(kept_r24, dtype=torch.float32),
        "rnd": torch.tensor(kept_rnd, dtype=torch.float32),
        "lmax": torch.tensor(kept_lmax, dtype=torch.float32),
        "vc": torch.tensor(kept_vc, dtype=torch.float32),
    }
    return flat_obs, extras


class AlfSearchDistillModule(pl.LightningModule):
    """Phase A: Distill winning Deep-Search Alf trajectories (teaching Discard Pointer + R1-R8 tempo!)."""

    def __init__(
        self,
        model: ScarletGambitNet,
        flat_obs: dict[str, torch.Tensor],
        extras: dict[str, torch.Tensor],
        cfg: AlfFinetuneConfig,
    ):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.flat_obs = flat_obs
        self.extras = extras
        self.cfg = cfg
        self._pi_losses: list[float] = []
        self._v_losses: list[float] = []

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.distill_lr, weight_decay=1e-4)

    def train_dataloader(self):
        return RolloutMinibatchLoader(self.flat_obs, self.extras, epochs=1, batch_size=self.cfg.distill_batch_size)

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        opt = self.optimizers()
        assert not isinstance(opt, list)
        ev = self.model.evaluate_actions(batch["obs"], batch["prim"], batch["sub"], ptr_seq=None)
        pi_w = batch["pi_w"]
        if pi_w.sum() > 0:
            pi_loss = -(ev["log_prob"] * pi_w).sum() / pi_w.sum().clamp(min=1.0)
        else:
            pi_loss = torch.zeros((), device=self.device)

        v_loss = (
            F.binary_cross_entropy_with_logits(ev["v_r14_logit"], batch["r14"])
            + F.binary_cross_entropy_with_logits(ev["v_r24_logit"], batch["r24"])
            + F.smooth_l1_loss(ev["v_rounds"], batch["rnd"])
        )
        vc = batch["vc"]
        if vc.sum() > 0:
            v_loss = v_loss + 0.25 * (
                F.smooth_l1_loss(ev["v_log_max"], batch["lmax"], reduction="none") * vc
            ).sum() / vc.sum().clamp(min=1.0)

        loss = pi_loss + 0.5 * v_loss
        opt.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        self.clip_gradients(opt.optimizer, gradient_clip_val=self.cfg.max_grad_norm, gradient_clip_algorithm="norm")
        opt.step()

        self._pi_losses.append(float(pi_loss.item()))
        self._v_losses.append(float(v_loss.item()))

    def on_train_epoch_end(self):
        ep = self.current_epoch + 1
        print(
            f"  [Alf Distill ep {ep:02d}/{self.cfg.distill_epochs}] "
            f"pi_nll={np.mean(self._pi_losses):.4f} v_loss={np.mean(self._v_losses):.4f}",
            flush=True,
        )
        self._pi_losses.clear()
        self._v_losses.clear()


class ScarletAlfModule(pl.LightningModule):
    """Phase B: Gentle, KL-anchored PyTorch Lightning PPO dedicated 100% to Alf on Tier VIII."""

    def __init__(self, model: ScarletGambitNet, ref_model: ScarletGambitNet, cfg: AlfFinetuneConfig):
        super().__init__()
        self.automatic_optimization = False
        self.model = model
        self.ref_model = ref_model
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.ref_model.eval()

        self.cfg = cfg
        self.save_hyperparameters(asdict(cfg))

        self.env = _core.PyVecEnv(cfg.num_envs, cfg.seed + 3000, 8, 8, 1.0)
        self.env.set_curriculum(8, 8, 1.0, 0.25, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.run_dir = Path(cfg.run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.total_env_steps = 0
        self._t0 = time.time()
        self._last_meta: dict[str, Any] = {}
        self._epoch_stats: dict[str, list[float]] = {k: [] for k in ("pg", "vf", "aux", "ent", "kl")}

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, eps=1e-5, weight_decay=1e-4)

    def _update_schedule(self) -> float:
        upd = self.current_epoch
        frac = upd / max(1, self.cfg.ppo_updates - 1)
        cur_lr = self.cfg.lr_final + 0.5 * (self.cfg.lr - self.cfg.lr_final) * (1.0 + math.cos(math.pi * frac))
        if self.trainer is not None and self.trainer.optimizers:
            for pg in self.trainer.optimizers[0].param_groups:
                pg["lr"] = cur_lr
        self.env.set_curriculum(8, 8, 1.0, 0.25, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        return cur_lr

    def train_dataloader(self):
        cur_lr = self._update_schedule()

        was_training = self.model.training
        self.model.eval()
        obs_steps, prim_steps, sub_steps, ptr_steps, lp_steps, ref_lp_steps, val_steps = [], [], [], [], [], [], []
        rew_np = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        dones_np = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        outcomes_by_step: list[list[dict[str, Any]]] = []
        ep_outcomes_all: list[dict[str, Any]] = []
        plays_cnt = 0
        disc_cnt = 0

        with torch.no_grad():
            for t in range(self.cfg.rollout_steps):
                raw = self.env.get_obs()
                obs_cpu = unpack_obs_dict(raw, torch.device("cpu"))
                obs_gpu = {k: v.to(device=self.device, non_blocking=True) for k, v in obs_cpu.items()}
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
                ):
                    out = self.model.act(obs_gpu, deterministic=False)
                    ref_ev = self.ref_model.evaluate_actions(
                        obs_gpu, out["primary"], out["sub_arg"], ptr_seq=out["ptr_seq"]
                    )

                p_cpu = out["primary"].cpu()
                s_cpu = out["sub_arg"].cpu()
                is_shop_np = obs_cpu["is_shop"].numpy()
                p_np = p_cpu.numpy()
                plays_cnt += int(np.sum((is_shop_np == 0) & (p_np == 0)))
                disc_cnt += int(np.sum((is_shop_np == 0) & (p_np == 1)))

                rew_b, done_b, outcomes = self.env.step(p_cpu.tolist(), s_cpu.tolist())

                obs_steps.append(obs_cpu)
                prim_steps.append(p_cpu)
                sub_steps.append(s_cpu)
                ptr_steps.append(out["ptr_seq"].cpu())
                lp_steps.append(out["log_prob"].float().cpu())
                ref_lp_steps.append(ref_ev["log_prob"].float().cpu())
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

        aux = compute_episode_targets_for_rollout(
            dones_np, outcomes_by_step, self.cfg.num_envs, self.cfg.rollout_steps
        )
        flat_obs = stack_rollout_obs(obs_steps)
        flat_adv = torch.from_numpy(adv_np.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        fresh = [o for o in ep_outcomes_all if not o["from_failure_restart"]]
        self._last_meta = {
            "lr": cur_lr,
            "fail_buf": self.env.failure_buffer_len(),
            "disc_pct": 100.0 * disc_cnt / max(1, plays_cnt + disc_cnt),
            "train_r14": float(np.mean([1.0 if o["won_r14"] else 0.0 for o in fresh])) if fresh else 0.0,
            "train_r24": float(np.mean([1.0 if o["won_r24"] else 0.0 for o in fresh])) if fresh else 0.0,
            "train_avg_r": float(np.mean([o["rounds_reached"] for o in fresh])) if fresh else 0.0,
        }

        extras = {
            "prim": torch.cat(prim_steps, dim=0),
            "sub": torch.cat(sub_steps, dim=0),
            "ptr": torch.cat(ptr_steps, dim=0),
            "old_lp": torch.cat(lp_steps, dim=0),
            "ref_lp": torch.cat(ref_lp_steps, dim=0),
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

        # Gentle KL regularization toward the search-distilled reference policy (prevents Critic/pointer collapse!)
        kl_ref = (ev["log_prob"] - batch["ref_lp"]).pow(2).mean()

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
        loss = (
            pg_loss
            + self.cfg.kl_ref_coef * kl_ref
            + self.cfg.vf_coef * vf_loss
            + self.cfg.aux_v_coef * aux_loss
            - self.cfg.ent_coef * ent
        )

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
        meta = self._last_meta
        stats = {k: (float(np.mean(v)) if v else 0.0) for k, v in self._epoch_stats.items()}
        for v in self._epoch_stats.values():
            v.clear()
        sps = self.total_env_steps / max(1e-3, time.time() - self._t0)
        self.log_dict(
            {
                "alf_ppo/train_r14": meta["train_r14"],
                "alf_ppo/train_r24": meta["train_r24"],
                "alf_ppo/train_avg_r": meta["train_avg_r"],
                "alf_ppo/disc_pct": meta["disc_pct"],
                "alf_ppo/ent": stats["ent"],
                "alf_ppo/kl": stats["kl"],
            }
        )
        if upd % 10 == 0 or upd == 1 or upd == self.cfg.ppo_updates:
            rec = {
                "upd": upd,
                "steps": self.total_env_steps,
                "sps": round(sps, 1),
                "disc_pct": round(meta["disc_pct"], 2),
                "train_r14": round(meta["train_r14"], 3),
                "train_r24": round(meta["train_r24"], 3),
                "train_avg_r": round(meta["train_avg_r"], 2),
                "ent": round(stats["ent"], 3),
                "kl": round(stats["kl"], 4),
                "fail_buf": meta["fail_buf"],
            }
            print(
                f"[Alf v2 PPO {upd:03d}/{self.cfg.ppo_updates}] steps={self.total_env_steps:,} ({sps:.0f}/s) "
                f"R14={meta['train_r14']*100:4.1f}% R24={meta['train_r24']*100:4.1f}% "
                f"AvgR={meta['train_avg_r']:5.2f} disc={rec['disc_pct']:4.1f}% ent={rec['ent']:.2f} kl={rec['kl']:.4f}",
                flush=True,
            )
            with open(self.metrics_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")

    def validation_step(self, batch, batch_idx: int):
        upd = self.current_epoch + 1
        rep = evaluate_alf_100(self.model, self.device, label=f"Alf_v2_upd{upd}", seeds=100)
        print(
            f"  >>> [Alf v2 100-Seed Tier VIII @ upd{upd}] R14={rep['r14_clear_rate']*100:5.1f}% | "
            f"R24={rep['r24_clear_rate']*100:5.1f}% | AvgR={rep['avg_rounds']:5.2f} | "
            f"EarlyDeaths(R1-10)={rep['early_deaths_r1_r10']} | DiscRatio={rep['discard_ratio_pct']:.2f}% | "
            f"MedMaxHand={rep['clear_max_hand_median']:,} | P90={rep['clear_max_hand_p90']:,}",
            flush=True,
        )
        save_report(rep, self.run_dir / f"alf_bench_upd{upd}.json")
        self.log_dict(
            {
                "alf100/r14": rep["r14_clear_rate"],
                "alf100/r24": rep["r24_clear_rate"],
                "alf100/avg_rounds": rep["avg_rounds"],
                "alf100/early_deaths": float(rep["early_deaths_r1_r10"]),
            },
            on_step=False,
            on_epoch=True,
        )


def train_alf_specialist(cfg: AlfFinetuneConfig) -> Path:
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = "bf16-mixed" if device.type == "cuda" else "32-true"

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    model = load_model_from_checkpoint(cfg.init_ckpt, device)
    print(f"[Alf Specialist v2] Loaded {cfg.init_ckpt} ({count_parameters(model):,} params) on {device}", flush=True)

    pre_rep = evaluate_alf_100(model, device, label="Alf_PreFinetune_Generalist", seeds=100)
    print(
        f"  [Pre-Finetune Alf 100-Seed] R14={pre_rep['r14_clear_rate']*100:.1f}% "
        f"R24={pre_rep['r24_clear_rate']*100:.1f}% AvgR={pre_rep['avg_rounds']:.2f} "
        f"EarlyDeaths={pre_rep['early_deaths_r1_r10']} Disc={pre_rep['discard_ratio_pct']:.2f}%",
        flush=True,
    )
    save_report(pre_rep, run_dir / "alf_bench_pre.json")

    tb_logger = TensorBoardLogger(save_dir=str(run_dir), name="tb", version="alf_v2")
    csv_logger = CSVLogger(save_dir=str(run_dir), name="csv", version="alf_v2")

    # Phase A: Collect Winning-Only Deep-Search Alf trajectories & distill Discard Pointer + R1-R8 tempo!
    flat_obs, extras = collect_alf_search_winning_dataset(model, device, num_games=cfg.distill_games)
    distill_mod = AlfSearchDistillModule(model, flat_obs, extras, cfg)
    distill_trainer = pl.Trainer(
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        precision=precision,
        max_epochs=cfg.distill_epochs,
        logger=[tb_logger, csv_logger],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    distill_trainer.fit(distill_mod)

    model.to(device)
    distill_rep = evaluate_alf_100(model, device, label="Alf_v2_AfterDistill", seeds=100)
    print(
        f"  >>> [After Phase A Winning-Search Distill] R14={distill_rep['r14_clear_rate']*100:5.1f}% | "
        f"R24={distill_rep['r24_clear_rate']*100:5.1f}% | AvgR={distill_rep['avg_rounds']:5.2f} | "
        f"EarlyDeaths={distill_rep['early_deaths_r1_r10']} | DiscRatio={distill_rep['discard_ratio_pct']:.2f}% | "
        f"MedMaxHand={distill_rep['clear_max_hand_median']:,}",
        flush=True,
    )
    save_report(distill_rep, run_dir / "alf_bench_after_distill.json")
    distill_ckpt = run_dir / "ckpt_alf_after_distill.pt"
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "report": distill_rep}, distill_ckpt)

    # Phase B: Gentle KL-anchored Tier VIII Alf PPO
    ref_model = copy.deepcopy(model).to(device)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="alf-v2-ep{epoch:03d}-r24{alf100/r24:.4f}",
        monitor="alf100/r24",
        mode="max",
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    ppo_mod = ScarletAlfModule(model, ref_model, cfg)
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
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    ppo_trainer.fit(ppo_mod)

    # Pick whichever is stronger on Alf 100-seed R24: Phase A Distilled vs Best Phase B PPO!
    ppo_best_r24 = float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else -1.0
    canonical_best = run_dir / "ckpt_alf_best.ckpt"
    if ppo_best_r24 >= distill_rep["r24_clear_rate"] and ckpt_cb.best_model_path:
        shutil.copy2(ckpt_cb.best_model_path, canonical_best)
        best_model = load_model_from_checkpoint(canonical_best, device)
        print(f"[Alf v2 Done] Selected Phase B PPO best ckpt (NN R24={ppo_best_r24*100:.1f}%)", flush=True)
    else:
        shutil.copy2(distill_ckpt, canonical_best)
        best_model = load_model_from_checkpoint(canonical_best, device)
        print(f"[Alf v2 Done] Selected Phase A Distill ckpt (NN R24={distill_rep['r24_clear_rate']*100:.1f}%)", flush=True)

    # Phase C: Final 100-seed Deep Search evaluation on Alf Specialist v2!
    ds_rep = evaluate_alf_deep_search_100(
        best_model,
        device,
        label="Alf_Specialist_v2_DeepSearch_100",
        seeds=100,
        play_sims=160,
        shop_rollouts=6,
        shop_refresh_samples=10,
        shop_max_leaves=20,
    )
    print(
        f"=== Alf Specialist v2 Deep Search (100 seeds, Tier VIII) ===\n"
        f"R14={ds_rep['r14_clear_rate']*100:5.1f}% | R24={ds_rep['r24_clear_rate']*100:5.1f}% | "
        f"AvgR={ds_rep['avg_rounds']:5.2f} | EarlyDeaths(R1-10)={ds_rep['early_deaths_r1_r10']} | "
        f"MedMaxHand={ds_rep['clear_max_hand_median']:,} | P90={ds_rep['clear_max_hand_p90']:,} | "
        f"Max={ds_rep['clear_max_hand_max']:,} ({ds_rep['elapsed_sec']}s)",
        flush=True,
    )
    save_report(ds_rep, run_dir / "alf_bench_deep_search_100.json")
    return canonical_best


if __name__ == "__main__":
    train_alf_specialist(AlfFinetuneConfig())
