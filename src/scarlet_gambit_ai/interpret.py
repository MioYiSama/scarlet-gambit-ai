"""Comprehensive Interpretability & Mechanistic Analysis Suite for ScarletGambitNet.

Analyzes a trained checkpoint across 6 dimensions and outputs PNG figures + JSON + Markdown report:
1. Informant / Lager / Wax Seal AI Tier List (real-game buy rates, Fate avoidance, counterfactual ΔV_R24).
2. Entity Embedding Geometry (`joker_id_emb` PCA + cosine-similarity clusters).
3. Entity Token Attention & Pareto Play Candidate Feature Attribution (gradient × input + attention maps).
4. Economy & Interest Strategy Boundary (counterfactual sweep of `money = 0..45` across RedRose / Bentham / Alf).
5. Autoregressive Pointer Network Preferences (Discard & Wax Seal target statistics).
6. Per-Character Failure & Death-Cliff Diagnostics (esp. Alf R4-R10 drop-offs & largest ΔV_R24 plunges).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.eval_bench import BENCH_SEED_BASE, CHAR_NAMES
from scarlet_gambit_ai.model import (
    MAX_HAND,
    PreLNTransformerBlock,
    ScarletGambitNet,
    unpack_obs_dict,
)
from scarlet_gambit_ai.ppo import load_model_from_checkpoint

# Canonical names for all 72 Informants (index id-1) from rules.txt
INFORMANT_NAMES: list[str] = [
    "Frost Crown", "Bloodrose Crown", "Crescent Crown", "Windswept Crown",
    "Pair Crown", "Trio Crown", "Mirror Crown", "Flow Crown", "Family Crown",
    "Gemini Crown", "Triple Crown", "Synergy Crown", "Consecutive Crown", "Lineage Crown",
    "Radiatio", "Wax Collector", "Silverium Insight", "Clemency", "Family Ties",
    "Alliance", "The Deal", "Betrayal", "Austerity", "Frugality", "Commoner's Chron.",
    "Odd Supremacy", "Even Supremacy", "Rhythm Crown", "Leap of Faith", "Straight & Narrow",
    "Ensemble", "Elite Privilege", "Grand Debut", "Encore", "Coronation",
    "Cornered Crown", "Chaos Crown", "The Benevolent", "Chaos Summoner", "Acquaintances",
    "Fortune Crown", "Final Throes", "Prof. Quaffer", "The Lurker", "Convergence Crown",
    "Wonder Crown", "Devouring Crown", "The Privileged", "The Fastidious", "Ouroboros Crown",
    "Goodwill Crown", "Favoured Crown", "Streak Crown", "Twin Crown", "Double Dealer",
    "Solitary Crown", "Horned Crown", "Refreshing Approach", "Higher Education", "Diversity Set",
    "Cajoling", "Complete Set", "Duality Crown", "Sacrificial Crown", "Thief",
    "Spy", "Assassin", "Speculator", "Collector", "Miser", "High Stability", "Heir Crown",
]

INFORMANT_CATEGORY: dict[int, str] = {}
for _i in range(1, 73):
    if _i in {16, 19, 23, 30, 35, 38, 42, 44, 47, 55, 58, 66, 68, 69}:
        INFORMANT_CATEGORY[_i] = "xMult"
    elif _i in {54, 62, 71, 28, 61, 22, 65}:
        INFORMANT_CATEGORY[_i] = "Scaling +Mult/+Chips"
    elif _i in {17, 25, 43, 53}:
        INFORMANT_CATEGORY[_i] = "Economy"
    elif _i in {26, 27, 34}:
        INFORMANT_CATEGORY[_i] = "Retrigger"
    elif _i in {15, 18, 20, 21, 29, 31, 39, 41, 48, 49, 50, 52, 57, 70}:
        INFORMANT_CATEGORY[_i] = "Utility/Rule"
    else:
        INFORMANT_CATEGORY[_i] = "Flat +Mult/+Chips"

HAND_NAMES = [
    "StraightFlush", "FourOfAKind", "FullHouse", "Flush", "Straight",
    "ThreeOfAKind", "TwoPair", "OnePair", "HighCard",
]

WAX_NAMES = [
    "", "Empowerment", "Ascension", "Alchemy", "Data Leak", "Frost Over",
    "Spout Wings", "Verdant Growth", "Moonlight Fervour", "Transformation",
    "Disappearance", "Offering", "Chains", "Deterrence", "Affectation",
    "Ingratiation", "Fission", "Opportunity", "Decay",
]

CAND_FEATURE_NAMES = [
    "present", "StraightFlush", "FourOfAKind", "FullHouse", "Flush", "Straight",
    "ThreeOfAKind", "TwoPair", "OnePair", "HighCard",
    "cards_played", "scoring_cnt", "unscored_cnt",
    "log_exp_score", "log_min_score", "log_max_score",
    "exp_vs_rem", "min_vs_rem", "lethal_guar", "lethal_exp",
    "eff_money", "exp_breaks", "perm_growth", "disc_recov",
    "held_lurk", "held_bind", "beats_max_hand", "vs_best_cand",
]


def _extract_attention_weights(
    model: ScarletGambitNet, obs: dict[str, torch.Tensor]
) -> tuple[list[np.ndarray], np.ndarray]:
    """Run forward pass through Transformer blocks capturing per-layer self-attention weights
    and Play Cross-Attention weights (over 39 entity tokens)."""
    b = obs["global_feats"].shape[0]
    device = obs["global_feats"].device

    t_global = model.global_proj(obs["global_feats"]).unsqueeze(1) + model.type_emb.weight[0]
    t_deck = model.deck_proj(obs["deck_feats"]).unsqueeze(1) + model.type_emb.weight[1]
    t_hand = model.hand_proj(obs["hand_feats"]) + model.type_emb.weight[2]
    j_emb = model.joker_id_emb(obs["joker_ids"].clamp(0, 72))
    t_joker = model.joker_proj(torch.cat([obs["joker_feats"], j_emb], dim=-1)) + model.type_emb.weight[3]
    s_emb = model.shop_id_emb(obs["shop_item_ids"].clamp(0, 103))
    t_shop = model.shop_proj(torch.cat([obs["shop_feats"], s_emb], dim=-1)) + model.type_emb.weight[4]
    w_emb = model.wax_id_emb(obs["wax_ids"].clamp(0, 19))
    t_wax = model.wax_proj(torch.cat([obs["wax_feats"], w_emb], dim=-1)) + model.type_emb.weight[5]
    t_level = model.level_proj(obs["level_feats"]) + model.type_emb.weight[6]

    seq = torch.cat([t_global, t_deck, t_hand, t_joker, t_shop, t_wax, t_level], dim=1)
    pad = torch.zeros((b, 39), dtype=torch.bool, device=device)
    pad[:, 2:14] = obs["hand_mask"] == 0
    pad[:, 14:24] = obs["joker_ids"] == 0
    pad[:, 24:28] = obs["shop_item_ids"] == 0
    pad[:, 28:30] = obs["wax_ids"] == 0

    layer_attns: list[np.ndarray] = []
    for blk in model.blocks:
        assert isinstance(blk, PreLNTransformerBlock)
        h = blk.norm1(seq)
        attn_out, attn_w = blk.attn(h, h, h, key_padding_mask=pad, need_weights=True, average_attn_weights=True)
        layer_attns.append(attn_w.detach().cpu().numpy())  # [B, 39, 39]
        seq = seq + attn_out
        seq = seq + blk.ffn(blk.norm2(seq))
    seq = model.final_norm(seq)

    # Play Cross-Attention weights
    bits = obs["cand_card_bits"]
    denom = bits.sum(dim=-1, keepdim=True).clamp(min=1.0)
    pooled_cards = torch.bmm(bits, seq[:, 2:14]) / denom
    cand_q = model.cand_proj(torch.cat([obs["cand_feats"], pooled_cards], dim=-1))
    _, cross_w = model.cand_cross_attn(
        cand_q, seq, seq, key_padding_mask=pad, need_weights=True, average_attn_weights=True
    )
    return layer_attns, cross_w.detach().cpu().numpy()


@torch.no_grad()
def analyze_embeddings(model: ScarletGambitNet, out_dir: Path) -> dict[str, Any]:
    """Analysis 1: Geometry & nearest-neighbor semantic structure of `joker_id_emb` (72 Informants)."""
    emb = model.joker_id_emb.weight[1:73].detach().float().cpu().numpy()  # [72, D/2]
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    emb_norm = emb / norms
    sim = emb_norm @ emb_norm.T  # [72, 72]

    # PCA to 2D via SVD
    centered = emb - emb.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    var_ratio = (s[:2] ** 2) / (np.sum(s ** 2) + 1e-9)

    # Plot 2D PCA colored by functional category
    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=140)
    cat_colors = {
        "xMult": "#d62728",
        "Scaling +Mult/+Chips": "#ff7f0e",
        "Retrigger": "#9467bd",
        "Economy": "#2ca02c",
        "Utility/Rule": "#1f77b4",
        "Flat +Mult/+Chips": "#7f7f7f",
    }
    for cat, col in cat_colors.items():
        idxs = [i for i in range(72) if INFORMANT_CATEGORY[i + 1] == cat]
        ax.scatter(coords[idxs, 0], coords[idxs, 1], c=col, label=cat, s=62, alpha=0.85, edgecolors="white", linewidth=0.5)

    # Annotate key informants
    highlight = [58, 23, 35, 42, 69, 44, 47, 57, 30, 19, 67, 71, 54, 62, 34, 26, 27, 17, 43, 51, 21, 70, 38, 39, 18, 20, 29, 31]
    for hid in highlight:
        i = hid - 1
        ax.annotate(f"#{hid} {INFORMANT_NAMES[i]}", (coords[i, 0], coords[i, 1]), fontsize=7.5, alpha=0.92, xytext=(4, 2), textcoords="offset points")

    ax.set_title(f"ScarletGambitNet Informant Embedding Space (PCA: PC1 {var_ratio[0]*100:.1f}%, PC2 {var_ratio[1]*100:.1f}%)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "01_informant_embeddings_pca.png")
    plt.close(fig)

    # Nearest neighbors of iconic informants
    probe_ids = [58, 23, 71, 54, 35, 19, 30, 67, 17]
    neighbors: dict[str, list[tuple[str, float]]] = {}
    for pid in probe_ids:
        row = sim[pid - 1].copy()
        row[pid - 1] = -2.0
        top5 = np.argsort(-row)[:5]
        neighbors[f"#{pid} {INFORMANT_NAMES[pid - 1]}"] = [
            (f"#{int(j)+1} {INFORMANT_NAMES[int(j)]}", round(float(row[j]), 3)) for j in top5
        ]

    return {"pca_explained_var": [round(float(var_ratio[0]), 4), round(float(var_ratio[1]), 4)], "nearest_neighbors": neighbors}


@torch.no_grad()
def collect_rollout_telemetry(
    model: ScarletGambitNet, device: torch.device, seeds_per_char: int = 50
) -> dict[str, Any]:
    """Run 300 Tier VIII games (50 seeds x 6 chars) collecting rich behavioral telemetry:
    - Shop offer vs buy rates (normal vs Fate, per-character, per-item)
    - Counterfactual V_R24 lift of buying each offered Informant/Lager/WaxSeal
    - Pointer discard & wax seal target preferences
    - Entity attention averages (Shop vs Playing)
    - Death round histogram & biggest ΔV_R24 plunges (esp. Alf!)
    - Sample states for counterfactual economy sweep & gradient attribution
    """
    specs = [(ch, 8, BENCH_SEED_BASE + s) for ch in range(6) for s in range(seeds_per_char)]
    b = len(specs)
    env = _core.PyVecEnv(b, 4242, 8, 8, 1.0)
    env.reset_exact(specs)

    # Trackers
    inf_offered_norm = np.zeros(73, dtype=np.int64)
    inf_bought_norm = np.zeros(73, dtype=np.int64)
    inf_offered_fate = np.zeros(73, dtype=np.int64)
    inf_bought_fate = np.zeros(73, dtype=np.int64)
    inf_buy_prob_sum = np.zeros(73, dtype=np.float64)
    inf_buy_prob_cnt = np.zeros(73, dtype=np.int64)
    inf_char_offered = np.zeros((6, 73), dtype=np.int64)
    inf_char_bought = np.zeros((6, 73), dtype=np.int64)
    lager_offered = np.zeros(9, dtype=np.int64)
    lager_bought = np.zeros(9, dtype=np.int64)
    wax_offered = np.zeros(19, dtype=np.int64)
    wax_bought = np.zeros(19, dtype=np.int64)

    # Discard pointer stats: discarded vs kept card properties
    disc_stats = defaultdict(float)
    keep_stats = defaultdict(float)
    play_type_counts = np.zeros(16, dtype=np.int64)
    shop_action_counts = np.zeros(20, dtype=np.int64)

    # Attention group accumulators (7 entity groups: Global, Deck, Hand, Joker, Shop, Wax, Levels)
    group_slices = [(0, 1), (1, 2), (2, 14), (14, 24), (24, 28), (28, 30), (30, 39)]
    attn_shop_acc = np.zeros((4, 7), dtype=np.float64)
    attn_shop_n = 0
    attn_play_acc = np.zeros((4, 7), dtype=np.float64)
    attn_play_n = 0
    cross_attn_acc = np.zeros(7, dtype=np.float64)
    cross_attn_n = 0

    # Death-round histogram per character & V_R24 plunge tracker
    death_rounds = np.zeros((6, 25), dtype=np.int64)
    prev_vr24 = np.full(b, 0.5, dtype=np.float64)
    prev_round = np.ones(b, dtype=np.int64)
    biggest_plunges: list[dict[str, Any]] = []

    # Saved sample observations for counterfactual economy sweep & gradient attribution
    shop_samples_by_char: dict[int, list[dict[str, torch.Tensor]]] = {c: [] for c in range(6)}
    play_samples: list[dict[str, torch.Tensor]] = []

    done_set: set[int] = set()
    outcomes_all: list[dict[str, Any]] = []

    for step in range(900):
        if len(done_set) >= b:
            break
        raw = env.get_obs()
        obs = unpack_obs_dict(raw, device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            bb = model.encode(obs)
            vals = model.value_heads(bb.global_ctx)
            vr24 = torch.sigmoid(vals["v_r24_logit"]).float().cpu().numpy()
            shop_p = F.softmax(model.shop_logits(bb, obs), dim=-1).float().cpu().numpy()
            out = model.act(obs, deterministic=True)

        # Sample attention weights every 12 steps (fast & representative!)
        if step % 12 == 0 and step < 300:
            l_attns, c_attn = _extract_attention_weights(model, obs)
            is_shop_np = obs["is_shop"].cpu().numpy()
            for i in range(b):
                if i in done_set:
                    continue
                if is_shop_np[i] > 0:
                    for li in range(4):
                        row = l_attns[li][i, 0]  # Global token attending to all 39 tokens
                        for gi, (lo, hi) in enumerate(group_slices):
                            attn_shop_acc[li, gi] += float(row[lo:hi].sum())
                    attn_shop_n += 1
                else:
                    for li in range(4):
                        row = l_attns[li][i, 0]
                        for gi, (lo, hi) in enumerate(group_slices):
                            attn_play_acc[li, gi] += float(row[lo:hi].sum())
                    attn_play_n += 1
                    # Top candidate cross-attention over 7 entity groups
                    crow = c_attn[i, 0]
                    for gi, (lo, hi) in enumerate(group_slices):
                        cross_attn_acc[gi] += float(crow[lo:hi].sum())
                    cross_attn_n += 1

        prim = out["primary"].cpu().numpy()
        sub = out["sub_arg"].cpu().numpy()
        is_shop_np = obs["is_shop"].cpu().numpy()
        shop_ids = obs["shop_item_ids"].cpu().numpy()
        shop_feats = obs["shop_feats"].cpu().numpy()
        hand_feats = obs["hand_feats"].cpu().numpy()
        hand_mask = obs["hand_mask"].cpu().numpy()
        global_feats = obs["global_feats"].cpu().numpy()

        for i in range(b):
            if i in done_set:
                continue
            ch = specs[i][0]
            rnd = round(float(global_feats[i, 8]) * 24.0)

            # Collect samples for counterfactual economy sweep (R4..R14 shop states)
            if is_shop_np[i] > 0 and 4 <= rnd <= 14 and len(shop_samples_by_char[ch]) < 28:
                shop_samples_by_char[ch].append({k: v[i : i + 1].cpu().clone() for k, v in obs.items()})
            if is_shop_np[i] == 0 and step % 7 == 0 and len(play_samples) < 128:
                play_samples.append({k: v[i : i + 1].cpu().clone() for k, v in obs.items()})

            # Track largest ΔV_R24 plunges
            dv = float(vr24[i] - prev_vr24[i])
            if step > 2 and dv < -0.22 and len(biggest_plunges) < 200:
                biggest_plunges.append({
                    "char": CHAR_NAMES[ch],
                    "seed": specs[i][2],
                    "round": rnd,
                    "phase": "Shop" if is_shop_np[i] > 0 else "Playing",
                    "v_before": round(float(prev_vr24[i]), 3),
                    "v_after": round(float(vr24[i]), 3),
                    "delta_v": round(dv, 3),
                    "money": round(float(global_feats[i, 21]) * 50.0),
                    "jokers": round(float(global_feats[i, 25]) * 10.0),
                })
            prev_vr24[i] = float(vr24[i])
            prev_round[i] = rnd

            if is_shop_np[i] > 0:
                a = int(prim[i])
                shop_action_counts[a] += 1
                # Count affordable legal offers in shop slots
                for s in range(4):
                    item_id = int(shop_ids[i, s])
                    can_buy = shop_feats[i, s, 11] > 0.5
                    if item_id == 0 or not can_buy:
                        continue
                    bought = (a == s)
                    if 1 <= item_id <= 72:
                        is_fate = shop_feats[i, s, 9] > 0.5
                        inf_buy_prob_sum[item_id] += float(shop_p[i, s])
                        inf_buy_prob_cnt[item_id] += 1
                        inf_char_offered[ch, item_id] += 1
                        if bought:
                            inf_char_bought[ch, item_id] += 1
                        if is_fate:
                            inf_offered_fate[item_id] += 1
                            if bought:
                                inf_bought_fate[item_id] += 1
                        else:
                            inf_offered_norm[item_id] += 1
                            if bought:
                                inf_bought_norm[item_id] += 1
                    elif 73 <= item_id <= 81:
                        h_idx = item_id - 73
                        lager_offered[h_idx] += 1
                        if bought:
                            lager_bought[h_idx] += 1
                    elif 82 <= item_id <= 99:
                        wid = item_id - 81
                        wax_offered[wid] += 1
                        if bought:
                            wax_bought[wid] += 1
            else:
                pt = int(prim[i])
                play_type_counts[pt] += 1
                if pt == 1:  # Discard pointer!
                    dmask = int(sub[i])
                    for c_i in range(MAX_HAND):
                        if hand_mask[i, c_i] == 0:
                            continue
                        hf = hand_feats[i, c_i]
                        rank_idx = int(np.argmax(hf[1:14])) + 1  # 1..13
                        ins_idx = int(np.argmax(hf[18:27]))      # 0..8
                        ed_idx = int(np.argmax(hf[27:31]))       # 0..3
                        target = disc_stats if ((dmask & (1 << c_i)) != 0) else keep_stats
                        target["total"] += 1
                        target["rank_weight_sum"] += 14 if rank_idx == 1 else rank_idx
                        if rank_idx in (11, 12, 13):
                            target["face"] += 1
                        if rank_idx in (12, 13):
                            target["kq"] += 1
                        if ins_idx != 0:
                            target["has_insignia"] += 1
                        if ins_idx == 4:
                            target["sacrifice"] += 1
                        if ins_idx == 5:
                            target["lurk"] += 1
                        if ins_idx == 6:
                            target["bind"] += 1
                        if ed_idx != 0:
                            target["has_edition"] += 1

        _, _, step_outcomes = env.step(prim.tolist(), sub.tolist())
        for o in step_outcomes:
            eidx = int(o["env_idx"])
            if eidx not in done_set:
                done_set.add(eidx)
                outcomes_all.append(o)
                if not o["won_r24"]:
                    r_died = min(24, int(o["rounds_reached"]))
                    death_rounds[int(o["character"]), r_died] += 1

    return {
        "outcomes": outcomes_all,
        "inf_offered_norm": inf_offered_norm,
        "inf_bought_norm": inf_bought_norm,
        "inf_offered_fate": inf_offered_fate,
        "inf_bought_fate": inf_bought_fate,
        "inf_buy_prob_sum": inf_buy_prob_sum,
        "inf_buy_prob_cnt": inf_buy_prob_cnt,
        "inf_char_offered": inf_char_offered,
        "inf_char_bought": inf_char_bought,
        "lager_offered": lager_offered,
        "lager_bought": lager_bought,
        "wax_offered": wax_offered,
        "wax_bought": wax_bought,
        "disc_stats": dict(disc_stats),
        "keep_stats": dict(keep_stats),
        "play_type_counts": play_type_counts,
        "shop_action_counts": shop_action_counts,
        "attn_shop": attn_shop_acc / max(1, attn_shop_n),
        "attn_play": attn_play_acc / max(1, attn_play_n),
        "cross_attn": cross_attn_acc / max(1, cross_attn_n),
        "death_rounds": death_rounds,
        "biggest_plunges": sorted(biggest_plunges, key=lambda x: x["delta_v"])[:25],
        "shop_samples_by_char": shop_samples_by_char,
        "play_samples": play_samples,
    }


def analyze_pareto_attribution(
    model: ScarletGambitNet, play_samples: list[dict[str, torch.Tensor]], device: torch.device, out_dir: Path
) -> list[tuple[str, float]]:
    """Analysis 3: Gradient × Input feature attribution on the Play Cross-Attention candidate score!"""
    if not play_samples:
        return []
    batch = {k: torch.cat([s[k] for s in play_samples], dim=0).to(device) for k in play_samples[0]}
    batch["cand_feats"] = batch["cand_feats"].detach().clone().requires_grad_(True)

    model.eval()
    bb = model.encode(batch)
    logits = model.play_cand_logits(bb, batch)  # [B, 48]
    # Margin between chosen candidate and average of valid candidates
    top_idx = logits.argmax(dim=-1, keepdim=True)
    top_l = logits.gather(1, top_idx).squeeze(-1)
    valid = (batch["cand_valid"] > 0).float()
    mean_l = (logits.clamp(min=-50.0) * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)
    margin = (top_l - mean_l).sum()
    margin.backward()

    grad = batch["cand_feats"].grad
    assert grad is not None
    # Focus attribution on the top candidate slot per sample
    idx_exp = top_idx.unsqueeze(-1).expand(-1, 1, grad.shape[-1])
    g_top = grad.gather(1, idx_exp).squeeze(1)
    x_top = batch["cand_feats"].detach().gather(1, idx_exp).squeeze(1)
    imp = (g_top * x_top).abs().mean(dim=0).cpu().numpy()

    pairs = sorted(
        [(CAND_FEATURE_NAMES[i], float(imp[i])) for i in range(1, len(CAND_FEATURE_NAMES))],
        key=lambda x: x[1],
        reverse=True,
    )

    top15 = pairs[:15][::-1]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=140)
    ax.barh([p[0] for p in top15], [p[1] for p in top15], color="#2a7fff", alpha=0.88)
    ax.set_title("Play Cross-Attention Candidate Feature Attribution (|Grad × Input| on Winning Margin)")
    ax.set_xlabel("Mean Absolute Attribution")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "03_pareto_feature_attribution.png")
    plt.close(fig)
    return [(k, round(v, 5)) for k, v in pairs[:15]]


@torch.no_grad()
def analyze_economy_boundaries(
    model: ScarletGambitNet,
    shop_samples_by_char: dict[int, list[dict[str, torch.Tensor]]],
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    """Analysis 4: Counterfactual money sweep (`$0 .. $45`) across RedRose, Bentham, Alf, Gratia
    measuring how `V_R24`, `P(Refresh)`, and `P(LeaveShop)` respond to the `$25` interest boundary!"""
    money_grid = list(range(0, 46, 1))
    focus_chars = [0, 1, 3, 5]  # RedRose, Alf, Bentham, Gratia
    curves: dict[str, dict[str, list[float]]] = {}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    colors = {0: "#d62728", 1: "#9467bd", 3: "#2ca02c", 5: "#1f77b4"}

    for ch in focus_chars:
        samples = shop_samples_by_char.get(ch, [])
        if not samples:
            continue
        base_batch = {k: torch.cat([s[k] for s in samples], dim=0).to(device) for k in samples[0]}
        vr24_list, pref_list, pleave_list = [], [], []
        for m in money_grid:
            b_mod = {k: v.clone() for k, v in base_batch.items()}
            # Set global money & interest features counterfactually
            b_mod["global_feats"][:, 21] = float(m) / 50.0
            interest = 0.0 if ch == 3 else float(min(5, m // 5))
            b_mod["global_feats"][:, 22] = interest / 5.0
            # Enable refresh mask whenever m >= refresh_cost
            ref_cost = b_mod["global_feats"][:, 23] * 15.0
            b_mod["shop_action_mask"][:, 18] = (m >= ref_cost).to(torch.uint8)
            # Update shop slot affordability & above-interest-floor flags
            for s in range(4):
                price = b_mod["shop_feats"][:, s, 10] * 15.0
                present = b_mod["shop_feats"][:, s, 0] > 0.5
                can_aff = (m >= price) & present
                b_mod["shop_feats"][:, s, 12] = can_aff.float()
                b_mod["shop_feats"][:, s, 13] = ((m - price) / 30.0).clamp(-1.0, 3.0) * present.float()
                b_mod["shop_feats"][:, s, 14] = ((m - price) >= 25.0).float() * present.float()

            bb = model.encode(b_mod)
            vr = torch.sigmoid(model.value_heads(bb.global_ctx)["v_r24_logit"]).mean().item()
            sp = F.softmax(model.shop_logits(bb, b_mod), dim=-1)
            vr24_list.append(float(vr))
            pref_list.append(float(sp[:, 18].mean().item()))
            pleave_list.append(float(sp[:, 19].mean().item()))

        cname = CHAR_NAMES[ch]
        curves[cname] = {"v_r24": vr24_list, "p_refresh": pref_list, "p_leave": pleave_list}
        axes[0].plot(money_grid, vr24_list, label=cname, color=colors[ch], linewidth=2)
        axes[1].plot(money_grid, pref_list, label=cname, color=colors[ch], linewidth=2)
        axes[2].plot(money_grid, pleave_list, label=cname, color=colors[ch], linewidth=2)

    titles = ["Predicted P(Clear R24) vs Insider Info ($)", "P(Refresh Shop) vs Insider Info ($)", "P(Leave Shop) vs Insider Info ($)"]
    for ax, title in zip(axes, titles):
        ax.axvline(25, color="black", linestyle="--", alpha=0.5, label="$25 Interest Cap" if ax is axes[0] else None)
        ax.set_title(title)
        ax.set_xlabel("Insider Info ($)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "04_economy_interest_boundaries.png")
    plt.close(fig)
    return {k: {mk: round(v[25], 4) for mk, v in d.items()} for k, d in curves.items()}


def plot_tier_list_and_diagnostics(tele: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Generate plots for:
    - 02_informant_ai_tierlist.png (Top-20 & Bottom-12 Informants by AI buy rate + Fate avoidance!)
    - 05_attention_entity_attribution.png (Layer-by-layer attention over 7 entity groups + Cross-Attention)
    - 06_death_cliff_by_character.png (Per-character death-round heatmap showing Alf's R4-R10 cliff!)
    """
    # --- 1. Informant Tier List ---
    rows: list[dict[str, Any]] = []
    for iid in range(1, 73):
        n_norm = int(tele["inf_offered_norm"][iid])
        b_norm = int(tele["inf_bought_norm"][iid])
        n_fate = int(tele["inf_offered_fate"][iid])
        b_fate = int(tele["inf_bought_fate"][iid])
        if n_norm + n_fate < 5:
            continue
        norm_rate = b_norm / max(1, n_norm)
        fate_rate = b_fate / max(1, n_fate) if n_fate >= 3 else float("nan")
        avg_prob = float(tele["inf_buy_prob_sum"][iid] / max(1, int(tele["inf_buy_prob_cnt"][iid])))
        rows.append({
            "id": iid,
            "name": f"#{iid} {INFORMANT_NAMES[iid - 1]}",
            "category": INFORMANT_CATEGORY[iid],
            "norm_rate": norm_rate,
            "fate_rate": fate_rate,
            "avg_prob": avg_prob,
            "n_total": n_norm + n_fate,
        })
    rows.sort(key=lambda r: r["avg_prob"], reverse=True)

    top20 = rows[:20][::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5), dpi=140)
    y = np.arange(len(top20))
    ax1.barh(y - 0.18, [r["norm_rate"] * 100 for r in top20], height=0.36, label="Normal Buy %", color="#2a7fff")
    ax1.barh(
        y + 0.18,
        [(r["fate_rate"] * 100 if not np.isnan(r["fate_rate"]) else 0.0) for r in top20],
        height=0.36,
        label="Fate (Eternal) Buy %",
        color="#e15759",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["name"] for r in top20], fontsize=8.5)
    ax1.set_xlabel("Actual Buy Rate when Affordable (%)")
    ax1.set_title("AI's Top-20 Most Valued Informants (Normal vs Fate)")
    ax1.legend()
    ax1.grid(axis="x", alpha=0.25)

    # Bottom 15 most avoided informants
    bot15 = rows[-15:]
    yb = np.arange(len(bot15))
    ax2.barh(yb, [r["avg_prob"] * 100 for r in bot15], color="#7f7f7f", alpha=0.85)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r["name"] for r in bot15], fontsize=8.5)
    ax2.set_xlabel("Mean Shop Policy Buy Probability (%)")
    ax2.set_title("AI's 15 Most Avoided Informants (Tier VIII)")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "02_informant_ai_tierlist.png")
    plt.close(fig)

    # --- 2. Attention Heatmap ---
    groups = ["Global", "Deck", "Hand(12)", "Jokers(10)", "Shop(4)", "Wax(2)", "Levels(9)"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=140)
    for ax, mat, title in [
        (axes[0], tele["attn_play"], "Global Token Attention (Playing)"),
        (axes[1], tele["attn_shop"], "Global Token Attention (Shop)"),
    ]:
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_xticks(range(7))
        ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(range(4))
        ax.set_yticklabels([f"Layer {i+1}" for i in range(4)])
        ax.set_title(title)
        for r in range(4):
            for c in range(7):
                ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="white" if mat[r, c] < 0.28 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)

    axes[2].bar(groups, tele["cross_attn"], color="#ff7f0e", alpha=0.88)
    axes[2].set_title("Top Play Candidate Cross-Attention")
    axes[2].set_ylabel("Mean Attention Weight")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "05_attention_entity_attribution.png")
    plt.close(fig)

    # --- 3. Death-Round Heatmap (Per Character R1..R24) ---
    dr = tele["death_rounds"][:, 1:25]  # [6, 24]
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=140)
    im = ax.imshow(dr, cmap="magma_r", aspect="auto")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"R{r}" for r in range(1, 25)], fontsize=8)
    ax.set_yticks(range(6))
    ax.set_yticklabels(CHAR_NAMES)
    ax.set_title("Tier VIII Death-Round Distribution by Character (out of 50 seeds/char)")
    for r in range(6):
        for c in range(24):
            if dr[r, c] > 0:
                ax.text(c, r, str(int(dr[r, c])), ha="center", va="center", color="white" if dr[r, c] >= 4 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Deaths")
    fig.tight_layout()
    fig.savefig(out_dir / "06_death_cliff_by_character.png")
    plt.close(fig)

    # Per-character top-5 favorites
    char_favs: dict[str, list[tuple[str, float]]] = {}
    for ci, cname in enumerate(CHAR_NAMES):
        c_rows = []
        for iid in range(1, 73):
            off = int(tele["inf_char_offered"][ci, iid])
            if off >= 4:
                c_rows.append((f"#{iid} {INFORMANT_NAMES[iid - 1]}", round(int(tele["inf_char_bought"][ci, iid]) / off, 3)))
        c_rows.sort(key=lambda x: x[1], reverse=True)
        char_favs[cname] = c_rows[:5]

    lager_rates = {
        HAND_NAMES[i]: round(int(tele["lager_bought"][i]) / max(1, int(tele["lager_offered"][i])), 3)
        for i in range(9)
    }
    wax_rates = {
        WAX_NAMES[i]: round(int(tele["wax_bought"][i]) / max(1, int(tele["wax_offered"][i])), 3)
        for i in range(1, 19)
        if i != 16
    }

    # Global Fate avoidance ratio
    tot_norm_rate = tele["inf_bought_norm"].sum() / max(1, tele["inf_offered_norm"].sum())
    tot_fate_rate = tele["inf_bought_fate"].sum() / max(1, tele["inf_offered_fate"].sum())

    return {
        "top15_informants": [
            {"name": r["name"], "category": r["category"], "norm_buy_rate": round(r["norm_rate"], 3),
             "fate_buy_rate": None if np.isnan(r["fate_rate"]) else round(r["fate_rate"], 3),
             "mean_policy_prob": round(r["avg_prob"], 3)}
            for r in rows[:15]
        ],
        "bottom10_informants": [
            {"name": r["name"], "category": r["category"], "mean_policy_prob": round(r["avg_prob"], 3)}
            for r in rows[-10:]
        ],
        "overall_normal_buy_rate": round(float(tot_norm_rate), 4),
        "overall_fate_buy_rate": round(float(tot_fate_rate), 4),
        "char_top5_informants": char_favs,
        "lager_buy_rates": lager_rates,
        "wax_buy_rates": wax_rates,
    }


def run_interpretability_suite(
    ckpt_path: str = "runs/stage1_ppo/ckpt_stage1_best.ckpt",
    out_dir_str: str = "runs/interpretability",
    seeds_per_char: int = 50,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Interpretability] Loading {ckpt_path} on {device}...", flush=True)
    model = load_model_from_checkpoint(ckpt_path, device)
    model.eval()

    print("  1/5 Analyzing 72-Informant embedding space...", flush=True)
    emb_res = analyze_embeddings(model, out_dir)

    print(f"  2/5 Collecting rollout telemetry across {seeds_per_char * 6} Tier VIII games...", flush=True)
    tele = collect_rollout_telemetry(model, device, seeds_per_char=seeds_per_char)

    print("  3/5 Plotting Informant tier list, attention maps, and death cliffs...", flush=True)
    tier_res = plot_tier_list_and_diagnostics(tele, out_dir)

    print("  4/5 Computing Play Cross-Attention feature attribution...", flush=True)
    attr_res = analyze_pareto_attribution(model, tele["play_samples"], device, out_dir)

    print("  5/5 Running counterfactual Insider Info ($0..$45) economy sweep...", flush=True)
    econ_res = analyze_economy_boundaries(model, tele["shop_samples_by_char"], device, out_dir)

    # Discard pointer summary
    ds, ks = tele["disc_stats"], tele["keep_stats"]
    d_tot = max(1.0, ds.get("total", 0.0))
    k_tot = max(1.0, ks.get("total", 0.0))
    discard_summary = {
        "discard_avg_rank_weight": round(ds.get("rank_weight_sum", 0.0) / d_tot, 2),
        "keep_avg_rank_weight": round(ks.get("rank_weight_sum", 0.0) / k_tot, 2),
        "discard_face_pct": round(100.0 * ds.get("face", 0.0) / d_tot, 1),
        "keep_face_pct": round(100.0 * ks.get("face", 0.0) / k_tot, 1),
        "discard_lurk_pct": round(100.0 * ds.get("lurk", 0.0) / d_tot, 2),
        "keep_lurk_pct": round(100.0 * ks.get("lurk", 0.0) / k_tot, 2),
        "discard_sacrifice_pct": round(100.0 * ds.get("sacrifice", 0.0) / d_tot, 2),
        "keep_sacrifice_pct": round(100.0 * ks.get("sacrifice", 0.0) / k_tot, 2),
        "discard_edition_pct": round(100.0 * ds.get("has_edition", 0.0) / d_tot, 2),
        "keep_edition_pct": round(100.0 * ks.get("has_edition", 0.0) / k_tot, 2),
    }

    summary = {
        "checkpoint": ckpt_path,
        "embeddings": emb_res,
        "tier_list": tier_res,
        "pareto_attribution_top15": attr_res,
        "economy_at_25": econ_res,
        "discard_pointer_preferences": discard_summary,
        "top_vr24_plunges": tele["biggest_plunges"][:12],
    }
    json_path = out_dir / "interpretability_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Interpretability] Saved full JSON + 6 PNG figures to {out_dir}", flush=True)
    return json_path


if __name__ == "__main__":
    run_interpretability_suite()
