"""Unified Entity Transformer (~2.9M params) for Scarlet Gambit AI.

Architecture (strictly aligned with design consensus):
- Entity tokenization:
  - Global context token (1)
  - Unordered deck distribution token (1)
  - Hand card tokens (up to 12)
  - Owned Informant tokens (up to 10, learned ID embedding + live scaling features)
  - Shop slot tokens (4, learned item ID embedding + shop features)
  - Held Wax Seal tokens (2, learned wax ID embedding + features)
  - Poker hand level tokens (9)
  Total sequence length = 39 tokens!
- Pre-LN Transformer Encoder (4 layers, d_model=224, n_heads=8, d_ff=896) -> ~2.9M params.
- Decoupled Dual Policy Heads:
  1. In-round Tactical Head:
     - Action-type head (16 masked discrete types: Play / Discard / Wax0 / Wax1 / SellJoker0..9 / SellWax0..1)
     - Cross-Attention Play Head scoring up to 48 Rust Pareto Play Candidates (fusing candidate features +
       pooled contextual hand card tokens + global/joker attention!)
     - Autoregressive Pointer Network for Discard (1-5 cards) & card-targeting Wax Seals (min..max cards)
       with strict per-step masking and STOP token, supporting both exact log_prob/entropy AND Top-K beam sampling!
  2. Shop Strategic Head:
     - Masked discrete head over 20 shop actions (Buy 0..3, SellJoker 0..9, SellWax 0..1, DataLeak 0..1, Refresh, Leave)
       combining global context with contextualized Shop/Joker/Wax entity tokens!
- Multi-Head Lexicographic Value Critic:
  - `v_r14`: P(clear R14) logit
  - `v_r24`: P(clear R24) logit
  - `v_rounds`: E[final_round / 24]
  - `v_log_max_score`: E[log(1 + MaxHandScore) | clear]
  - `v_return`: scalar PPO shaped return critic
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MAX_HAND = 12
MAX_JOKERS = 10
NUM_SHOP_SLOTS = 4
NUM_WAX_SLOTS = 2
NUM_HAND_TYPES = 9
MAX_CANDS = 48

F_HAND = 32
F_JOKER = 16
F_SHOP = 20
F_WAX = 8
F_LEVEL = 8
F_DECK = 36
F_GLOBAL = 40
F_CAND = 28

NUM_PLAY_TYPES = 16
NUM_SHOP_ACTIONS = 20
MAX_PTR_STEPS = 5  # up to 5 cards selected sequentially (Discard 1..5, Wax 1..3)
PTR_STOP_IDX = MAX_HAND  # index 12 = STOP token


def unpack_obs_dict(raw: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Convert raw PyBytes dict returned by Rust `PyVecEnv.get_obs()` into contiguous GPU tensors."""
    b = int(raw["num_envs"])

    def u8(key: str, *shape: int) -> torch.Tensor:
        arr = np.frombuffer(raw[key], dtype=np.uint8).copy()
        return torch.from_numpy(arr).view(b, *shape).to(device=device, non_blocking=True)

    def f32(key: str, *shape: int) -> torch.Tensor:
        arr = np.frombuffer(raw[key], dtype=np.float32).copy()
        return torch.from_numpy(arr).view(b, *shape).to(device=device, non_blocking=True)

    return {
        "is_shop": u8("is_shop"),  # [B]
        "hand_feats": f32("hand_feats", MAX_HAND, F_HAND),
        "hand_mask": u8("hand_mask", MAX_HAND),  # [B, 12]
        "joker_ids": u8("joker_ids", MAX_JOKERS).long(),  # [B, 10]
        "joker_feats": f32("joker_feats", MAX_JOKERS, F_JOKER),
        "shop_item_ids": u8("shop_item_ids", NUM_SHOP_SLOTS).long(),  # [B, 4]
        "shop_feats": f32("shop_feats", NUM_SHOP_SLOTS, F_SHOP),
        "wax_ids": u8("wax_ids", NUM_WAX_SLOTS).long(),  # [B, 2]
        "wax_feats": f32("wax_feats", NUM_WAX_SLOTS, F_WAX),
        "level_feats": f32("level_feats", NUM_HAND_TYPES, F_LEVEL),
        "deck_feats": f32("deck_feats", F_DECK),
        "global_feats": f32("global_feats", F_GLOBAL),
        "cand_feats": f32("cand_feats", MAX_CANDS, F_CAND),
        "cand_card_bits": f32("cand_card_bits", MAX_CANDS, MAX_HAND),
        "cand_valid": u8("cand_valid", MAX_CANDS),
        "play_type_mask": u8("play_type_mask", NUM_PLAY_TYPES),
        "shop_action_mask": u8("shop_action_mask", NUM_SHOP_ACTIONS),
        "wax_target_bounds": u8("wax_target_bounds", 4),  # [min0, max0, min1, max1]
    }


def mask_to_ptr_seq(mask_u16: int, max_steps: int) -> list[int]:
    """Canonical ascending card-index sequence + STOP token (if len < max_steps) for a bitmask."""
    seq: list[int] = []
    for i in range(MAX_HAND):
        if (mask_u16 & (1 << i)) != 0:
            seq.append(i)
            if len(seq) == max_steps:
                break
    if len(seq) < max_steps:
        seq.append(PTR_STOP_IDX)
    return seq


def ptr_seq_to_mask(seq: list[int]) -> int:
    m = 0
    for idx in seq:
        if 0 <= idx < MAX_HAND:
            m |= 1 << idx
    return m


class PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class AutoregressivePointerHead(nn.Module):
    """Autoregressive pointer network selecting 1..5 cards (Discard) or min..max cards (Wax Seal).

    Mode IDs: 0 = Discard, 1..18 = Wax Seal ID.
    At each step t, GRUCell updates query state from previous chosen card embedding, then scores
    all 12 hand cards + STOP token (index 12) via scaled dot-product attention with strict masking!
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mode_emb = nn.Embedding(20, d_model)
        self.init_proj = nn.Linear(d_model * 2, d_model)
        self.gru = nn.GRUCell(d_model, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.stop_key = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.scale = d_model ** -0.5

    def _step_logits(
        self,
        h: torch.Tensor,  # [N, D]
        card_keys: torch.Tensor,  # [N, 13, D]
        valid_mask: torch.Tensor,  # [N, 13] bool
    ) -> torch.Tensor:
        q = self.q_proj(h).unsqueeze(1)  # [N, 1, D]
        logits = torch.bmm(q, card_keys.transpose(1, 2)).squeeze(1) * self.scale  # [N, 13]
        logits = logits.masked_fill(~valid_mask, -1e9)
        return logits

    def sample_or_eval(
        self,
        ctx: torch.Tensor,  # [N, D]
        hand_tokens: torch.Tensor,  # [N, 12, D]
        hand_mask: torch.Tensor,  # [N, 12] bool
        mode_ids: torch.Tensor,  # [N] long (0=Discard, 1..18=WaxSeal)
        min_targets: torch.Tensor,  # [N] long
        max_targets: torch.Tensor,  # [N] long
        target_masks: torch.Tensor | None = None,  # [N] long bitmask (for evaluating log_prob!)
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(chosen_bitmask [N] long, total_log_prob [N], total_entropy [N])`."""
        n = ctx.shape[0]
        device = ctx.device
        if n == 0:
            empty_l = torch.zeros(0, dtype=torch.long, device=device)
            empty_f = torch.zeros(0, dtype=torch.float32, device=device)
            return empty_l, empty_f, empty_f

        h = torch.tanh(self.init_proj(torch.cat([ctx, self.mode_emb(mode_ids)], dim=-1)))
        stop_k = self.stop_key.expand(n, 1, self.d_model)
        card_keys = torch.cat([self.k_proj(hand_tokens), stop_k], dim=1)  # [N, 13, D]

        # Track state per item
        selected = torch.zeros((n, MAX_HAND), dtype=torch.bool, device=device)
        finished = (max_targets <= 0)
        chosen_bitmask = torch.zeros(n, dtype=torch.long, device=device)
        total_lp = torch.zeros(n, dtype=torch.float32, device=device)
        total_ent = torch.zeros(n, dtype=torch.float32, device=device)

        # If evaluating given target_masks, convert to canonical ascending step indices [N, 5]
        target_seqs: torch.Tensor | None = None
        if target_masks is not None:
            tm_cpu = target_masks.detach().cpu().tolist()
            mt_cpu = max_targets.detach().cpu().tolist()
            rows = []
            for m_val, mt in zip(tm_cpu, mt_cpu):
                seq = mask_to_ptr_seq(int(m_val), max(1, min(MAX_PTR_STEPS, int(mt))))
                while len(seq) < MAX_PTR_STEPS:
                    seq.append(PTR_STOP_IDX)
                rows.append(seq)
            target_seqs = torch.tensor(rows, dtype=torch.long, device=device)

        # Enforce canonical ascending order when sampling? No: unordered set sampling without replacement
        # is simpler, OR enforce canonical ascending order only during eval?
        # IMPORTANT: In PPO, the sampling distribution MUST match the evaluation distribution!
        # Let's enforce strictly increasing card indices (or unrestricted without replacement with exact sequence stored)!
        # Wait: storing the exact 5-step sequence [N, 5] in PPO buffer is trivial AND avoids ordering bias!
        # Even better: during `sample_or_eval`, if `target_masks` is passed (e.g. from BC/distillation),
        # canonical ascending order is valid because any card in the remaining subset can be picked;
        # for PPO exact match, we provide `eval_seq` separately OR enforce canonical ascending card order?
        # Wait: if you enforce canonical order when selecting cards, you can't skip card 0 and pick card 1 unless
        # you allow skipping -> standard autoregressive pointer without replacement + storing `ptr_seq` in PPO
        # is 100% exact AND lets the network pick the MOST OBVIOUS junk card first!
        for step in range(MAX_PTR_STEPS):
            active = ~finished
            if not active.any():
                break

            avail_cards = hand_mask & (~selected)  # [N, 12]
            can_stop = (step >= min_targets) | (~avail_cards.any(dim=-1))
            # Force stop if reached max_targets
            must_stop = (step >= max_targets) | (~avail_cards.any(dim=-1))
            valid = torch.zeros((n, MAX_HAND + 1), dtype=torch.bool, device=device)
            valid[:, :MAX_HAND] = avail_cards & (~must_stop.unsqueeze(-1))
            valid[:, PTR_STOP_IDX] = can_stop

            # Safety fallback so logits never all -inf for finished items
            valid[~active, PTR_STOP_IDX] = True

            logits = self._step_logits(h, card_keys, valid)
            dist = torch.distributions.Categorical(logits=logits)

            if target_seqs is not None:
                action = target_seqs[:, step]
                # Ensure target action is legal for active rows
                action = torch.where(active, action, torch.full_like(action, PTR_STOP_IDX))
            elif deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()

            lp = dist.log_prob(action)
            ent = dist.entropy()
            total_lp = total_lp + torch.where(active, lp, torch.zeros_like(lp))
            total_ent = total_ent + torch.where(active, ent, torch.zeros_like(ent))

            is_stop = (action == PTR_STOP_IDX)
            picked_card = active & (~is_stop)

            if picked_card.any():
                safe_idx = action.clamp(0, MAX_HAND - 1)
                selected.scatter_(1, safe_idx.unsqueeze(1), picked_card.unsqueeze(1) | selected.gather(1, safe_idx.unsqueeze(1)))
                chosen_bitmask = chosen_bitmask | (picked_card.long() << safe_idx)

                # Gather chosen card token embedding to feed GRU
                gather_idx = safe_idx.view(n, 1, 1).expand(n, 1, self.d_model)
                card_emb = hand_tokens.gather(1, gather_idx).squeeze(1)
                new_h = self.gru(card_emb, h)
                h = torch.where(picked_card.unsqueeze(-1), new_h, h)

            finished = finished | is_stop | ((step + 1) >= max_targets)

        return chosen_bitmask, total_lp, total_ent

    def sample_with_seq(
        self,
        ctx: torch.Tensor,
        hand_tokens: torch.Tensor,
        hand_mask: torch.Tensor,
        mode_ids: torch.Tensor,
        min_targets: torch.Tensor,
        max_targets: torch.Tensor,
        forced_seq: torch.Tensor | None = None,  # [N, 5] exact step sequence
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact PPO-consistent pointer sampling/evaluation using stored 5-step sequences `[N, 5]`.
        Returns `(bitmask [N], seq [N, 5], log_prob [N], entropy [N])`."""
        n = ctx.shape[0]
        device = ctx.device
        if n == 0:
            return (
                torch.zeros(0, dtype=torch.long, device=device),
                torch.full((0, MAX_PTR_STEPS), PTR_STOP_IDX, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.float32, device=device),
                torch.zeros(0, dtype=torch.float32, device=device),
            )

        h = torch.tanh(self.init_proj(torch.cat([ctx, self.mode_emb(mode_ids)], dim=-1)))
        stop_k = self.stop_key.expand(n, 1, self.d_model)
        card_keys = torch.cat([self.k_proj(hand_tokens), stop_k], dim=1)

        selected = torch.zeros((n, MAX_HAND), dtype=torch.bool, device=device)
        finished = (max_targets <= 0)
        chosen_bitmask = torch.zeros(n, dtype=torch.long, device=device)
        out_seq = torch.full((n, MAX_PTR_STEPS), PTR_STOP_IDX, dtype=torch.long, device=device)
        total_lp = torch.zeros(n, dtype=torch.float32, device=device)
        total_ent = torch.zeros(n, dtype=torch.float32, device=device)

        for step in range(MAX_PTR_STEPS):
            active = ~finished
            if not active.any():
                break

            avail_cards = hand_mask & (~selected)
            can_stop = (step >= min_targets) | (~avail_cards.any(dim=-1))
            must_stop = (step >= max_targets) | (~avail_cards.any(dim=-1))
            valid = torch.zeros((n, MAX_HAND + 1), dtype=torch.bool, device=device)
            valid[:, :MAX_HAND] = avail_cards & (~must_stop.unsqueeze(-1))
            valid[:, PTR_STOP_IDX] = can_stop
            valid[~active, PTR_STOP_IDX] = True

            logits = self._step_logits(h, card_keys, valid)
            dist = torch.distributions.Categorical(logits=logits)

            if forced_seq is not None:
                action = torch.where(active, forced_seq[:, step], torch.full((n,), PTR_STOP_IDX, dtype=torch.long, device=device))
            elif deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()

            out_seq[:, step] = torch.where(active, action, out_seq[:, step])
            lp = dist.log_prob(action)
            ent = dist.entropy()
            total_lp = total_lp + torch.where(active, lp, torch.zeros_like(lp))
            total_ent = total_ent + torch.where(active, ent, torch.zeros_like(ent))

            is_stop = (action == PTR_STOP_IDX)
            picked_card = active & (~is_stop)
            if picked_card.any():
                safe_idx = action.clamp(0, MAX_HAND - 1)
                selected.scatter_(1, safe_idx.unsqueeze(1), picked_card.unsqueeze(1) | selected.gather(1, safe_idx.unsqueeze(1)))
                chosen_bitmask = chosen_bitmask | (picked_card.long() << safe_idx)
                gather_idx = safe_idx.view(n, 1, 1).expand(n, 1, self.d_model)
                card_emb = hand_tokens.gather(1, gather_idx).squeeze(1)
                new_h = self.gru(card_emb, h)
                h = torch.where(picked_card.unsqueeze(-1), new_h, h)

            finished = finished | is_stop | ((step + 1) >= max_targets)

        return chosen_bitmask, out_seq, total_lp, total_ent

    @torch.no_grad()
    def topk_beam_masks(
        self,
        ctx_single: torch.Tensor,  # [1, D]
        hand_tokens_single: torch.Tensor,  # [1, 12, D]
        hand_mask_single: torch.Tensor,  # [1, 12] bool
        mode_id: int,
        min_targets: int,
        max_targets: int,
        beam_k: int = 8,
    ) -> list[tuple[int, float]]:
        """Beam search over pointer network to produce Top-K `(bitmask, prob)` pairs for SO-ISMCTS."""
        device = ctx_single.device
        mode_t = torch.tensor([mode_id], dtype=torch.long, device=device)
        h0 = torch.tanh(self.init_proj(torch.cat([ctx_single, self.mode_emb(mode_t)], dim=-1)))  # [1, D]
        card_keys = torch.cat([self.k_proj(hand_tokens_single), self.stop_key], dim=1)  # [1, 13, D]
        hm = hand_mask_single[0]

        # Beam entries: (log_prob, bitmask, h, finished)
        beams: list[tuple[float, int, torch.Tensor, bool]] = [(0.0, 0, h0, max_targets <= 0)]
        completed: dict[int, float] = {}

        for step in range(min(MAX_PTR_STEPS, max_targets)):
            next_beams: list[tuple[float, int, torch.Tensor, bool]] = []
            for lp, mask, h, fin in beams:
                if fin:
                    completed[mask] = max(completed.get(mask, -1e9), lp)
                    continue
                valid = torch.zeros((1, MAX_HAND + 1), dtype=torch.bool, device=device)
                any_avail = False
                for i in range(MAX_HAND):
                    if hm[i].item() and (mask & (1 << i)) == 0:
                        valid[0, i] = True
                        any_avail = True
                if step >= min_targets or not any_avail:
                    valid[0, PTR_STOP_IDX] = True
                logits = self._step_logits(h, card_keys, valid)[0]
                log_probs = F.log_softmax(logits, dim=-1)
                top_vals, top_idxs = torch.topk(log_probs, k=min(beam_k, MAX_HAND + 1))
                for val, idx_t in zip(top_vals.tolist(), top_idxs.tolist()):
                    if val < -1e6:
                        continue
                    new_lp = lp + val
                    if idx_t == PTR_STOP_IDX:
                        completed[mask] = max(completed.get(mask, -1e9), new_lp)
                    else:
                        new_mask = mask | (1 << idx_t)
                        if step + 1 >= max_targets:
                            completed[new_mask] = max(completed.get(new_mask, -1e9), new_lp)
                        else:
                            card_emb = hand_tokens_single[:, idx_t, :]
                            new_h = self.gru(card_emb, h)
                            next_beams.append((new_lp, new_mask, new_h, False))
            next_beams.sort(key=lambda x: x[0], reverse=True)
            beams = next_beams[:beam_k]
            if not beams:
                break

        for lp, mask, _, _ in beams:
            if mask != 0:
                completed[mask] = max(completed.get(mask, -1e9), lp)

        items = [(m, lp) for m, lp in completed.items() if m != 0]
        if not items:
            return []
        items.sort(key=lambda x: x[1], reverse=True)
        items = items[:beam_k]
        max_lp = items[0][1]
        exps = [float(np.exp(lp - max_lp)) for _, lp in items]
        z = sum(exps) + 1e-12
        return [(m, e / z) for (m, _), e in zip(items, exps)]


@dataclass
class BackboneOut:
    global_ctx: torch.Tensor  # [B, D]
    hand_tokens: torch.Tensor  # [B, 12, D]
    joker_tokens: torch.Tensor  # [B, 10, D]
    shop_tokens: torch.Tensor  # [B, 4, D]
    wax_tokens: torch.Tensor  # [B, 2, D]
    all_tokens: torch.Tensor  # [B, 39, D]
    all_pad_mask: torch.Tensor  # [B, 39] bool (True = padded)


class ScarletGambitNet(nn.Module):
    """Unified Entity Transformer (~2.9M params) with Dual Policy Heads & Multi-Head Lexicographic Critic."""

    def __init__(self, d_model: int = 224, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        d_ff = d_model * 4

        # Entity token projections & ID embeddings
        self.type_emb = nn.Embedding(7, d_model)  # 0:global, 1:deck, 2:hand, 3:joker, 4:shop, 5:wax, 6:level
        self.joker_id_emb = nn.Embedding(73, d_model // 2)  # 0=pad, 1..72
        self.shop_id_emb = nn.Embedding(104, d_model // 2)  # 0=empty, 1..72 Joker, 73..81 Lager, 82..99 Wax
        self.wax_id_emb = nn.Embedding(20, d_model // 2)  # 0=empty, 1..18

        self.global_proj = nn.Sequential(nn.Linear(F_GLOBAL, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.deck_proj = nn.Sequential(nn.Linear(F_DECK, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.hand_proj = nn.Sequential(nn.Linear(F_HAND, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.joker_proj = nn.Sequential(nn.Linear(F_JOKER + d_model // 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.shop_proj = nn.Sequential(nn.Linear(F_SHOP + d_model // 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.wax_proj = nn.Sequential(nn.Linear(F_WAX + d_model // 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.level_proj = nn.Sequential(nn.Linear(F_LEVEL, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.blocks = nn.ModuleList(
            [PreLNTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # ---- In-Round Tactical Policy Head ----
        # 1. Play action type head (uses global_ctx + sell-joker/wax entity scores!)
        self.play_base_type_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 4),  # 0:Play, 1:Discard, 2:Wax0, 3:Wax1
        )
        self.play_sell_joker_head = nn.Linear(d_model * 2, 1)
        self.play_sell_wax_head = nn.Linear(d_model * 2, 1)

        # 2. Cross-Attention Play Candidate Head (scores up to 48 Rust Pareto candidates!)
        self.cand_proj = nn.Sequential(
            nn.Linear(F_CAND + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cand_cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cand_norm = nn.LayerNorm(d_model)
        self.cand_score_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # 3. Autoregressive Pointer Network (Discard 1..5, Wax Seal 1..3)
        self.pointer_head = AutoregressivePointerHead(d_model)

        # ---- Shop Strategic Policy Head (20 actions) ----
        self.shop_buy_head = nn.Linear(d_model * 2, 1)
        self.shop_sell_joker_head = nn.Linear(d_model * 2, 1)
        self.shop_sell_wax_head = nn.Linear(d_model * 2, 1)
        self.shop_use_leak_head = nn.Linear(d_model * 2, 1)
        self.shop_ctrl_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),  # Refresh, LeaveShop
        )

        # ---- Multi-Head Lexicographic Value Critic ----
        self.critic_trunk = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.v_r14_head = nn.Linear(d_model, 1)
        self.v_r24_head = nn.Linear(d_model, 1)
        self.v_rounds_head = nn.Linear(d_model, 1)
        self.v_log_max_head = nn.Linear(d_model, 1)
        self.v_return_head = nn.Linear(d_model, 1)

    def encode(self, obs: dict[str, torch.Tensor]) -> BackboneOut:
        b = obs["global_feats"].shape[0]
        device = obs["global_feats"].device

        t_global = self.global_proj(obs["global_feats"]).unsqueeze(1) + self.type_emb.weight[0]
        t_deck = self.deck_proj(obs["deck_feats"]).unsqueeze(1) + self.type_emb.weight[1]
        t_hand = self.hand_proj(obs["hand_feats"]) + self.type_emb.weight[2]

        j_emb = self.joker_id_emb(obs["joker_ids"].clamp(0, 72))
        t_joker = self.joker_proj(torch.cat([obs["joker_feats"], j_emb], dim=-1)) + self.type_emb.weight[3]

        s_emb = self.shop_id_emb(obs["shop_item_ids"].clamp(0, 103))
        t_shop = self.shop_proj(torch.cat([obs["shop_feats"], s_emb], dim=-1)) + self.type_emb.weight[4]

        w_emb = self.wax_id_emb(obs["wax_ids"].clamp(0, 19))
        t_wax = self.wax_proj(torch.cat([obs["wax_feats"], w_emb], dim=-1)) + self.type_emb.weight[5]

        t_level = self.level_proj(obs["level_feats"]) + self.type_emb.weight[6]

        # Concatenate 1 + 1 + 12 + 10 + 4 + 2 + 9 = 39 tokens
        seq = torch.cat([t_global, t_deck, t_hand, t_joker, t_shop, t_wax, t_level], dim=1)

        # Padding mask (True = ignore in attention)
        pad = torch.zeros((b, 39), dtype=torch.bool, device=device)
        pad[:, 2:14] = obs["hand_mask"] == 0
        pad[:, 14:24] = obs["joker_ids"] == 0
        pad[:, 24:28] = obs["shop_item_ids"] == 0
        pad[:, 28:30] = obs["wax_ids"] == 0

        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=pad)
        seq = self.final_norm(seq)

        return BackboneOut(
            global_ctx=seq[:, 0],
            hand_tokens=seq[:, 2:14],
            joker_tokens=seq[:, 14:24],
            shop_tokens=seq[:, 24:28],
            wax_tokens=seq[:, 28:30],
            all_tokens=seq,
            all_pad_mask=pad,
        )

    def value_heads(self, global_ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.critic_trunk(global_ctx)
        return {
            "v_r14_logit": self.v_r14_head(h).squeeze(-1),
            "v_r24_logit": self.v_r24_head(h).squeeze(-1),
            "v_rounds": self.v_rounds_head(h).squeeze(-1),
            "v_log_max": self.v_log_max_head(h).squeeze(-1),
            "v_return": self.v_return_head(h).squeeze(-1),
        }

    def shop_logits(self, bb: BackboneOut, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        g = bb.global_ctx
        buy_l = self.shop_buy_head(torch.cat([bb.shop_tokens, g.unsqueeze(1).expand(-1, NUM_SHOP_SLOTS, -1)], dim=-1)).squeeze(-1)
        sj_l = self.shop_sell_joker_head(torch.cat([bb.joker_tokens, g.unsqueeze(1).expand(-1, MAX_JOKERS, -1)], dim=-1)).squeeze(-1)
        sw_l = self.shop_sell_wax_head(torch.cat([bb.wax_tokens, g.unsqueeze(1).expand(-1, NUM_WAX_SLOTS, -1)], dim=-1)).squeeze(-1)
        ul_l = self.shop_use_leak_head(torch.cat([bb.wax_tokens, g.unsqueeze(1).expand(-1, NUM_WAX_SLOTS, -1)], dim=-1)).squeeze(-1)
        ctrl_l = self.shop_ctrl_head(g)
        logits = torch.cat([buy_l, sj_l, sw_l, ul_l, ctrl_l], dim=-1)  # [B, 20]
        mask = obs["shop_action_mask"] > 0
        # Ensure at least LeaveShop is unmasked for non-shop rows
        safe_mask = mask.clone()
        safe_mask[~safe_mask.any(dim=-1), 19] = True
        return logits.masked_fill(~safe_mask, -1e9)

    def play_type_logits(self, bb: BackboneOut, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        g = bb.global_ctx
        base_l = self.play_base_type_head(g)  # [B, 4]
        sj_l = self.play_sell_joker_head(torch.cat([bb.joker_tokens, g.unsqueeze(1).expand(-1, MAX_JOKERS, -1)], dim=-1)).squeeze(-1)
        sw_l = self.play_sell_wax_head(torch.cat([bb.wax_tokens, g.unsqueeze(1).expand(-1, NUM_WAX_SLOTS, -1)], dim=-1)).squeeze(-1)
        logits = torch.cat([base_l, sj_l, sw_l], dim=-1)  # [B, 16]
        mask = obs["play_type_mask"] > 0
        safe_mask = mask.clone()
        safe_mask[~safe_mask.any(dim=-1), 0] = True
        return logits.masked_fill(~safe_mask, -1e9)

    def play_cand_logits(self, bb: BackboneOut, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-Attention Play Head over up to 48 Rust Pareto candidates."""
        # Pool contextual hand card embeddings belonging to each Pareto candidate
        bits = obs["cand_card_bits"]  # [B, 48, 12]
        denom = bits.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pooled_cards = torch.bmm(bits, bb.hand_tokens) / denom  # [B, 48, D]

        cand_q = self.cand_proj(torch.cat([obs["cand_feats"], pooled_cards], dim=-1))  # [B, 48, D]
        attn_out, _ = self.cand_cross_attn(
            cand_q, bb.all_tokens, bb.all_tokens, key_padding_mask=bb.all_pad_mask, need_weights=False
        )
        cand_h = self.cand_norm(cand_q + attn_out)
        g_exp = bb.global_ctx.unsqueeze(1).expand(-1, MAX_CANDS, -1)
        logits = self.cand_score_head(torch.cat([cand_h, g_exp], dim=-1)).squeeze(-1)  # [B, 48]

        valid = obs["cand_valid"] > 0
        safe_valid = valid.clone()
        safe_valid[~safe_valid.any(dim=-1), 0] = True
        return logits.masked_fill(~safe_valid, -1e9)

    def act(
        self,
        obs: dict[str, torch.Tensor],
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample (or argmax) full dual-policy actions + exact log_probs + value predictions."""
        bb = self.encode(obs)
        vals = self.value_heads(bb.global_ctx)
        b = obs["is_shop"].shape[0]
        device = obs["is_shop"].device

        is_shop = obs["is_shop"] > 0
        shop_l = self.shop_logits(bb, obs)
        play_t_l = self.play_type_logits(bb, obs)
        cand_l = self.play_cand_logits(bb, obs)

        shop_dist = torch.distributions.Categorical(logits=shop_l)
        play_t_dist = torch.distributions.Categorical(logits=play_t_l)
        cand_dist = torch.distributions.Categorical(logits=cand_l)

        shop_a = shop_l.argmax(dim=-1) if deterministic else shop_dist.sample()
        play_t_a = play_t_l.argmax(dim=-1) if deterministic else play_t_dist.sample()
        cand_a = cand_l.argmax(dim=-1) if deterministic else cand_dist.sample()

        primary = torch.where(is_shop, shop_a, play_t_a)
        sub_arg = torch.zeros(b, dtype=torch.long, device=device)
        ptr_seq = torch.full((b, MAX_PTR_STEPS), PTR_STOP_IDX, dtype=torch.long, device=device)

        log_prob = torch.where(is_shop, shop_dist.log_prob(shop_a), play_t_dist.log_prob(play_t_a))
        entropy = torch.where(is_shop, shop_dist.entropy(), play_t_dist.entropy())

        # Play candidate sub-action
        is_play = (~is_shop) & (play_t_a == 0)
        if is_play.any():
            sub_arg = torch.where(is_play, cand_a, sub_arg)
            log_prob = log_prob + torch.where(is_play, cand_dist.log_prob(cand_a), torch.zeros_like(log_prob))
            entropy = entropy + torch.where(is_play, cand_dist.entropy(), torch.zeros_like(entropy))

        # Pointer sub-action: Discard (play_t == 1) or card-targeting WaxSeal (play_t == 2 or 3 with max_targets > 0)
        bounds = obs["wax_target_bounds"].long()  # [B, 4]: min0, max0, min1, max1
        is_disc = (~is_shop) & (play_t_a == 1)
        is_wax0 = (~is_shop) & (play_t_a == 2) & (bounds[:, 1] > 0)
        is_wax1 = (~is_shop) & (play_t_a == 3) & (bounds[:, 3] > 0)
        need_ptr = is_disc | is_wax0 | is_wax1

        if need_ptr.any():
            idx = need_ptr.nonzero(as_tuple=False).squeeze(-1)
            mode_ids = torch.zeros(idx.shape[0], dtype=torch.long, device=device)
            min_t = torch.ones(idx.shape[0], dtype=torch.long, device=device)
            max_t = torch.full((idx.shape[0],), 5, dtype=torch.long, device=device)

            w0_sub = is_wax0[idx]
            w1_sub = is_wax1[idx]
            if w0_sub.any():
                mode_ids[w0_sub] = obs["wax_ids"][idx[w0_sub], 0].clamp(1, 18)
                min_t[w0_sub] = bounds[idx[w0_sub], 0]
                max_t[w0_sub] = bounds[idx[w0_sub], 1]
            if w1_sub.any():
                mode_ids[w1_sub] = obs["wax_ids"][idx[w1_sub], 1].clamp(1, 18)
                min_t[w1_sub] = bounds[idx[w1_sub], 2]
                max_t[w1_sub] = bounds[idx[w1_sub], 3]

            bitmask, seq, ptr_lp, ptr_ent = self.pointer_head.sample_with_seq(
                bb.global_ctx[idx],
                bb.hand_tokens[idx],
                obs["hand_mask"][idx] > 0,
                mode_ids,
                min_t,
                max_t,
                forced_seq=None,
                deterministic=deterministic,
            )
            sub_arg[idx] = bitmask
            ptr_seq[idx] = seq
            log_prob[idx] = log_prob[idx] + ptr_lp
            entropy[idx] = entropy[idx] + ptr_ent

        return {
            "primary": primary,
            "sub_arg": sub_arg,
            "ptr_seq": ptr_seq,
            "log_prob": log_prob,
            "entropy": entropy,
            **vals,
        }

    def evaluate_actions(
        self,
        obs: dict[str, torch.Tensor],
        primary: torch.Tensor,
        sub_arg: torch.Tensor,
        ptr_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact log_prob, entropy, and value heads for PPO update or BC/distillation."""
        bb = self.encode(obs)
        vals = self.value_heads(bb.global_ctx)
        device = primary.device

        is_shop = obs["is_shop"] > 0
        shop_l = self.shop_logits(bb, obs)
        play_t_l = self.play_type_logits(bb, obs)
        cand_l = self.play_cand_logits(bb, obs)

        shop_dist = torch.distributions.Categorical(logits=shop_l)
        play_t_dist = torch.distributions.Categorical(logits=play_t_l)
        cand_dist = torch.distributions.Categorical(logits=cand_l)

        shop_a = primary.clamp(0, NUM_SHOP_ACTIONS - 1)
        play_t_a = primary.clamp(0, NUM_PLAY_TYPES - 1)
        cand_a = sub_arg.clamp(0, MAX_CANDS - 1)

        log_prob = torch.where(is_shop, shop_dist.log_prob(shop_a), play_t_dist.log_prob(play_t_a))
        entropy = torch.where(is_shop, shop_dist.entropy(), play_t_dist.entropy())

        is_play = (~is_shop) & (play_t_a == 0)
        if is_play.any():
            log_prob = log_prob + torch.where(is_play, cand_dist.log_prob(cand_a), torch.zeros_like(log_prob))
            entropy = entropy + torch.where(is_play, cand_dist.entropy(), torch.zeros_like(entropy))

        bounds = obs["wax_target_bounds"].long()
        is_disc = (~is_shop) & (play_t_a == 1)
        is_wax0 = (~is_shop) & (play_t_a == 2) & (bounds[:, 1] > 0)
        is_wax1 = (~is_shop) & (play_t_a == 3) & (bounds[:, 3] > 0)
        need_ptr = is_disc | is_wax0 | is_wax1

        if need_ptr.any():
            idx = need_ptr.nonzero(as_tuple=False).squeeze(-1)
            mode_ids = torch.zeros(idx.shape[0], dtype=torch.long, device=device)
            min_t = torch.ones(idx.shape[0], dtype=torch.long, device=device)
            max_t = torch.full((idx.shape[0],), 5, dtype=torch.long, device=device)

            w0_sub = is_wax0[idx]
            w1_sub = is_wax1[idx]
            if w0_sub.any():
                mode_ids[w0_sub] = obs["wax_ids"][idx[w0_sub], 0].clamp(1, 18)
                min_t[w0_sub] = bounds[idx[w0_sub], 0]
                max_t[w0_sub] = bounds[idx[w0_sub], 1]
            if w1_sub.any():
                mode_ids[w1_sub] = obs["wax_ids"][idx[w1_sub], 1].clamp(1, 18)
                min_t[w1_sub] = bounds[idx[w1_sub], 2]
                max_t[w1_sub] = bounds[idx[w1_sub], 3]

            if ptr_seq is not None:
                _, _, ptr_lp, ptr_ent = self.pointer_head.sample_with_seq(
                    bb.global_ctx[idx],
                    bb.hand_tokens[idx],
                    obs["hand_mask"][idx] > 0,
                    mode_ids,
                    min_t,
                    max_t,
                    forced_seq=ptr_seq[idx],
                    deterministic=False,
                )
            else:
                _, ptr_lp, ptr_ent = self.pointer_head.sample_or_eval(
                    bb.global_ctx[idx],
                    bb.hand_tokens[idx],
                    obs["hand_mask"][idx] > 0,
                    mode_ids,
                    min_t,
                    max_t,
                    target_masks=sub_arg[idx],
                    deterministic=False,
                )
            log_prob = log_prob.clone()
            entropy = entropy.clone()
            log_prob[idx] = log_prob[idx] + ptr_lp
            entropy[idx] = entropy[idx] + ptr_ent

        return {
            "log_prob": log_prob,
            "entropy": entropy,
            **vals,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
