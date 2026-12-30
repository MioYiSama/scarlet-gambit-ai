use crate::heuristic::{
    evaluate_informant_value, evaluate_lager_value, evaluate_wax_seal_shop_value, infer_archetype,
    BuildArchetype,
};
use crate::solver::{generate_pareto_play_candidates, PlayCandidate, MAX_PARETO_CANDIDATES};
use crate::state::{GameState, MAX_CONSUMABLE_SLOTS};
use crate::tables::{hand_base_values, wax_seal_def, HAND_DEFS};
use crate::types::{HandType, Informant, Insignia, Phase, ShopItem};

pub const MAX_HAND: usize = 12;
pub const MAX_JOKERS: usize = 10;
pub const NUM_SHOP_SLOTS: usize = 4;
pub const NUM_WAX_SLOTS: usize = 2;
pub const NUM_HAND_TYPES: usize = 9;
pub const MAX_CANDS: usize = MAX_PARETO_CANDIDATES; // 48

pub const F_HAND: usize = 32;
pub const F_JOKER: usize = 16;
pub const F_SHOP: usize = 20;
pub const F_WAX: usize = 8;
pub const F_LEVEL: usize = 8;
pub const F_DECK: usize = 36;
pub const F_GLOBAL: usize = 40;
pub const F_CAND: usize = 28;

pub const NUM_PLAY_TYPES: usize = 16; // 0:Play, 1:Discard, 2:Wax0, 3:Wax1, 4..14:SellJoker0..9, 14..16:SellWax0..1
pub const NUM_SHOP_ACTIONS: usize = 20; // 0..4:Buy, 4..14:SellJoker, 14..16:SellWax, 16..18:UseDataLeak, 18:Refresh, 19:Leave

/// Encoded fair-information observation for a single `GameState`.
/// Strictly excludes deck order and RNG seed!
#[derive(Clone, Debug)]
pub struct EncodedObs {
    pub is_shop: u8,
    pub hand_feats: [f32; MAX_HAND * F_HAND],
    pub hand_mask: [u8; MAX_HAND],
    pub joker_ids: [u8; MAX_JOKERS], // 0 = pad, 1..=72
    pub joker_feats: [f32; MAX_JOKERS * F_JOKER],
    pub shop_item_ids: [u8; NUM_SHOP_SLOTS], // 0 = empty, 1..=72 Informant, 73..=81 Lager, 82..=99 WaxSeal
    pub shop_feats: [f32; NUM_SHOP_SLOTS * F_SHOP],
    pub wax_ids: [u8; NUM_WAX_SLOTS], // 0 = empty, 1..=18
    pub wax_feats: [f32; NUM_WAX_SLOTS * F_WAX],
    pub level_feats: [f32; NUM_HAND_TYPES * F_LEVEL],
    pub deck_feats: [f32; F_DECK],
    pub global_feats: [f32; F_GLOBAL],

    // Play Pareto candidates (valid during Playing phase)
    pub cand_feats: [f32; MAX_CANDS * F_CAND],
    pub cand_card_bits: [f32; MAX_CANDS * MAX_HAND],
    pub cand_valid: [u8; MAX_CANDS],
    pub cand_masks: [u16; MAX_CANDS], // raw bitmask over hand_cards for decoding chosen candidate!
    pub num_cands: u8,

    // Action masks
    pub play_type_mask: [u8; NUM_PLAY_TYPES],
    pub shop_action_mask: [u8; NUM_SHOP_ACTIONS],
    // Wax seal target limits for slot 0 and slot 1 (min, max)
    pub wax_target_bounds: [u8; 4], // [min0, max0, min1, max1]
}

impl Default for EncodedObs {
    fn default() -> Self {
        Self {
            is_shop: 0,
            hand_feats: [0.0; MAX_HAND * F_HAND],
            hand_mask: [0; MAX_HAND],
            joker_ids: [0; MAX_JOKERS],
            joker_feats: [0.0; MAX_JOKERS * F_JOKER],
            shop_item_ids: [0; NUM_SHOP_SLOTS],
            shop_feats: [0.0; NUM_SHOP_SLOTS * F_SHOP],
            wax_ids: [0; NUM_WAX_SLOTS],
            wax_feats: [0.0; NUM_WAX_SLOTS * F_WAX],
            level_feats: [0.0; NUM_HAND_TYPES * F_LEVEL],
            deck_feats: [0.0; F_DECK],
            global_feats: [0.0; F_GLOBAL],
            cand_feats: [0.0; MAX_CANDS * F_CAND],
            cand_card_bits: [0.0; MAX_CANDS * MAX_HAND],
            cand_valid: [0; MAX_CANDS],
            cand_masks: [0; MAX_CANDS],
            num_cands: 0,
            play_type_mask: [0; NUM_PLAY_TYPES],
            shop_action_mask: [0; NUM_SHOP_ACTIONS],
            wax_target_bounds: [0; 4],
        }
    }
}

pub fn encode_obs(state: &GameState) -> (EncodedObs, Vec<PlayCandidate>) {
    let mut obs = EncodedObs::default();
    let is_shop = state.phase == Phase::Shop;
    obs.is_shop = if is_shop { 1 } else { 0 };

    let zs = state.zone_stats();
    let td = state.tier_def();
    let rules = state.rule_flags();
    let arch = infer_archetype(state);

    // 1. Hand cards (up to 12)
    let hand_n = state.hand_cards.len().min(MAX_HAND);
    for (i, &c) in state.hand_cards.iter().take(hand_n).enumerate() {
        obs.hand_mask[i] = 1;
        let base = i * F_HAND;
        obs.hand_feats[base] = 1.0;
        let r_idx = (c.rank.saturating_sub(1) as usize).min(12);
        obs.hand_feats[base + 1 + r_idx] = 1.0;
        obs.hand_feats[base + 14 + c.suit.idx()] = 1.0;
        obs.hand_feats[base + 18 + (c.insignia as usize).min(8)] = 1.0;
        obs.hand_feats[base + 27 + (c.edition as usize).min(3)] = 1.0;
        obs.hand_feats[base + 31] = (c.base_chips() as f32) / 80.0;
    }

    // 2. Owned Informants (up to 10)
    for (i, j) in state.jokers.iter().take(MAX_JOKERS).enumerate() {
        obs.joker_ids[i] = j.id;
        let base = i * F_JOKER;
        obs.joker_feats[base] = 1.0;
        obs.joker_feats[base + 1 + (j.edition as usize).min(4)] = 1.0;
        obs.joker_feats[base + 6] = if j.is_fate { 1.0 } else { 0.0 };
        obs.joker_feats[base + 7] = (j.buy_price() as f32) / 15.0;
        obs.joker_feats[base + 8] = (j.sell_price() as f32) / 10.0;
        obs.joker_feats[base + 9] = ((j.effective_chips().max(0) as f32).ln_1p()) / 8.0;
        obs.joker_feats[base + 10] = ((j.mult.max(0) as f32).ln_1p()) / 6.0;
        obs.joker_feats[base + 11] = ((j.effective_mult_mul().max(0.1) as f32).ln()) / 4.0;
        obs.joker_feats[base + 12] = (j.counter as f32) / 20.0;
        obs.joker_feats[base + 13] = if j.round_flag { 1.0 } else { 0.0 };
        obs.joker_feats[base + 14] = (j.round_aux as f32) / 10.0;
        obs.joker_feats[base + 15] = (evaluate_informant_value(state, j, false) as f32) / 100.0;
    }

    // 3. Shop slots (4)
    let slots_full = state.jokers.len() >= state.max_joker_slots();
    for (slot, &item) in state.shop_slots.iter().enumerate() {
        let base = slot * F_SHOP;
        if item.is_empty() {
            continue;
        }
        let price = item.buy_price();
        obs.shop_feats[base] = 1.0;
        obs.shop_feats[base + 10] = (price as f32) / 15.0;
        obs.shop_feats[base + 11] = if state.can_buy_shop_slot(slot) { 1.0 } else { 0.0 };
        obs.shop_feats[base + 12] = if state.money >= price { 1.0 } else { 0.0 };
        obs.shop_feats[base + 13] = ((state.money - price) as f32 / 30.0).clamp(-1.0, 3.0);
        obs.shop_feats[base + 14] = if state.money - price >= 25 { 1.0 } else { 0.0 };
        obs.shop_feats[base + 18] = if slots_full { 1.0 } else { 0.0 };

        match item {
            ShopItem::Empty => {}
            ShopItem::Informant {
                id,
                edition,
                is_fate,
            } => {
                obs.shop_item_ids[slot] = id; // 1..=72
                obs.shop_feats[base + 1] = 1.0;
                obs.shop_feats[base + 4 + (edition as usize).min(4)] = 1.0;
                obs.shop_feats[base + 9] = if is_fate { 1.0 } else { 0.0 };
                let cand = Informant::new(id, edition, is_fate);
                obs.shop_feats[base + 15] = (evaluate_informant_value(state, &cand, true) as f32) / 100.0;
            }
            ShopItem::Lager { hand } => {
                obs.shop_item_ids[slot] = 73 + (hand.idx() as u8); // 73..=81
                obs.shop_feats[base + 2] = 1.0;
                obs.shop_feats[base + 4] = 1.0; // Base edition
                obs.shop_feats[base + 15] = (evaluate_lager_value(state, hand) as f32) / 100.0;
                obs.shop_feats[base + 16] = (state.hand_levels[hand.idx()] as f32) / 10.0;
            }
            ShopItem::WaxSeal { id } => {
                obs.shop_item_ids[slot] = 81 + id; // 82..=99
                obs.shop_feats[base + 3] = 1.0;
                obs.shop_feats[base + 4] = 1.0;
                obs.shop_feats[base + 15] = (evaluate_wax_seal_shop_value(state, id) as f32) / 100.0;
                let target_ins = match id {
                    1 => Some(Insignia::Bellow),
                    2 => Some(Insignia::Seize),
                    3 => Some(Insignia::Morph),
                    9 => Some(Insignia::Chaos),
                    10 => Some(Insignia::Lurk),
                    11 => Some(Insignia::Sacrifice),
                    12 => Some(Insignia::Bind),
                    17 => Some(Insignia::OpportuneChance),
                    _ => None,
                };
                if let Some(ins) = target_ins {
                    if zs.insignia_type_counts[ins as usize] == 0 {
                        obs.shop_feats[base + 17] = 1.0;
                    }
                }
            }
        }
    }

    // 4. Wax Seal Consumables (2)
    for (slot, &wid) in state.consumables.iter().take(MAX_CONSUMABLE_SLOTS).enumerate() {
        obs.wax_ids[slot] = wid;
        let def = wax_seal_def(wid);
        obs.wax_target_bounds[slot * 2] = def.min_targets;
        obs.wax_target_bounds[slot * 2 + 1] = def.max_targets;
        let base = slot * F_WAX;
        obs.wax_feats[base] = 1.0;
        obs.wax_feats[base + 1] = (def.sell as f32) / 5.0;
        obs.wax_feats[base + 2] = (def.min_targets as f32) / 3.0;
        obs.wax_feats[base + 3] = (def.max_targets as f32) / 3.0;
        let usable = if def.max_targets == 0 {
            true
        } else {
            !is_shop && state.hand_cards.len() >= (def.min_targets as usize)
        };
        obs.wax_feats[base + 4] = if usable { 1.0 } else { 0.0 };
        obs.wax_feats[base + 5] = if wid == 4 { 1.0 } else { 0.0 };
        obs.wax_feats[base + 6] = if wid == 4 {
            (state.money.clamp(0, 20) as f32) / 20.0
        } else {
            0.0
        };
    }

    // 5. 9 Hand levels
    let max_lv = state.hand_levels.iter().copied().max().unwrap_or(1);
    for (i, &ht) in HandType::ALL.iter().enumerate() {
        let lv = state.hand_levels[i];
        let (bc, bm) = hand_base_values(ht, lv);
        let d = HAND_DEFS[i];
        let base = i * F_LEVEL;
        obs.level_feats[base] = (i as f32) / 8.0;
        obs.level_feats[base + 1] = (lv as f32) / 15.0;
        obs.level_feats[base + 2] = (bc as f32).ln_1p() / 7.0;
        obs.level_feats[base + 3] = (bm as f32).ln_1p() / 5.0;
        obs.level_feats[base + 4] = (d.growth_chips as f32) / 50.0;
        obs.level_feats[base + 5] = (d.growth_mult as f32) / 5.0;
        obs.level_feats[base + 6] = if lv == max_lv && lv > 1 { 1.0 } else { 0.0 };
    }

    // 6. Unordered DeckCards distribution (STRICT FAIR INFORMATION BOUNDARY — only multiset counts!)
    obs.deck_feats[0] = (state.deck_cards.len() as f32) / 52.0;
    obs.deck_feats[1] = (zs.total_active_cards as f32) / 52.0;
    obs.deck_feats[2] = ((52 - zs.total_active_cards).max(0) as f32) / 20.0;
    let mut face_cnt = 0;
    let mut odd_cnt = 0;
    for c in &state.deck_cards {
        if !c.is_chaos() {
            let r_idx = (c.rank.saturating_sub(1) as usize).min(12);
            obs.deck_feats[3 + r_idx] += 0.25;
            obs.deck_feats[16 + c.suit.idx()] += 1.0 / 13.0;
            if rules.is_card_considered_face(*c) {
                face_cnt += 1;
            }
            if c.is_odd() {
                odd_cnt += 1;
            }
        }
        if c.insignia != Insignia::None {
            obs.deck_feats[20 + (c.insignia as usize - 1).min(7)] += 0.1;
        }
        obs.deck_feats[28 + (c.edition as usize).min(3)] += 0.1;
    }
    obs.deck_feats[32] = (zs.chaos_count as f32) / 10.0;
    obs.deck_feats[33] = (zs.distinct_insignia_count() as f32) / 8.0;
    obs.deck_feats[34] = (face_cnt as f32) / 12.0;
    obs.deck_feats[35] = (odd_cnt as f32) / 20.0;

    // 7. Global context (40 dims)
    obs.global_feats[state.character as usize] = 1.0;
    obs.global_feats[6] = (state.tier as u8 as f32) / 8.0;
    obs.global_feats[7] = if is_shop { 1.0 } else { 0.0 };
    obs.global_feats[8] = (state.current_round as f32) / 24.0;
    obs.global_feats[9] = ((td.total_rounds.saturating_sub(state.current_round)) as f32) / 24.0;
    obs.global_feats[10] = if td.hell_start_round > 0 && state.current_round >= td.hell_start_round { 1.0 } else { 0.0 };
    obs.global_feats[11] = if state.reached_regular_clear { 1.0 } else { 0.0 };
    let target = state.round_goal(state.current_round).max(1) as f64;
    let rem = (state.target_score - state.total_score).max(0) as f64;
    obs.global_feats[12] = (target.ln_1p() as f32) / 15.0;
    obs.global_feats[13] = ((state.total_score.max(0) as f64).ln_1p() as f32) / 15.0;
    obs.global_feats[14] = ((state.total_score as f64) / target).clamp(0.0, 2.0) as f32;
    obs.global_feats[15] = (rem.ln_1p() as f32) / 15.0;
    obs.global_feats[16] = (state.hands_remaining as f32) / 6.0;
    obs.global_feats[17] = (state.discards_remaining as f32) / 6.0;
    obs.global_feats[18] = (state.max_hands_per_round() as f32) / 6.0;
    obs.global_feats[19] = (state.max_discards_per_round() as f32) / 6.0;
    obs.global_feats[20] = (state.hand_limit() as f32) / 12.0;
    obs.global_feats[21] = (state.money as f32 / 50.0).clamp(-0.5, 4.0);
    let interest_now = if state.character == crate::types::Character::Bentham {
        0
    } else {
        (state.money / 5).clamp(0, 5)
    };
    obs.global_feats[22] = (interest_now as f32) / 5.0;
    obs.global_feats[23] = (state.refresh_cost as f32) / 15.0;
    obs.global_feats[24] = (state.shop_refresh_count as f32) / 20.0;
    obs.global_feats[25] = (state.jokers.len() as f32) / 10.0;
    obs.global_feats[26] = (state.max_joker_slots() as f32) / 10.0;
    obs.global_feats[27] = (state.consumables.len() as f32) / 2.0;
    obs.global_feats[28] = (state.total_lagers_drunk as f32) / 20.0;
    obs.global_feats[29] = ((state.max_hand_score.max(0) as f64).ln_1p() as f32) / 18.0;
    obs.global_feats[30] = if rules.radiatio { 1.0 } else { 0.0 };
    obs.global_feats[31] = if rules.clemency { 1.0 } else { 0.0 };
    obs.global_feats[32] = if rules.alliance { 1.0 } else { 0.0 };
    obs.global_feats[33] = if rules.leap_of_faith { 1.0 } else { 0.0 };
    obs.global_feats[34] = if rules.ensemble { 1.0 } else { 0.0 };
    obs.global_feats[35] = if td.blue_notes { 1.0 } else { 0.0 };
    obs.global_feats[36] = (td.fate_bps as f32) / 10000.0;
    let arch_idx = match arch {
        BuildArchetype::Flush => 0,
        BuildArchetype::Straight => 1,
        BuildArchetype::Pairs => 2,
        BuildArchetype::HighCard => 3,
        BuildArchetype::Balanced => 4,
    };
    obs.global_feats[37] = (arch_idx as f32) / 4.0;
    let next_r = (state.current_round + 1).min(td.total_rounds);
    obs.global_feats[38] = ((state.round_goal(next_r) as f64).ln_1p() as f32) / 15.0;
    obs.global_feats[39] = (state.shop_actions_this_visit as f32) / 24.0;

    // 8. Pareto Play Candidates & Action Masks
    let mut cands = Vec::new();
    if state.phase == Phase::Playing {
        cands = generate_pareto_play_candidates(state, MAX_CANDS);
        obs.num_cands = cands.len() as u8;
        let best_exp = cands.first().map_or(1.0, |c| c.eval.expected_score.max(1.0));
        let rem_f = rem.max(1.0);

        for (ci, c) in cands.iter().enumerate() {
            obs.cand_valid[ci] = 1;
            obs.cand_masks[ci] = c.eval.hand_mask;
            let base = ci * F_CAND;
            obs.cand_feats[base] = 1.0;
            obs.cand_feats[base + 1 + c.eval.primary_hand.idx()] = 1.0;
            obs.cand_feats[base + 10] = (c.cards_played as f32) / 5.0;
            obs.cand_feats[base + 11] = (c.eval.scoring_count as f32) / 5.0;
            obs.cand_feats[base + 12] = ((c.cards_played.saturating_sub(c.eval.scoring_count)) as f32) / 5.0;
            obs.cand_feats[base + 13] = (c.eval.expected_score.max(0.0).ln_1p() as f32) / 15.0;
            obs.cand_feats[base + 14] = ((c.eval.min_score.max(0) as f64).ln_1p() as f32) / 15.0;
            obs.cand_feats[base + 15] = ((c.eval.max_score.max(0) as f64).ln_1p() as f32) / 15.0;
            obs.cand_feats[base + 16] = (c.eval.expected_score / rem_f).clamp(0.0, 3.0) as f32;
            obs.cand_feats[base + 17] = ((c.eval.min_score as f64) / rem_f).clamp(0.0, 3.0) as f32;
            obs.cand_feats[base + 18] = if c.lethal_guaranteed { 1.0 } else { 0.0 };
            obs.cand_feats[base + 19] = if c.lethal_expected { 1.0 } else { 0.0 };
            obs.cand_feats[base + 20] = (c.effective_money as f32 / 20.0).clamp(0.0, 3.0);
            obs.cand_feats[base + 21] = (c.eval.expected_breaks as f32) / 3.0;
            obs.cand_feats[base + 22] = (c.eval.permanent_growth as f32) / 15.0;
            obs.cand_feats[base + 23] = (c.eval.discards_recovered as f32) / 3.0;
            obs.cand_feats[base + 24] = (c.eval.held_lurk_count as f32) / 4.0;
            obs.cand_feats[base + 25] = (c.eval.held_bind_count as f32) / 4.0;
            obs.cand_feats[base + 26] = if (c.eval.expected_score as i64) > state.max_hand_score { 1.0 } else { 0.0 };
            obs.cand_feats[base + 27] = (c.eval.expected_score / best_exp).clamp(0.0, 1.0) as f32;

            let mbase = ci * MAX_HAND;
            for h in 0..hand_n {
                if (c.eval.hand_mask & (1 << h)) != 0 {
                    obs.cand_card_bits[mbase + h] = 1.0;
                }
            }
        }

        // Play type action mask:
        if !cands.is_empty() && state.hands_remaining > 0 {
            obs.play_type_mask[0] = 1;
        }
        if state.discards_remaining > 0 && hand_n > 0 && !state.deck_cards.is_empty() {
            obs.play_type_mask[1] = 1;
        }
        for slot in 0..state.consumables.len().min(2) {
            let def = wax_seal_def(state.consumables[slot]);
            if def.max_targets == 0 || hand_n >= (def.min_targets as usize) {
                obs.play_type_mask[2 + slot] = 1;
            }
        }
        for (i, j) in state.jokers.iter().take(MAX_JOKERS).enumerate() {
            if !j.is_fate {
                obs.play_type_mask[4 + i] = 1;
            }
        }
        for slot in 0..state.consumables.len().min(2) {
            obs.play_type_mask[14 + slot] = 1;
        }
    } else if state.phase == Phase::Shop {
        let cap_hit = state.shop_actions_this_visit >= 24;
        if !cap_hit {
            for s in 0..4 {
                if state.can_buy_shop_slot(s) {
                    obs.shop_action_mask[s] = 1;
                }
            }
            for (i, j) in state.jokers.iter().take(MAX_JOKERS).enumerate() {
                if !j.is_fate {
                    obs.shop_action_mask[4 + i] = 1;
                }
            }
            for slot in 0..state.consumables.len().min(2) {
                obs.shop_action_mask[14 + slot] = 1;
                if state.consumables[slot] == 4 {
                    obs.shop_action_mask[16 + slot] = 1;
                }
            }
            if state.money >= state.refresh_cost {
                obs.shop_action_mask[18] = 1;
            }
        }
        obs.shop_action_mask[19] = 1; // LeaveShop always legal!
    }

    (obs, cands)
}
