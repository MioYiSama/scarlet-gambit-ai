use std::time::Instant;

use crate::heuristic::{
    choose_wax_seal_use, evaluate_informant_value, evaluate_wax_seal_shop_value,
    generate_smart_discard_masks, heuristic_play_action, simulate_next_round_clear_prob,
};
use crate::rng::FastRng;
use crate::solver::{
    apply_canonical_joker_order, apply_optimal_joker_order_for_play, generate_pareto_play_candidates,
};
use crate::state::GameState;
use crate::types::{Action, Character, Edition, Phase, ShopItem};

/// Configuration for SO-ISMCTS (in-round) and Value-Guided Shop Tree Search.
#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    /// Max wall-clock budget per step in milliseconds (0 = use sim counts only).
    pub time_budget_ms: u64,
    /// Max SO-ISMCTS simulations for in-round play.
    pub play_sims: usize,
    /// Number of next-round greedy rollout trials per shop leaf node.
    pub shop_rollouts_per_leaf: usize,
    /// Number of Monte Carlo shop refresh samples for the Refresh chance node.
    pub shop_refresh_samples: usize,
    /// Max deterministic shop leaves evaluated per shop step.
    pub shop_max_leaves: usize,
    /// PUCT exploration constant.
    pub c_puct: f64,
    /// Threshold of V_R24 (or clear prob) above which secondary MaxHandScore objective activates.
    pub max_hand_v_thresh: f64,
}

impl SearchConfig {
    /// Lightweight search config for Stage 2 Expert Iteration / Distillation (~20-50ms/step, runs across 24 threads!).
    pub fn fast_distill() -> Self {
        Self {
            time_budget_ms: 0,
            play_sims: 48,
            shop_rollouts_per_leaf: 4,
            shop_refresh_samples: 6,
            shop_max_leaves: 16,
            c_puct: 1.4,
            max_hand_v_thresh: 0.98,
        }
    }

    /// Deep offline test-time search config (1-3 seconds/step budget!).
    pub fn deep_offline(budget_ms: u64) -> Self {
        Self {
            time_budget_ms: budget_ms,
            play_sims: 800,
            shop_rollouts_per_leaf: 12,
            shop_refresh_samples: 18,
            shop_max_leaves: 36,
            c_puct: 1.5,
            max_hand_v_thresh: 0.98,
        }
    }
}

/// Neural lexicographic critic evaluation for a leaf state (used in Shop Tree Search & SO-ISMCTS).
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuralLeafValue {
    pub v_r24: f64,
    pub v_rounds: f64,
    pub v_return: f64,
    pub v_log_max: f64,
}

/// Optional neural prior & value hints supplied by Python Entity Transformer for a root state.
#[derive(Clone, Debug, Default)]
pub struct NeuralHints {
    /// Root predicted `P(clear R24)` from Critic `v_r24` head.
    pub v_r24: Option<f64>,
    /// Prior probabilities for `(Action, prior_prob)` at root.
    pub action_priors: Vec<(Action, f64)>,
    /// Extra pointer-beam discard masks proposed by the neural network.
    pub extra_discard_masks: Vec<(u16, f64)>,
}

/// Result of a search step (action + visit distribution for Stage 2 distillation!).
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_action: Action,
    pub win_prob_est: f64,
    pub value_est: f64,
    pub sims_done: usize,
    pub action_visits: Vec<(Action, u32, f64, f64)>, // (action, visits, mean_q, win_prob)
}

/// Evaluate long-term strategic build value of a `GameState` (used at round-end & shop leaves,
/// optionally blended with neural Critic `V_R24`).
/// Captures:
/// 1. Projected multiplicative R24 hand-score ceiling (Chips * AddMult * prod(xMult)).
/// 2. Fate-slot lock discipline (heavily penalizes locking precious slots with weak Fate informants).
/// 3. Calibrated interest floor ($25 cap) so surplus cash above $25 is eagerly invested into scaling!
pub fn evaluate_strategic_build_value(state: &GameState) -> f64 {
    let round = state.current_round as f64;
    let total_r = state.tier_def().total_rounds as f64;
    let rounds_left = (total_r - round).max(0.0);
    let is_argos = state.character == Character::Argos;
    let is_lorin = state.character == Character::Lorin;
    let zs = state.zone_stats();
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);

    // 1. Owned Informant synergy, Fate-lock penalty, AND projected multiplicative R24 score ceiling!
    let mut joker_val = 0.0f64;
    let mut fate_lock_penalty = 0.0f64;

    // Projected R24 typical hand Chips, AddMult, and xMult product!
    let best_lv_idx = state
        .hand_levels
        .iter()
        .enumerate()
        .max_by_key(|&(_, &lv)| lv)
        .map(|(i, _)| i)
        .unwrap_or(3);
    let (bc, bm) = crate::tables::hand_base_values(
        crate::types::HandType::from_idx(best_lv_idx),
        state.hand_levels[best_lv_idx],
    );
    let mut proj_chips = (bc as f64) + 45.0;
    let mut proj_add_mult = (bm as f64) + 2.0;
    let mut proj_xmult = 1.0f64;

    for j in &state.jokers {
        let jv = evaluate_informant_value(state, j, false);
        joker_val += jv;

        // CRITICAL Tier VIII discipline: penalize locking a permanent Fate slot with a mediocre informant!
        if j.is_fate && j.edition != Edition::Fervour {
            let slot_weight = if is_argos { 1.45 } else { 1.0 };
            if jv < 42.0 {
                fate_lock_penalty += (46.0 - jv) * 1.5 * slot_weight;
            } else if jv < 55.0 {
                fate_lock_penalty += (55.0 - jv) * 0.55 * slot_weight;
            }
        }

        // Accumulate projected R24 Chips / +Mult / ×Mult power
        match j.id {
            1..=4 => proj_add_mult += 11.0,
            5..=9 => proj_add_mult += 10.0,
            10..=14 => proj_chips += 60.0,
            16 => proj_xmult *= j.effective_mult_mul() + 0.03 * rounds_left,
            19 => proj_xmult *= if state.character == Character::Gratia || has(20) || has(18) { 2.0 } else { 1.65 },
            22 => proj_chips += (j.chips as f64) + 12.0 * rounds_left,
            23 => proj_xmult *= j.mult_mul + 0.22 * rounds_left,
            24 => proj_chips += 25.0 * (state.max_discards_per_round() as f64),
            26 | 27 | 34 => {
                proj_chips += 35.0;
                proj_add_mult += 8.0;
                if j.id == 34 && has(35) {
                    proj_xmult *= 2.5;
                }
            }
            28 => proj_chips += (j.chips as f64) + 18.0 * rounds_left,
            30 => proj_xmult *= if has(29) || has(18) { 3.0 } else { 2.1 },
            32 => if !is_lorin || has(31) { proj_chips += 75.0; },
            33 => if !is_lorin || has(31) { proj_add_mult += 16.0; },
            35 => if !is_lorin { proj_xmult *= if has(34) { 4.0 } else { 2.6 }; },
            36 => proj_add_mult += 15.0,
            37 => proj_chips += 25.0 * ((zs.chaos_count as f64) + if has(39) { rounds_left } else { 0.0 }),
            38 => proj_xmult *= j.effective_mult_mul() + if has(39) { 0.2 * rounds_left } else { 0.0 },
            40 => proj_add_mult += 3.0 * (state.max_joker_slots() as f64),
            42 => proj_xmult *= 2.8,
            44 => proj_xmult *= 1.0 + ((zs.insignia_count as f64 + rounds_left * 0.6) / 2.0) * 0.15,
            45 => proj_add_mult += 10.0,
            46 => proj_chips += 75.0,
            47 => proj_xmult *= j.mult_mul + if has(57) { 0.22 * rounds_left } else { 0.07 * rounds_left },
            51 => {
                let lv_sum: i32 = state.hand_levels.iter().map(|&x| x as i32).sum();
                proj_add_mult += (lv_sum as f64) * 2.0 + rounds_left * 1.5;
            }
            54 => proj_add_mult += (j.mult as f64) + 14.0 * rounds_left,
            55 => proj_xmult *= j.mult_mul + 0.07 * rounds_left,
            56 => proj_add_mult += 12.0,
            58 => {
                let est_ref = (j.counter as f64) + rounds_left * 1.4;
                proj_chips += 20.0 * est_ref;
                proj_xmult *= 1.0 + 0.1 * est_ref;
            }
            59 => proj_chips += 15.0 * (state.hand_levels[best_lv_idx] as f64),
            60 => proj_chips += 55.0,
            61 => proj_chips += (j.chips as f64) + 25.0 * rounds_left,
            62 => proj_add_mult += (j.mult as f64) + 7.0 * rounds_left,
            63 => proj_add_mult += 15.0,
            64 => proj_chips += 40.0,
            65 => proj_chips += (j.chips as f64) + 10.0 * rounds_left,
            66 => proj_xmult *= j.mult_mul + 0.12 * rounds_left,
            67 => proj_add_mult += 10.0 * ((52 - zs.total_active_cards).max(0) as f64),
            68 => proj_xmult *= j.mult_mul + 0.10 * rounds_left,
            69 => proj_xmult *= 1.0 + (zs.distinct_insignia_count().max(1) as f64 + 0.2 * rounds_left).min(7.0) * 0.3,
            71 => proj_add_mult += (j.mult as f64) + 18.0 * rounds_left,
            72 => {
                proj_chips += 12.0;
                proj_add_mult += 8.0;
            }
            _ => {}
        }

        match j.edition {
            Edition::Fear => proj_chips += 50.0,
            Edition::Cunning => proj_add_mult += 10.0,
            Edition::Delight => proj_xmult *= 1.5,
            _ => {}
        }
    }

    let proj_r24_hand_score = (proj_chips * proj_add_mult * proj_xmult).max(1.0);
    // Log-power reward strongly incentivizes balanced Chips * AddMult * xMult * xMult builds!
    let ceiling_bonus = proj_r24_hand_score.ln_1p() * 24.0;

    // 2. Hand levels value
    let max_lv = state.hand_levels.iter().copied().max().unwrap_or(1) as f64;
    let sum_lv: f64 = state.hand_levels.iter().map(|&x| (x as f64) - 1.0).sum();
    let lv_val = (max_lv - 1.0) * 14.0 + sum_lv * 5.0;

    // 3. Deck quality (enhanced cards, deck thinning, Editions)
    let mut deck_val = 0.0f64;
    for c in state
        .deck_cards
        .iter()
        .chain(&state.hand_cards)
        .chain(&state.played_cards)
        .chain(&state.discard_pile)
    {
        match c.insignia {
            crate::types::Insignia::Sacrifice => deck_val += 8.5,
            crate::types::Insignia::Lurk => deck_val += 7.5,
            crate::types::Insignia::Bind => deck_val += if round <= 18.0 { 5.5 } else { 1.0 },
            crate::types::Insignia::Bellow | crate::types::Insignia::Seize => deck_val += 3.5,
            crate::types::Insignia::OpportuneChance => deck_val += 4.0,
            crate::types::Insignia::Morph => deck_val += 3.5,
            crate::types::Insignia::Chaos => deck_val += 2.5,
            crate::types::Insignia::None => {}
        }
        match c.edition {
            Edition::Delight => deck_val += 12.0,
            Edition::Cunning => deck_val += 6.5,
            Edition::Fear => deck_val += 4.5,
            _ => {}
        }
    }
    let thinned = (52 - zs.total_active_cards).max(0) as f64;
    deck_val += thinned * 1.4;

    // 4. Calibrated Economy & Interest valuation:
    // Gently respect $5 interest breakpoints up to $25, without starving early/mid Informant & Lager purchases!
    let econ_horizon = (rounds_left / 14.0).clamp(0.05, 1.0);
    let money_f = state.money.max(0) as f64;
    let (interest_val, cash_val) = if state.character == Character::Bentham {
        (0.0, money_f * 0.42 * econ_horizon)
    } else {
        let interest_tier = (state.money / 5).clamp(0, 5) as f64;
        let base_cash = money_f.min(25.0);
        let surplus_cash = (money_f - 25.0).max(0.0);
        (
            interest_tier * 2.6 * econ_horizon,
            (base_cash * 0.48 + surplus_cash * 0.25) * econ_horizon,
        )
    };

    // 5. Held consumables value
    let mut cons_val = 0.0f64;
    for &wid in &state.consumables {
        cons_val += evaluate_wax_seal_shop_value(state, wid) * 0.45;
    }

    joker_val * 0.80 + ceiling_bonus + lv_val + deck_val + interest_val + cash_val + cons_val
        - fate_lock_penalty
}

/// Fast greedy rollout of the remainder of the current round on an already-determinized state!
fn rollout_to_round_end(sim: &mut GameState, rng: &mut FastRng) {
    let mut steps = 0;
    while sim.phase == Phase::Playing && steps < 24 {
        apply_canonical_joker_order(sim);
        let act = heuristic_play_action(sim, rng, false);
        if let Action::Play(m) = act {
            apply_optimal_joker_order_for_play(sim, m);
        }
        let info = sim.step(act);
        steps += 1;
        if info.round_won || !matches!(sim.phase, Phase::Playing) {
            break;
        }
    }
}

/// Evaluate terminal state at end of a simulated round for SO-ISMCTS.
/// Returns `(won_round: f64, scalar_utility: f64)`.
fn eval_round_leaf(
    root: &GameState,
    root_build_val: f64,
    leaf: &GameState,
    allow_max_hand_push: bool,
) -> (f64, f64) {
    if leaf.phase == Phase::Lost {
        let ratio = (leaf.total_score as f64 / root.target_score.max(1) as f64).clamp(0.0, 0.99);
        return (0.0, -1.5 + 0.4 * ratio);
    }

    // Won the round (either entered Shop or Won full R24 run!)
    let mut util = 1.0;
    if leaf.phase == Phase::Won {
        // R24 CLEARED! Strictly maximize MaxHandScore now!
        let mh = (leaf.max_hand_score.max(1) as f64).ln_1p();
        util += 0.5 + 0.08 * (mh - 12.0).max(0.0);
        return (1.0, util);
    }

    let leaf_build_val = evaluate_strategic_build_value(leaf);
    let build_delta = (leaf_build_val - root_build_val) / 160.0;
    util += build_delta.clamp(-0.25, 0.30);

    // Extra protection against breaking Sacrifice cards needlessly
    let broken_delta = leaf.destruct_cards.len().saturating_sub(root.destruct_cards.len()) as f64;
    util -= 0.03 * broken_delta;

    // Lexicographic secondary objective: ONLY when V_R24 >= 0.98 (or R24), push MaxHandScore!
    if allow_max_hand_push && leaf.max_hand_score > root.max_hand_score {
        let d_log = (leaf.max_hand_score.max(1) as f64).ln_1p()
            - (root.max_hand_score.max(1) as f64).ln_1p();
        util += 0.04 * d_log;
    }

    (1.0, util)
}

/// Conservative Wilson Lower Confidence Bound (`z = 1.0`, ~84% one-sided LCB) for round-clear rate.
/// Prevents 1-visit lucky rollouts (`1/1 = 100%`) from disqualifying solid high-visit actions (`115/120 = 95.8%`)!
#[inline]
fn wilson_lcb(wins: f64, visits: u32) -> f64 {
    if visits == 0 {
        return 0.0;
    }
    let n = visits as f64;
    let p = (wins / n).clamp(0.0, 1.0);
    let z2 = 1.0f64;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let half = ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    ((center - half) / denom).clamp(0.0, 1.0)
}

/// In-round **SO-ISMCTS** (Single-Observer Information Set MCTS) with strict fair determinization!
pub fn search_in_round_so_ismcts(
    root: &GameState,
    cfg: SearchConfig,
    hints: Option<&NeuralHints>,
    rng: &mut FastRng,
) -> SearchResult {
    debug_assert_eq!(root.phase, Phase::Playing);
    let t_start = Instant::now();

    // 1. Collect legal root candidate actions (Pareto Plays + Smart/Neural Discards + Wax Seals)
    let cands = generate_pareto_play_candidates(root, 28);
    if cands.is_empty() {
        return SearchResult {
            best_action: Action::Play(1),
            win_prob_est: 0.0,
            value_est: -1.0,
            sims_done: 0,
            action_visits: vec![],
        };
    }

    let is_final_round = root.current_round >= root.tier_def().total_rounds;
    let rem_needed = (root.target_score - root.total_score).max(1) as f64;
    let per_hand_pace = rem_needed / (root.hands_remaining.max(1) as f64);
    let best_play_exp = cands.first().map_or(0.0, |c| c.eval.expected_score);
    let best_play_is_hc = cands.first().map_or(true, |c| c.eval.primary_hand == crate::types::HandType::HighCard);
    let has_guaranteed_lethal = cands.iter().any(|c| c.lethal_guaranteed);

    let mut root_actions: Vec<Action> = Vec::with_capacity(28);
    let mut heur_priors: Vec<f64> = Vec::with_capacity(28);
    let mut is_guaranteed_lethal_act: Vec<bool> = Vec::with_capacity(28);

    // Add focused top Pareto play candidates (up to 14 so sims concentrate cleanly)
    for (i, c) in cands.iter().take(14).enumerate() {
        // On R1..R23 without lethal, skip ultra-weak holdback plays (<20% of best score) unless very few candidates
        if !is_final_round
            && !has_guaranteed_lethal
            && i >= 6
            && c.eval.expected_score < best_play_exp * 0.25
            && c.eval.permanent_growth <= 0.0
            && c.effective_money <= 0.0
        {
            continue;
        }
        let act = Action::Play(c.eval.hand_mask);
        let mut p = 0.04 + 0.24 / ((i + 1) as f64);
        if c.lethal_guaranteed {
            p += 0.45;
        } else if c.lethal_expected {
            p += 0.20;
        }
        if c.eval.expected_score >= rem_needed * 0.5 {
            p += 0.08;
        }
        root_actions.push(act);
        heur_priors.push(p);
        is_guaranteed_lethal_act.push(c.lethal_guaranteed);
    }

    // Add smart discard candidates + neural pointer-beam discard candidates
    let has_23 = root.jokers.iter().any(|j| j.id == 23);
    let austerity_ok = !has_23 || root.discards_remaining > 3 || root.hands_remaining == 1;
    let urgent_need_discard = !has_guaranteed_lethal
        && root.discards_remaining > 0
        && !root.deck_cards.is_empty()
        && austerity_ok
        && (root.hands_remaining == 1 || best_play_exp < per_hand_pace * 1.15 || best_play_is_hc);

    if root.discards_remaining > 0 && !root.deck_cards.is_empty() {
        let mut d_masks = generate_smart_discard_masks(root, 5);
        if let Some(h) = hints {
            for &(dm, _) in &h.extra_discard_masks {
                if dm != 0
                    && !d_masks.contains(&dm)
                    && !root.hand_cards.is_empty()
                    && (dm >> root.hand_cards.len()) == 0
                {
                    d_masks.push(dm);
                }
            }
        }
        let d_base = if urgent_need_discard { 0.42 } else { 0.14 };
        for (i, dm) in d_masks.into_iter().take(8).enumerate() {
            let act = Action::Discard(dm);
            if !root_actions.contains(&act) {
                root_actions.push(act);
                heur_priors.push(d_base / ((i + 1) as f64));
                is_guaranteed_lethal_act.push(false);
            }
        }
    }

    // Add beneficial Wax Seal uses
    if let Some(wax_act) = choose_wax_seal_use(root) {
        if !root_actions.contains(&wax_act) {
            root_actions.push(wax_act);
            heur_priors.push(0.28);
            is_guaranteed_lethal_act.push(false);
        }
    }
    // Also consider Data Leak (#4) directly if held
    for (slot, &wid) in root.consumables.iter().enumerate() {
        if wid == 4 {
            let act = Action::UseWaxSeal {
                slot: slot as u8,
                target_mask: 0,
            };
            if !root_actions.contains(&act) {
                root_actions.push(act);
                heur_priors.push(0.22);
                is_guaranteed_lethal_act.push(false);
            }
        }
    }

    // Add any extra valid neural actions before normalizing BOTH distributions cleanly!
    if let Some(h) = hints {
        for &(na, np) in &h.action_priors {
            if np <= 1e-4 {
                continue;
            }
            if !root_actions.contains(&na) {
                // On R1..R23 without lethal, don't inject weak single-card holdback plays that weren't kept
                if !is_final_round && !has_guaranteed_lethal {
                    if let Action::Play(mask) = na {
                        let c_exp = cands
                            .iter()
                            .find(|c| c.eval.hand_mask == mask)
                            .map_or(0.0, |c| c.eval.expected_score);
                        if c_exp < best_play_exp * 0.25 && best_play_exp > 0.0 {
                            continue;
                        }
                    }
                }
                let mut probe = root.clone();
                if probe.step(na).valid {
                    let gl = match na {
                        Action::Play(mask) => cands
                            .iter()
                            .find(|c| c.eval.hand_mask == mask)
                            .map_or(false, |c| c.lethal_guaranteed),
                        _ => false,
                    };
                    root_actions.push(na);
                    heur_priors.push(0.02);
                    is_guaranteed_lethal_act.push(gl);
                }
            }
        }
    }

    // Normalize heuristic priors FIRST
    let h_sum: f64 = heur_priors.iter().sum::<f64>().max(1e-9);
    for p in &mut heur_priors {
        *p /= h_sum;
    }

    // Build normalized neural prior distribution over the SAME `root_actions` and blend cleanly!
    let mut root_priors = heur_priors.clone();
    if let Some(h) = hints {
        let mut nn_priors = vec![0.0f64; root_actions.len()];
        for &(na, np) in &h.action_priors {
            if let Some(pos) = root_actions.iter().position(|&a| a == na) {
                nn_priors[pos] = nn_priors[pos].max(np.max(0.0));
            }
        }
        let nn_sum: f64 = nn_priors.iter().sum();
        if nn_sum > 1e-6 {
            for p in &mut nn_priors {
                *p /= nn_sum;
            }
            // Blend 30% heuristic + 70% neural (so collapsed neural discard never blinds search!)
            for i in 0..root_actions.len() {
                root_priors[i] = 0.30 * heur_priors[i] + 0.70 * nn_priors[i];
            }
        }
    }

    // Survival Discard Exploration Floor: when we urgently need better cards and aren't lethal,
    // guarantee Discards receive at least 40% combined prior mass so SO-ISMCTS always evaluates them thoroughly!
    if urgent_need_discard {
        let disc_sum: f64 = root_actions
            .iter()
            .enumerate()
            .filter(|(_, a)| matches!(a, Action::Discard(_)))
            .map(|(i, _)| root_priors[i])
            .sum();
        if disc_sum > 1e-9 && disc_sum < 0.42 {
            let target_disc = 0.42;
            let other_sum = (1.0 - disc_sum).max(1e-9);
            let scale_d = target_disc / disc_sum;
            let scale_o = (1.0 - target_disc) / other_sum;
            for (i, a) in root_actions.iter().enumerate() {
                if matches!(a, Action::Discard(_)) {
                    root_priors[i] *= scale_d;
                } else {
                    root_priors[i] *= scale_o;
                }
            }
        }
    }

    // Final normalization
    let p_sum: f64 = root_priors.iter().sum::<f64>().max(1e-9);
    for p in &mut root_priors {
        *p /= p_sum;
    }

    let k = root_actions.len();
    let mut visits = vec![0u32; k];
    let mut sum_val = vec![0.0f64; k];
    let mut sum_win = vec![0.0f64; k];
    let mut sum_max_hand = vec![0.0f64; k];

    // Check if we can push MaxHandScore lexicographically
    let allow_max_hand = is_final_round
        || hints.and_then(|h| h.v_r24).map_or(false, |v| v >= cfg.max_hand_v_thresh);

    let root_build_val = evaluate_strategic_build_value(root);

    // 2. Run SO-ISMCTS simulations (each with fresh fair determinization!)
    let mut total_sims = 0usize;
    let budget_ms = cfg.time_budget_ms;

    while total_sims < cfg.play_sims {
        if budget_ms > 0 && total_sims >= 24 && (total_sims & 7) == 0 {
            if t_start.elapsed().as_millis() as u64 >= budget_ms {
                break;
            }
        }

        // Select root action by PUCT
        let sqrt_n = ((total_sims + 1) as f64).sqrt();
        let mut best_i = 0usize;
        let mut best_ucb = f64::NEG_INFINITY;
        for i in 0..k {
            let q = if visits[i] > 0 {
                sum_val[i] / (visits[i] as f64)
            } else {
                0.35
            };
            let u = cfg.c_puct * root_priors[i] * sqrt_n / (1.0 + visits[i] as f64);
            let score = q + u;
            if score > best_ucb {
                best_ucb = score;
                best_i = i;
            }
        }

        // Fair determinization — NEVER peeks at true deck order or seed!
        let mut sim = root.determinize_for_mcts(rng);
        let act = root_actions[best_i];
        if let Action::Play(m) = act {
            apply_optimal_joker_order_for_play(&mut sim, m);
        } else {
            apply_canonical_joker_order(&mut sim);
        }
        let info = sim.step(act);

        let (won_r, val) = if !info.valid {
            (0.0, -2.0)
        } else {
            if sim.phase == Phase::Playing {
                rollout_to_round_end(&mut sim, rng);
            }
            eval_round_leaf(root, root_build_val, &sim, allow_max_hand)
        };

        visits[best_i] += 1;
        sum_val[best_i] += val;
        sum_win[best_i] += won_r;
        sum_max_hand[best_i] += (sim.max_hand_score.max(1) as f64).ln_1p();
        total_sims += 1;
    }

    // 3. Confidence-Bounded Strict Lexicographic Selection!
    // Require minimum visits so a 1-visit lucky rollout NEVER beats a well-tested action!
    let max_vis = visits.iter().copied().max().unwrap_or(1);
    let min_vis = ((total_sims as u32) / 32).max(4).min(max_vis);

    // Step A: Find maximum Wilson LCB round-clear probability among well-visited actions
    // (Guaranteed lethal plays have exact true win_prob = 1.0 regardless of visit count!)
    let mut best_lcb = -1.0f64;
    for i in 0..k {
        if visits[i] == 0 {
            continue;
        }
        if is_guaranteed_lethal_act[i] {
            best_lcb = 1.0;
        } else if visits[i] >= min_vis {
            let lcb = wilson_lcb(sum_win[i], visits[i]);
            if lcb > best_lcb {
                best_lcb = lcb;
            }
        }
    }
    if best_lcb < 0.0 {
        // Fallback if very few sims ran
        for i in 0..k {
            if visits[i] > 0 {
                let lcb = wilson_lcb(sum_win[i], visits[i]);
                if lcb > best_lcb {
                    best_lcb = lcb;
                }
            }
        }
    }

    // Step B: Among actions in the top survival confidence band, pick highest Q-value!
    // If a guaranteed lethal exists on R1..R23, non-lethal actions must prove >=99.5% empirical win rate
    // AND >=min_vis visits to justify delaying lethal (e.g. using a beneficial Wax Seal or farming safely)!
    let lcb_floor = (best_lcb - 0.025).max(0.0);

    let mut chosen = 0usize;
    let mut best_q = f64::NEG_INFINITY;
    for i in 0..k {
        if visits[i] == 0 {
            continue;
        }
        let emp_wp = if is_guaranteed_lethal_act[i] {
            1.0
        } else {
            sum_win[i] / (visits[i] as f64)
        };
        let lcb = if is_guaranteed_lethal_act[i] {
            1.0
        } else {
            wilson_lcb(sum_win[i], visits[i])
        };

        let eligible = if !is_final_round && has_guaranteed_lethal {
            is_guaranteed_lethal_act[i] || (visits[i] >= min_vis && emp_wp >= 0.995 && lcb >= 0.94)
        } else {
            (visits[i] >= min_vis || max_vis < 4) && lcb >= lcb_floor
        };

        if eligible {
            let mut q = sum_val[i] / (visits[i] as f64) + 0.05 * root_priors[i];
            // Small stability bonus for higher LCB within the band
            q += 0.35 * (lcb - lcb_floor);
            if allow_max_hand && best_lcb >= 0.95 {
                q += 0.12 * (sum_max_hand[i] / (visits[i] as f64));
            }
            if q > best_q {
                best_q = q;
                chosen = i;
            }
        }
    }

    let action_visits: Vec<(Action, u32, f64, f64)> = (0..k)
        .filter(|&i| visits[i] > 0)
        .map(|i| {
            let wp = if is_guaranteed_lethal_act[i] {
                1.0
            } else {
                sum_win[i] / (visits[i] as f64)
            };
            (root_actions[i], visits[i], sum_val[i] / (visits[i] as f64), wp)
        })
        .collect();

    SearchResult {
        best_action: root_actions[chosen],
        win_prob_est: if is_guaranteed_lethal_act[chosen] {
            1.0
        } else if visits[chosen] > 0 {
            sum_win[chosen] / (visits[chosen] as f64)
        } else {
            0.0
        },
        value_est: best_q,
        sims_done: total_sims,
        action_visits,
    }
}

/// Evaluate a `LeaveShop` leaf state using Common Random Numbers (`trial_seeds`)
/// to anchor cleanly to next round's real `GoalPoint`, combined with the trained Neural Lexicographic Critic!
fn evaluate_shop_leave_leaf_crn(
    leaf_shop_state: &GameState,
    trial_seeds: &[u64],
    neural_val: Option<NeuralLeafValue>,
    max_hand_v_thresh: f64,
) -> (f64, f64) {
    let mut wins = 0usize;
    let mut ratio_sum = 0.0f64;
    let trials = trial_seeds.len().max(1);
    for &seed in trial_seeds {
        let mut trng = FastRng::new(seed);
        let (w, r) = simulate_next_round_clear_prob(leaf_shop_state, &mut trng, 1);
        if w > 0.5 {
            wins += 1;
        }
        ratio_sum += r;
    }
    let p_clear_next = (wins as f64) / (trials as f64);
    let avg_score_ratio = ratio_sum / (trials as f64);
    let build_val = evaluate_strategic_build_value(leaf_shop_state);

    // Strict survival anchoring to next round's GoalPoint!
    // In R1-R14, fast greedy rollout accurately catches early death cliffs (esp. Alf R4-R10);
    // in R15-R24, weight the trained Neural Critic V_R24 higher so late-game builds optimize R24 clear!
    let late_round = leaf_shop_state.current_round >= 15;
    let surv_w = if neural_val.is_some() && late_round { 70.0 } else { 120.0 };
    let survival_term = p_clear_next * surv_w + avg_score_ratio * 20.0;
    let long_term_term = match neural_val {
        Some(nv) => {
            let vr24_w = if late_round { 380.0 } else { 320.0 };
            let mut v = nv.v_r24 * vr24_w + nv.v_rounds * 70.0 + nv.v_return * 8.0 + build_val * 0.05;
            if nv.v_r24 >= max_hand_v_thresh {
                v += (nv.v_log_max - 12.0).max(0.0) * 16.0;
            }
            v
        }
        None => build_val * 0.95,
    };

    (p_clear_next, survival_term + long_term_term)
}

/// Enumerate high-value deterministic shop action sequences (Buy/Sell/DataLeak -> LeaveShop)
/// from `root` without refreshing, returning `(first_action, resulting_shop_state_before_leave)`.
fn enumerate_deterministic_shop_leaves(root: &GameState, max_leaves: usize) -> Vec<(Action, GameState)> {
    let mut leaves: Vec<(Action, GameState)> = Vec::with_capacity(max_leaves);
    // Always include immediate LeaveShop!
    leaves.push((Action::LeaveShop, root.clone()));

    if root.shop_actions_this_visit >= 22 {
        return leaves;
    }

    // Generate candidate immediate deterministic actions from `state`
    let gen_det_actions = |st: &GameState| -> Vec<Action> {
        let mut acts = Vec::with_capacity(8);
        // Use Data Leak (#4) first if held
        for (slot, &wid) in st.consumables.iter().enumerate() {
            if wid == 4 {
                acts.push(Action::UseWaxSeal {
                    slot: slot as u8,
                    target_mask: 0,
                });
            }
        }
        // Buy any legal slot 0..4
        for s in 0..4 {
            if st.can_buy_shop_slot(s) {
                acts.push(Action::BuyShop(s as u8));
            }
        }
        // Sell worst non-Fate owned Informant if slots are full OR we have an appealing Informant in shop we can't hold/afford
        let has_shop_informant = st.shop_slots.iter().any(|it| matches!(it, ShopItem::Informant { .. }));
        if has_shop_informant {
            if let Some((w_idx, _)) = st
                .jokers
                .iter()
                .enumerate()
                .filter(|(_, j)| !j.is_fate && j.edition != Edition::Fervour)
                .map(|(i, j)| (i, evaluate_informant_value(st, j, false)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            {
                acts.push(Action::SellInformant(w_idx as u8));
            }
        }
        acts
    };

    // Beam search up to depth 4 over deterministic Buy/Sell/Use sequences!
    let mut frontier: Vec<(Action, GameState, f64)> = Vec::new();
    for act in gen_det_actions(root) {
        let mut next = root.clone();
        if next.step(act).valid {
            apply_canonical_joker_order(&mut next);
            let h_score = evaluate_strategic_build_value(&next);
            leaves.push((act, next.clone()));
            frontier.push((act, next, h_score));
        }
    }

    for _depth in 1..4 {
        if leaves.len() >= max_leaves || frontier.is_empty() {
            break;
        }
        frontier.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        frontier.truncate(6);

        let mut next_frontier = Vec::new();
        for (first_act, st, _) in frontier {
            for act in gen_det_actions(&st) {
                // Avoid buy/sell oscillation
                if matches!(act, Action::SellInformant(_)) && matches!(first_act, Action::SellInformant(_)) {
                    continue;
                }
                let mut nxt = st.clone();
                if nxt.step(act).valid {
                    apply_canonical_joker_order(&mut nxt);
                    let h_score = evaluate_strategic_build_value(&nxt);
                    // Deduplicate by (money, jokers.len(), shop empty mask, consumables.len(), total_lagers)
                    let dup = leaves.iter().any(|(_, ex)| {
                        ex.money == nxt.money
                            && ex.jokers.len() == nxt.jokers.len()
                            && ex.total_lagers_drunk == nxt.total_lagers_drunk
                            && ex.consumables == nxt.consumables
                            && ex.shop_slots == nxt.shop_slots
                    });
                    if !dup && leaves.len() < max_leaves {
                        leaves.push((first_act, nxt.clone()));
                        next_frontier.push((first_act, nxt, h_score));
                    }
                }
            }
        }
        frontier = next_frontier;
    }

    leaves
}

/// Value-Guided Shop Tree Search:
/// - Deterministic Buy / Sell / UseDataLeak / LeaveShop tree
/// - Exact-probability RefreshShop chance node (sampling real shop drop tables + updating #58 Refreshing Approach!)
/// - `LeaveShop` leaf nodes anchored to next round's real `GoalPoint` via fast greedy next-round simulation rollouts
///   fused with trained Neural Lexicographic Critic (`V_R24`, `E[rounds]`, `V_return`, `E[log MaxHand]`) and Shop policy prior!
pub fn search_shop_tree(
    root: &GameState,
    cfg: SearchConfig,
    leaf_neural_vals: Option<&[NeuralLeafValue]>,
    shop_policy_priors: Option<&[f64; 20]>,
    rng: &mut FastRng,
) -> SearchResult {
    debug_assert_eq!(root.phase, Phase::Shop);
    let t_start = Instant::now();

    if root.shop_actions_this_visit >= 22 {
        return SearchResult {
            best_action: Action::LeaveShop,
            win_prob_est: 1.0,
            value_est: 0.0,
            sims_done: 1,
            action_visits: vec![(Action::LeaveShop, 1, 0.0, 1.0)],
        };
    }

    let action_prior_bonus = |act: Action| -> f64 {
        if let Some(priors) = shop_policy_priors {
            let idx = match act {
                Action::BuyShop(s) => s.min(3) as usize,
                Action::SellInformant(i) => 4 + i.min(9) as usize,
                Action::SellWaxSeal(s) => 14 + s.min(1) as usize,
                Action::UseWaxSeal { slot, .. } => 16 + slot.min(1) as usize,
                Action::RefreshShop => 18,
                _ => 19,
            };
            // Smooth log-prior regularization from the 71%+ trained Shop Policy Head!
            priors[idx].clamp(1e-4, 1.0).ln() * 6.0
        } else {
            0.0
        }
    };

    // 1. Evaluate all deterministic (no-refresh) reachable LeaveShop leaves using Common Random Numbers!
    let leaves = enumerate_deterministic_shop_leaves(root, cfg.shop_max_leaves);
    let trial_seeds: Vec<u64> = (0..cfg.shop_rollouts_per_leaf.max(1))
        .map(|_| rng.next_u64())
        .collect();

    // Aggregate best leaf value per distinct first action
    let mut action_best: Vec<(Action, f64, f64, u32)> = Vec::new(); // (act, best_val, best_p_clear, count)
    let mut sims_done = 0usize;

    for (idx, (first_act, leaf_st)) in leaves.iter().enumerate() {
        let nv = leaf_neural_vals.and_then(|arr| arr.get(idx).copied());
        let (p_clear, mut val) =
            evaluate_shop_leave_leaf_crn(leaf_st, &trial_seeds, nv, cfg.max_hand_v_thresh);
        val += action_prior_bonus(*first_act);
        sims_done += trial_seeds.len();

        if let Some(entry) = action_best.iter_mut().find(|e| e.0 == *first_act) {
            if val > entry.1 {
                entry.1 = val;
                entry.2 = p_clear;
            }
            entry.3 += 1;
        } else {
            action_best.push((*first_act, val, p_clear, 1));
        }
    }

    // Current best deterministic action & value
    action_best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let best_det_val = action_best.first().map_or(0.0, |e| e.1);
    let best_det_clear = action_best.first().map_or(0.0, |e| e.2);

    // 2. Evaluate RefreshShop Chance Node (exact shop pool probability distribution!)
    let has_refreshing = root.jokers.iter().any(|j| j.id == 58);
    let nn_refresh_prob = shop_policy_priors.map_or(0.0, |p| p[18]);
    let worth_checking_refresh = root.money >= root.refresh_cost
        && root.shop_actions_this_visit < 18
        && (has_refreshing
            || nn_refresh_prob >= 0.08
            || best_det_clear < 0.90
            || root.money - root.refresh_cost >= 25
            || root.current_round >= 18);

    if worth_checking_refresh {
        if leaf_neural_vals.is_some() {
            // When neural critic is active, anchor refresh value consistently on the SAME neural scale
            // using expected next-round survival gain from exact shop rollouts + neural refresh prior!
            let base_leave_v = action_best
                .iter()
                .find(|e| e.0 == Action::LeaveShop)
                .map_or(best_det_val, |e| e.1)
                - action_prior_bonus(Action::LeaveShop);
            let mut surv_gain_sum = 0.0f64;
            let mut build_gain_sum = 0.0f64;
            let mut refresh_clear_sum = 0.0f64;
            let mut samples_done = 0usize;
            let root_bval = evaluate_strategic_build_value(root);

            for _ in 0..cfg.shop_refresh_samples {
                if cfg.time_budget_ms > 0
                    && samples_done >= 4
                    && t_start.elapsed().as_millis() as u64 >= cfg.time_budget_ms
                {
                    break;
                }
                let mut rolled = root.determinize_for_mcts(rng);
                if !rolled.step(Action::RefreshShop).valid {
                    break;
                }
                let sub_leaves = enumerate_deterministic_shop_leaves(&rolled, 6);
                let sub_r = (cfg.shop_rollouts_per_leaf / 2).max(2).min(trial_seeds.len());
                let mut best_sc = 0.0f64;
                let mut best_sb = f64::NEG_INFINITY;
                for (_, sub_st) in &sub_leaves {
                    let (sc, _) = evaluate_shop_leave_leaf_crn(
                        sub_st,
                        &trial_seeds[..sub_r],
                        None,
                        cfg.max_hand_v_thresh,
                    );
                    let sb = evaluate_strategic_build_value(sub_st);
                    sims_done += sub_r;
                    if sc * 120.0 + sb * 0.5 > best_sc * 120.0 + best_sb * 0.5 {
                        best_sc = sc;
                        best_sb = sb;
                    }
                }
                surv_gain_sum += (best_sc - best_det_clear) * 120.0;
                build_gain_sum += (best_sb - root_bval) * 0.12;
                refresh_clear_sum += best_sc;
                samples_done += 1;
            }
            if samples_done > 0 {
                let avg_sg = surv_gain_sum / (samples_done as f64);
                let avg_bg = build_gain_sum / (samples_done as f64);
                let avg_c = refresh_clear_sum / (samples_done as f64);
                let ref_val = base_leave_v + avg_sg + avg_bg + action_prior_bonus(Action::RefreshShop);
                action_best.push((Action::RefreshShop, ref_val, avg_c, samples_done as u32));
            }
        } else {
            let mut refresh_val_sum = 0.0f64;
            let mut refresh_clear_sum = 0.0f64;
            let mut samples_done = 0usize;
            let max_samples = cfg.shop_refresh_samples;

            for _ in 0..max_samples {
                if cfg.time_budget_ms > 0
                    && samples_done >= 4
                    && t_start.elapsed().as_millis() as u64 >= cfg.time_budget_ms
                {
                    break;
                }

                let mut rolled = root.determinize_for_mcts(rng);
                if !rolled.step(Action::RefreshShop).valid {
                    break;
                }

                let sub_leaves = enumerate_deterministic_shop_leaves(&rolled, 6);
                let mut best_sub_v = f64::NEG_INFINITY;
                let mut best_sub_c = 0.0;
                let sub_r = (cfg.shop_rollouts_per_leaf / 2).max(2).min(trial_seeds.len());
                for (_, sub_st) in &sub_leaves {
                    let (sc, sv) = evaluate_shop_leave_leaf_crn(
                        sub_st,
                        &trial_seeds[..sub_r],
                        None,
                        cfg.max_hand_v_thresh,
                    );
                    sims_done += sub_r;
                    if sv > best_sub_v {
                        best_sub_v = sv;
                        best_sub_c = sc;
                    }
                }
                refresh_val_sum += best_sub_v;
                refresh_clear_sum += best_sub_c;
                samples_done += 1;
            }

            if samples_done > 0 {
                let avg_ref_v = refresh_val_sum / (samples_done as f64);
                let avg_ref_c = refresh_clear_sum / (samples_done as f64);
                let adj_ref_v = if best_det_clear < 0.85 && avg_ref_c > best_det_clear + 0.05 {
                    avg_ref_v + 8.0
                } else {
                    avg_ref_v
                };
                action_best.push((Action::RefreshShop, adj_ref_v, avg_ref_c, samples_done as u32));
            }
        }
    }

    action_best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let (best_action, best_val, best_clear, _) = action_best[0];
    let _ = best_det_val;

    let action_visits = action_best
        .into_iter()
        .map(|(a, v, c_prob, c)| (a, c, v, c_prob))
        .collect();

    SearchResult {
        best_action,
        win_prob_est: best_clear,
        value_est: best_val,
        sims_done,
        action_visits,
    }
}

/// Expose deterministic shop leaf enumeration for batched GPU Critic evaluation in Python Deep Search!
pub fn get_shop_leaves_for_critic(root: &GameState, max_leaves: usize) -> Vec<(Action, GameState)> {
    enumerate_deterministic_shop_leaves(root, max_leaves)
}

/// Run a full game using Rust SO-ISMCTS + Value-Guided Shop Tree Search!
pub fn play_full_game_search(
    character: Character,
    tier: crate::types::Tier,
    seed: u64,
    cfg: SearchConfig,
) -> GameState {
    let mut state = GameState::new(character, tier, seed);
    let mut rng = FastRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A_A5A5);
    let mut steps = 0usize;

    while matches!(state.phase, Phase::Playing | Phase::Shop) && steps < 3000 {
        apply_canonical_joker_order(&mut state);
        let res = match state.phase {
            Phase::Playing => search_in_round_so_ismcts(&state, cfg, None, &mut rng),
            Phase::Shop => search_shop_tree(&state, cfg, None, None, &mut rng),
            _ => break,
        };
        if let Action::Play(m) = res.best_action {
            apply_optimal_joker_order_for_play(&mut state, m);
        }
        let info = state.step(res.best_action);
        if !info.valid {
            if state.phase == Phase::Shop {
                state.step(Action::LeaveShop);
            } else {
                state.step(Action::Play(1));
            }
        }
        steps += 1;
    }

    state
}
