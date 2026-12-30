use crate::hand::{recognize_hand, RuleFlags};
use crate::scoring::{eval_expected_score_only, evaluate_play_analytical, PlayEvaluation, ZoneStats};
use crate::state::GameState;
use crate::types::{Card, Edition, HandType, Informant, Suit};

pub const MAX_PARETO_CANDIDATES: usize = 48;

/// Classify an Informant's ordering role for symmetry pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum JokerRole {
    /// No order-sensitive Mult interaction (chips-only / external / econ / retrigger, without Cunning/Delight).
    Neutral = 0,
    /// PerCard +Mult (#1-#4, #33, #45) without Delight: belongs left of #35 Coronation and left of ×Mult.
    PerCardAdd = 1,
    /// #57 Horned Crown (CardModify High Card insignia adder).
    Horned = 2,
    /// #50 Ouroboros Crown (CardModify count -> PerJoker +discards): belongs left of #47, #24, #36.
    Ouroboros = 3,
    /// #47 Devouring Crown (CardModify strip -> PerJoker ×Mult).
    Devouring = 4,
    /// #35 Coronation (PerCard ×2 on K/Q).
    Coronation = 5,
    /// Pure PerJoker +Mult (or Cunning on non-×Mult) without Delight.
    PureAdd = 6,
    /// Dual: PerJoker +Mult AND Delight edition (×1.5). Order among themselves matters!
    AddAndDelight = 7,
    /// Dual: PerJoker ×Mult AND Cunning edition (+10). Order among themselves matters!
    MulAndCunning = 8,
    /// Pure PerJoker ×Mult (or Delight on non-+Mult) without Cunning.
    PureMul = 9,
}

fn is_per_joker_add_mult(id: u8) -> bool {
    matches!(
        id,
        5 | 6 | 7 | 8 | 9 | 36 | 40 | 51 | 54 | 56 | 62 | 63 | 67 | 71 | 72
    )
}

fn is_per_joker_mul_mult(id: u8) -> bool {
    matches!(id, 16 | 19 | 23 | 30 | 38 | 42 | 44 | 47 | 55 | 58 | 66 | 68 | 69)
}

fn is_per_card_add_mult(id: u8) -> bool {
    matches!(id, 1 | 2 | 3 | 4 | 33 | 45)
}

fn classify_joker(j: &Informant) -> JokerRole {
    match j.id {
        57 => return JokerRole::Horned,
        50 => return JokerRole::Ouroboros,
        47 => return JokerRole::Devouring,
        35 => return JokerRole::Coronation,
        _ => {}
    }

    let adds = is_per_joker_add_mult(j.id) || j.edition == Edition::Cunning;
    let muls = is_per_joker_mul_mult(j.id) || j.edition == Edition::Delight;

    if adds && muls {
        if j.edition == Edition::Delight {
            JokerRole::AddAndDelight
        } else {
            JokerRole::MulAndCunning
        }
    } else if muls {
        JokerRole::PureMul
    } else if is_per_card_add_mult(j.id) {
        JokerRole::PerCardAdd
    } else if adds {
        JokerRole::PureAdd
    } else {
        JokerRole::Neutral
    }
}

/// Static canonical optimal ordering of Informants (independent of a specific hand).
/// Guarantees:
/// - `#50 Ouroboros` is left of `#47 Devouring`, `#24 Frugality`, `#36 Cornered Crown`.
/// - `PerCard +Mult` (`#1-#4, #33, #45`) is left of `#35 Coronation`.
/// - `#57 Horned` is placed left of `#47 Devouring` by default (feeding permanent scaling; exact play solver checks both!).
/// - All `+Mult` / `Cunning` are left of all `×Mult` / `Delight`.
/// - `AddAndDelight` sorted descending by static `+Mult`; `MulAndCunning` sorted ascending by static `×Mult`.
pub fn canonical_joker_order(jokers: &[Informant]) -> Vec<Informant> {
    if jokers.len() <= 1 {
        return jokers.to_vec();
    }

    // Group into symmetry-pruned canonical slots:
    // Order: [Neutral(not #24)] -> [PerCardAdd] -> [Horned] -> [Ouroboros] -> [Coronation]
    //        -> [PureAdd (incl #24? #24 is chips-only, put after Ouroboros)] -> [AddAndDelight desc]
    //        -> [MulAndCunning asc] -> [Devouring] -> [PureMul]
    let mut indexed: Vec<(usize, Informant)> = jokers.iter().copied().enumerate().collect();

    let bucket = |j: &Informant| -> (u8, i32) {
        let role = classify_joker(j);
        match role {
            JokerRole::Neutral => {
                if j.id == 24 {
                    (5, j.id as i32) // #24 Frugality strictly right of #50 Ouroboros
                } else {
                    (0, j.id as i32)
                }
            }
            JokerRole::PerCardAdd => (1, j.id as i32),
            JokerRole::Horned => (2, j.id as i32),
            JokerRole::Ouroboros => (3, j.id as i32),
            JokerRole::Coronation => {
                // If Coronation has Cunning, place with PureAdd; if Delight, place with PureMul; else after PerCardAdd
                match j.edition {
                    Edition::Delight => (9, j.id as i32),
                    _ => (4, j.id as i32),
                }
            }
            JokerRole::PureAdd => (6, j.id as i32),
            JokerRole::AddAndDelight => {
                // Larger +Mult goes further left
                let approx_add = j.mult + match j.id {
                    67 => 60,
                    51 => 20,
                    36 | 63 => 15,
                    6 | 8 => 12,
                    7 | 9 | 71 => 10,
                    5 => 8,
                    _ => 6,
                };
                (7, -approx_add)
            }
            JokerRole::MulAndCunning => {
                // Larger ×Mult goes further right -> sort ascending by approx mul
                let approx_mul = (j.effective_mult_mul() * 100.0) as i32
                    + match j.id {
                        30 | 42 => 300,
                        19 => 200,
                        44 | 69 => 150,
                        _ => 0,
                    };
                (8, approx_mul)
            }
            JokerRole::Devouring => {
                // Devouring is ×Mult in PerJoker AND CardModify strip; place after Ouroboros and PureAdd!
                if j.edition == Edition::Cunning {
                    (8, (j.mult_mul * 100.0) as i32)
                } else {
                    (9, j.id as i32)
                }
            }
            JokerRole::PureMul => (10, j.id as i32),
        }
    };

    indexed.sort_by_key(|(_, j)| bucket(j));
    indexed.into_iter().map(|(_, j)| j).collect()
}

/// Exact hand-specific Informant ordering solver (symmetry-pruned, microsecond-fast).
/// Starts from the canonical optimal ordering and verifies all non-equivalent permutations
/// of dual-effect / CardModify informants (`#57` vs `#47`, `AddAndDelight`, `MulAndCunning`)
/// directly on the 9-phase scoring pipeline.
#[allow(clippy::too_many_arguments)]
pub fn solve_optimal_joker_order_for_play(
    played: &[Card],
    held: &[Card],
    jokers: &[Informant],
    hand_levels: &[u16; 9],
    hands_remaining: i32,
    discards_remaining: i32,
    zone_stats: ZoneStats,
) -> Vec<Informant> {
    if jokers.len() <= 1 {
        return jokers.to_vec();
    }

    let base = canonical_joker_order(jokers);

    // Check if there are any non-trivial ordering choices that could differ from `base`:
    // 1. Both #57 Horned and #47 Devouring are present AND primary hand is High Card.
    // 2. Two or more AddAndDelight or MulAndCunning jokers exist.
    let has_57 = base.iter().any(|j| j.id == 57);
    let has_47 = base.iter().any(|j| j.id == 47);
    let dual_count = base
        .iter()
        .filter(|j| matches!(classify_joker(j), JokerRole::AddAndDelight | JokerRole::MulAndCunning))
        .count();

    if !(has_57 && has_47) && dual_count < 2 {
        return base;
    }

    let rules = RuleFlags::from_jokers(&base);
    let rec = recognize_hand(played, rules);

    let mut best_order = base.clone();
    let mut best_score = eval_expected_score_only(
        played,
        held,
        &best_order,
        hand_levels,
        hands_remaining,
        discards_remaining,
        zone_stats,
        rec,
        rules,
    );

    // Candidate 1: swap relative order of #57 and #47 (put #57 AFTER #47) if High Card
    if has_57 && has_47 && rec.primary_hand == HandType::HighCard {
        let mut alt = base.clone();
        if let (Some(p57), Some(p47)) = (
            alt.iter().position(|j| j.id == 57),
            alt.iter().position(|j| j.id == 47),
        ) {
            if p57 < p47 {
                let j57 = alt.remove(p57);
                let new_p47 = alt.iter().position(|j| j.id == 47).unwrap();
                alt.insert(new_p47 + 1, j57);
                let s = eval_expected_score_only(
                    played,
                    held,
                    &alt,
                    hand_levels,
                    hands_remaining,
                    discards_remaining,
                    zone_stats,
                    rec,
                    rules,
                );
                // Only prefer #47 before #57 if it strictly improves immediate score meaningfully
                if s > best_score + 1e-6 {
                    best_score = s;
                    best_order = alt;
                }
            }
        }
    }

    // Candidate 2: permute dual-effect jokers (typically at most 2-4 jokers -> <= 24 permutations)
    if dual_count >= 2 && dual_count <= 4 {
        let dual_positions: Vec<usize> = best_order
            .iter()
            .enumerate()
            .filter(|(_, j)| {
                matches!(
                    classify_joker(j),
                    JokerRole::AddAndDelight | JokerRole::MulAndCunning
                )
            })
            .map(|(i, _)| i)
            .collect();
        let dual_items: Vec<Informant> = dual_positions.iter().map(|&i| best_order[i]).collect();

        let mut idxs: Vec<usize> = (0..dual_items.len()).collect();
        let mut cand = best_order.clone();
        // Heap's / next_permutation loop
        loop {
            for (&pos, &di) in dual_positions.iter().zip(idxs.iter()) {
                cand[pos] = dual_items[di];
            }
            let s = eval_expected_score_only(
                played,
                held,
                &cand,
                hand_levels,
                hands_remaining,
                discards_remaining,
                zone_stats,
                rec,
                rules,
            );
            if s > best_score + 1e-6 {
                best_score = s;
                best_order = cand.clone();
            }
            if !next_permutation(&mut idxs) {
                break;
            }
        }
    }

    best_order
}

fn next_permutation(arr: &mut [usize]) -> bool {
    let n = arr.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while arr[i] >= arr[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while arr[j] <= arr[i] {
        j -= 1;
    }
    arr.swap(i, j);
    arr[i + 1..].reverse();
    true
}

/// Apply canonical optimal Informant ordering directly to a `GameState`.
pub fn apply_canonical_joker_order(state: &mut GameState) {
    if state.jokers.len() > 1 {
        state.jokers = canonical_joker_order(&state.jokers);
    }
}

/// Apply hand-specific optimal Informant ordering to `state` right before executing `Play(mask)`.
pub fn apply_optimal_joker_order_for_play(state: &mut GameState, hand_mask: u16) {
    if state.jokers.len() <= 1 {
        return;
    }
    let mut played = [Card::new(0, Suit::Rose, 1); 5];
    let mut held = [Card::new(0, Suit::Rose, 1); 16];
    let mut pn = 0usize;
    let mut hn = 0usize;
    for (i, &c) in state.hand_cards.iter().enumerate() {
        if (hand_mask & (1 << i)) != 0 {
            if pn < 5 {
                played[pn] = c;
                pn += 1;
            }
        } else if hn < 16 {
            held[hn] = c;
            hn += 1;
        }
    }
    if pn == 0 {
        return;
    }
    let zs = state.zone_stats();
    state.jokers = solve_optimal_joker_order_for_play(
        &played[..pn],
        &held[..hn],
        &state.jokers,
        &state.hand_levels,
        state.hands_remaining,
        state.discards_remaining,
        zs,
    );
}

/// Rich candidate structure returned by the Rust Pareto Play Generator.
#[derive(Clone, Copy, Debug)]
pub struct PlayCandidate {
    pub eval: PlayEvaluation,
    pub cards_played: u8,
    pub lethal_guaranteed: bool,
    pub lethal_expected: bool,
    /// Effective money value (immediate expected money + Bind bonus if lethal).
    pub effective_money: f64,
}

/// Enumerate all valid 1..=5 card subsets from `state.hand_cards` and extract up to `max_k`
/// Pareto-optimal candidates covering score, safety, ceiling, growth, economy, low-break, and cycling.
pub fn generate_pareto_play_candidates(state: &GameState, max_k: usize) -> Vec<PlayCandidate> {
    let n = state.hand_cards.len();
    if n == 0 || state.hands_remaining <= 0 {
        return Vec::new();
    }

    let ordered_jokers = canonical_joker_order(&state.jokers);
    let zone_stats = state.zone_stats();
    let remaining_needed = (state.target_score - state.total_score).max(0);

    // Enumerate all 1..=5 card masks
    let mut all: Vec<PlayCandidate> = Vec::with_capacity(if n <= 8 { 220 } else { 650 });

    let max_r = n.min(5);
    let mut comb = [0usize; 5];
    for r in 1..=max_r {
        for i in 0..r {
            comb[i] = i;
        }
        loop {
            let mut mask = 0u16;
            for &idx in &comb[..r] {
                mask |= 1u16 << idx;
            }
            let eval = evaluate_play_analytical(
                &state.hand_cards,
                mask,
                &ordered_jokers,
                &state.hand_levels,
                state.hands_remaining,
                state.discards_remaining,
                zone_stats,
            );
            let lethal_guaranteed = eval.min_score >= remaining_needed;
            let lethal_expected = (eval.expected_score.floor() as i64) >= remaining_needed;
            let bind_bonus = if lethal_expected {
                3.0 * (eval.held_bind_count as f64)
            } else {
                0.0
            };
            all.push(PlayCandidate {
                eval,
                cards_played: r as u8,
                lethal_guaranteed,
                lethal_expected,
                effective_money: eval.expected_money + bind_bonus,
            });

            // Next combination
            let mut k = r;
            while k > 0 {
                k -= 1;
                if comb[k] != n - r + k {
                    comb[k] += 1;
                    for j in (k + 1)..r {
                        comb[j] = comb[j - 1] + 1;
                    }
                    break;
                }
                if k == 0 {
                    k = usize::MAX;
                    break;
                }
            }
            if k == usize::MAX {
                break;
            }
        }
    }

    if all.len() <= max_k {
        all.sort_by(|a, b| {
            b.eval
                .expected_score
                .partial_cmp(&a.eval.expected_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        return all;
    }

    // Collect diverse Pareto-optimal indices without duplicates
    let mut selected = vec![false; all.len()];
    let mut picked: Vec<PlayCandidate> = Vec::with_capacity(max_k);

    let mut add_top = |indices: Vec<usize>, limit: usize| {
        let mut added = 0;
        for idx in indices {
            if picked.len() >= max_k || added >= limit {
                break;
            }
            if !selected[idx] {
                selected[idx] = true;
                picked.push(all[idx]);
                added += 1;
            }
        }
    };

    // 1. Top expected score
    let mut by_exp: Vec<usize> = (0..all.len()).collect();
    by_exp.sort_by(|&a, &b| {
        all[b]
            .eval
            .expected_score
            .partial_cmp(&all[a].eval.expected_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    add_top(by_exp.clone(), 12);

    // 2. Top guaranteed lethal plays (preferring low breaks, high money+growth, high score)
    let mut lethal_safe: Vec<usize> = (0..all.len()).filter(|&i| all[i].lethal_guaranteed).collect();
    lethal_safe.sort_by(|&a, &b| {
        let sa = all[a].effective_money * 4.0 + all[a].eval.permanent_growth * 3.0
            - all[a].eval.expected_breaks * 15.0
            + (all[a].eval.expected_score.ln_1p() * 0.5);
        let sb = all[b].effective_money * 4.0 + all[b].eval.permanent_growth * 3.0
            - all[b].eval.expected_breaks * 15.0
            + (all[b].eval.expected_score.ln_1p() * 0.5);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    add_top(lethal_safe, 6);

    // 3. Top min_score (safe floor)
    let mut by_min: Vec<usize> = (0..all.len()).collect();
    by_min.sort_by(|&a, &b| all[b].eval.min_score.cmp(&all[a].eval.min_score));
    add_top(by_min, 5);

    // 4. Top max_score (high ceiling / MaxHandScore)
    let mut by_max: Vec<usize> = (0..all.len()).collect();
    by_max.sort_by(|&a, &b| all[b].eval.max_score.cmp(&all[a].eval.max_score));
    add_top(by_max, 4);

    // 5. Top permanent growth (scaling jokers)
    let mut by_growth: Vec<usize> = (0..all.len())
        .filter(|&i| all[i].eval.permanent_growth > 0.0)
        .collect();
    by_growth.sort_by(|&a, &b| {
        let sa = all[a].eval.permanent_growth * 1000.0 + all[a].eval.expected_score.ln_1p();
        let sb = all[b].eval.permanent_growth * 1000.0 + all[b].eval.expected_score.ln_1p();
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    add_top(by_growth, 6);

    // 6. Top economy / Bind-preserving
    let mut by_money: Vec<usize> = (0..all.len())
        .filter(|&i| all[i].effective_money > 0.0)
        .collect();
    by_money.sort_by(|&a, &b| {
        let sa = all[a].effective_money * 1000.0 + all[a].eval.expected_score.ln_1p();
        let sb = all[b].effective_money * 1000.0 + all[b].eval.expected_score.ln_1p();
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    add_top(by_money, 5);

    // 7. Top zero-break high-score plays (preserving Sacrifice cards)
    let mut by_safe_glass: Vec<usize> = (0..all.len())
        .filter(|&i| all[i].eval.expected_breaks == 0.0)
        .collect();
    by_safe_glass.sort_by(|&a, &b| {
        all[b]
            .eval
            .expected_score
            .partial_cmp(&all[a].eval.expected_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    add_top(by_safe_glass, 4);

    // 8. Top 5-card cycle plays (digging deck while scoring)
    let mut by_cycle: Vec<usize> = (0..all.len())
        .filter(|&i| all[i].cards_played == 5)
        .collect();
    by_cycle.sort_by(|&a, &b| {
        all[b]
            .eval
            .expected_score
            .partial_cmp(&all[a].eval.expected_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    add_top(by_cycle, 4);

    // 8b. Non-lethal holdback / deck-digging plays (preserve K/Q, Lurk, Sacrifice, Delight while cycling junk!)
    // Essential for sculpting monster R24 hands without accidentally killing the round early.
    if state.hands_remaining > 1 && remaining_needed > 0 {
        let mut holdbacks: Vec<(f64, usize)> = Vec::new();
        for (idx, c) in all.iter().enumerate() {
            if c.eval.max_score < remaining_needed && c.eval.expected_breaks == 0.0 {
                // Score how well this non-lethal play preserves key exponential cards in hand while cycling junk
                let m = c.eval.hand_mask;
                let mut junk_cycled = 0.0f64;
                for (hi, &card) in state.hand_cards.iter().enumerate() {
                    let played_card = (m & (1u16 << hi)) != 0;
                    let keep_val = if card.insignia == crate::types::Insignia::Lurk {
                        10.0
                    } else if card.insignia == crate::types::Insignia::Sacrifice
                        || card.edition == crate::types::Edition::Delight
                    {
                        12.0
                    } else if card.rank == 12 || card.rank == 13 {
                        8.0
                    } else if card.insignia != crate::types::Insignia::None
                        || card.edition != crate::types::Edition::None
                    {
                        4.0
                    } else {
                        0.0
                    };
                    if played_card {
                        junk_cycled += 3.0 - keep_val;
                    }
                }
                holdbacks.push((junk_cycled, idx));
            }
        }
        holdbacks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let hb_idxs: Vec<usize> = holdbacks.into_iter().map(|(_, i)| i).collect();
        add_top(hb_idxs, 3);
    }

    // 9. Best representative of each distinct primary_hand type present
    drop(add_top);
    for &ht in &HandType::ALL {
        if picked.len() >= max_k {
            break;
        }
        if let Some(&best_ht) = by_exp
            .iter()
            .find(|&&i| all[i].eval.primary_hand == ht && !selected[i])
        {
            selected[best_ht] = true;
            picked.push(all[best_ht]);
        }
    }

    // 10. Fill remaining slots by expected score
    for idx in by_exp {
        if picked.len() >= max_k {
            break;
        }
        if !selected[idx] {
            selected[idx] = true;
            picked.push(all[idx]);
        }
    }

    // Final sort: expected score descending (canonical index 0 is highest expected score!)
    picked.sort_by(|a, b| {
        b.eval
            .expected_score
            .partial_cmp(&a.eval.expected_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    picked
}
