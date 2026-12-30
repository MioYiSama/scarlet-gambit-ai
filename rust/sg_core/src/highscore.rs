//! Exponential High-Score Hunter Teacher (PerCard Retrigger + Sacrifice/Delight + PerHeld Lurk).
//!
//! Designed strictly under fair information boundaries (unordered `DeckCards` counts only,
//! zero deck-order peeking) to break out of the PerJoker ~80M local optimum and reach
//! 10^8 (100M) - 10^13+ (10T+) single-hand scores via:
//! 1. `#35 Coronation` (K/Q x2) + `#34 Encore` (Face retrigger) + `#15 Radiatio` / Full House KKKQQ
//!    (or `#26/#27` + `#31 Ensemble` + `#34 Encore` triple-trigger on Lorin/number builds)
//! 2. Surgical Wax Seal deck-fixing: stacking `#11 Offering (Sacrifice x2)` + `#15 Ingratiation (Delight x1.5)`
//!    onto the EXACT SAME K/Q cards (holding seals until target cards are in hand!), applying `#10 Lurk (x1.5)`
//!    exclusively to low-rank non-played cards, and aggressively thinning junk with `#18 Decay`
//! 3. Hand-size expansion (`#48 The Privileged`, `#70 Miser`) + Fervour (Negative) joker stacking
//! 4. Pre-R24 Sacrifice preservation + R24 Nuclear Finale sculpting (non-lethal junk-cycle holdbacks
//!    to assemble 5 K/Q + full Lurk held cards + `#42 Final Throes` x3 on the final hand).

use crate::rng::FastRng;
use crate::solver::{generate_pareto_play_candidates, PlayCandidate};
use crate::state::GameState;
use crate::types::{Action, Card, Character, Edition, HandType, Informant, Insignia, Phase, ShopItem};

#[derive(Clone, Copy, Debug, Default)]
struct ExpDeckStats {
    total_active: i32,
    kq_total: i32,
    kq_sac: i32,
    kq_delight: i32,
    kq_both: i32,
    lurk_total: i32,
    sac_total: i32,
    delight_total: i32,
    bind_total: i32,
}

fn compute_exp_deck_stats(state: &GameState) -> ExpDeckStats {
    let mut s = ExpDeckStats::default();
    for c in state
        .deck_cards
        .iter()
        .chain(&state.hand_cards)
        .chain(&state.played_cards)
        .chain(&state.discard_pile)
    {
        s.total_active += 1;
        let is_kq = !c.is_chaos() && (c.rank == 12 || c.rank == 13);
        let is_sac = c.insignia == Insignia::Sacrifice;
        let is_del = c.edition == Edition::Delight;
        if is_kq {
            s.kq_total += 1;
            if is_sac {
                s.kq_sac += 1;
            }
            if is_del {
                s.kq_delight += 1;
            }
            if is_sac && is_del {
                s.kq_both += 1;
            }
        }
        if c.insignia == Insignia::Lurk {
            s.lurk_total += 1;
        }
        if is_sac {
            s.sac_total += 1;
        }
        if is_del {
            s.delight_total += 1;
        }
        if c.insignia == Insignia::Bind {
            s.bind_total += 1;
        }
    }
    s
}

/// Target scoring cards for stacking Sacrifice + Delight:
/// - Non-Lorin: K (13) and Q (12) (for #35 Coronation + #34 Encore -> up to x6 per trigger!)
/// - Lorin (no J/Q/K): Aces (1) and 9/7/5 or 10/8 (for #26/#27 + #31 Ensemble + #34 Encore -> 3 triggers!)
#[inline]
fn is_primary_scoring_target(state: &GameState, c: Card) -> bool {
    if c.is_chaos() {
        return false;
    }
    if state.character == Character::Lorin {
        // Lorin has 1..=10; focus on Odd high cards (A, 9, 7) if #26 or default, else Even (10, 8) if #27
        let has_27 = state.jokers.iter().any(|j| j.id == 27);
        let has_26 = state.jokers.iter().any(|j| j.id == 26);
        if has_27 && !has_26 {
            c.rank == 10 || c.rank == 8
        } else {
            c.rank == 1 || c.rank == 9
        }
    } else {
        c.rank == 12 || c.rank == 13
    }
}

/// High-Score valuation of an Informant (owned or offered in shop).
/// Explicitly rewards exponential PerCard/PerHeld engines and avoids locking Fate slots with fillers!
pub fn eval_highscore_informant(state: &GameState, j: &Informant, is_in_shop: bool) -> f64 {
    let round = state.current_round as f64;
    let rounds_left = (state.tier_def().total_rounds as f64 - round).max(1.0);
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);
    let ds = compute_exp_deck_stats(state);
    let zs = state.zone_stats();
    let is_lorin = state.character == Character::Lorin;
    let is_argos = state.character == Character::Argos;

    let mut v: f64 = match j.id {
        // ===== TIER 0: EXPONENTIAL PER-CARD & PER-HELD MULTIPLIERS =====
        35 => {
            // Coronation: K & Q score x2! THE #1 exponential multiplier in the game!
            if is_lorin {
                1.0
            } else {
                230.0 + if has(34) { 80.0 } else { 0.0 } + (ds.kq_sac as f64) * 12.0 + (ds.kq_delight as f64) * 10.0
            }
        }
        34 => {
            // Encore: Retrigger all face cards +1! Doubles every Coronation/Sacrifice/Delight exponent!
            if is_lorin {
                if has(31) { 185.0 } else { 55.0 }
            } else {
                165.0 + if has(35) { 120.0 } else { 0.0 } + (ds.kq_sac as f64) * 15.0 + (ds.kq_delight as f64) * 12.0
            }
        }
        26 => {
            // Odd Supremacy: retrigger A,3,5,7,9
            if is_lorin {
                155.0 + if has(31) || has(34) { 75.0 } else { 0.0 } + (ds.sac_total as f64) * 10.0
            } else if has(35) {
                20.0 // Doesn't retrigger K/Q
            } else {
                75.0 + if has(31) && has(34) { 80.0 } else { 0.0 }
            }
        }
        27 => {
            // Even Supremacy: retrigger 2,4,6,8,10
            if is_lorin {
                145.0 + if has(31) || has(34) { 70.0 } else { 0.0 }
            } else if has(35) {
                18.0
            } else {
                65.0 + if has(31) && has(34) { 75.0 } else { 0.0 }
            }
        }
        31 => {
            // Ensemble: all cards are face cards! Enables #34 Encore + #26/#27 TRIPLE-TRIGGER on number cards!
            if is_lorin {
                125.0 + if has(34) || has(26) || has(27) { 85.0 } else { 0.0 }
            } else if has(35) {
                25.0
            } else {
                45.0 + if (has(26) || has(27)) && has(34) { 110.0 } else { 0.0 }
            }
        }
        15 => {
            // Radiatio: ALL 5 played cards score! Lets ANY 5 K/Q (even Pair/TwoPair/4K+1) trigger Coronation+Encore x10!
            if has(35) || has(34) || ds.kq_sac >= 2 || ds.sac_total >= 3 {
                135.0
            } else if round >= 12.0 {
                70.0
            } else {
                30.0
            }
        }
        70 => {
            // Miser: +2 HandLimit, -1 Play! Huge for drawing 5 K/Q + holding +2 extra Lurk (x2.25)!
            if state.character == Character::Alf && round < 14.0 {
                15.0 // Alf only has 3 plays
            } else if ds.lurk_total >= 3 || has(35) || round >= 14.0 {
                120.0 + (ds.lurk_total as f64) * 8.0
            } else {
                45.0
            }
        }
        48 => {
            // The Privileged: +1 HandLimit! Strictly good for Lurk & K/Q draw!
            68.0 + (ds.lurk_total as f64) * 7.0 + if has(35) { 28.0 } else { 0.0 }
        }

        // ===== TIER 1: ELITE PER-JOKER xMULT SCALERS =====
        58 => {
            // Refreshing Approach: +20c & +0.1x per shop refresh! Insane with rich economy!
            let base = 95.0 + (j.counter as f64) * 5.5 + rounds_left * 4.5;
            base.min(205.0)
        }
        23 => {
            // Austerity: +0.3x per round ending with >=3 discards
            let base = 85.0 + (j.mult_mul - 1.0) * 32.0 + rounds_left * 3.0;
            base.min(185.0)
        }
        42 => {
            // Final Throes: x3 on final play! Guaranteed x3 on our R24 nuclear bomb!
            130.0 + if round >= 14.0 { 25.0 } else { 0.0 }
        }
        55 => {
            // Double Dealer: +0.1x per OTK round
            72.0 + (j.mult_mul - 1.0) * 30.0 + rounds_left * 1.8
        }
        66 => {
            // Spy: +0.3x per face destroyed (good when NOT relying on K/Q, or destroying J's!)
            if is_lorin && !has(31) {
                5.0
            } else {
                75.0 + (j.mult_mul - 1.0) * 34.0 + rounds_left * 1.5
            }
        }
        44 => {
            // The Lurker: 1 + 0.15 * floor(insignia/2)
            65.0 + (zs.insignia_count as f64) * 3.8 + rounds_left * 1.2
        }
        69 => {
            // Collector: 1 + 0.3 * distinct insignias
            75.0 + (zs.distinct_insignia_count() as f64) * 11.0
        }
        68 => {
            // Speculator: +0.2x per lucky trigger
            55.0 + (j.mult_mul - 1.0) * 32.0 + (zs.insignia_type_counts[Insignia::OpportuneChance as usize] as f64) * 9.0
        }
        38 => {
            // The Benevolent: +0.2x per card added
            30.0 + (j.counter as f64) * 15.0 + if has(39) { 55.0 } else { 0.0 }
        }
        47 => {
            // Devouring Crown: WARNING — strips Sacrifice from our K/Q cards! Avoid if we have Sacrifice cards!
            if ds.sac_total >= 1 || has(35) {
                2.0
            } else {
                45.0 + (j.mult_mul - 1.0) * 28.0 + if has(57) { 45.0 } else { 0.0 }
            }
        }
        19 => {
            // Family Ties: x2 Flush
            if state.character == Character::Gratia || has(20) {
                92.0
            } else {
                50.0
            }
        }
        30 => {
            // Straight & Narrow: x3 Straight
            if has(29) || has(18) { 95.0 } else { 42.0 }
        }

        // ===== TIER 1.5: ECONOMY (FUELS REROLLS & WAX SEALS!) =====
        17 => {
            // Silverium Insight: +$4/round -> huge reroll engine in R1..R18!
            if round <= 14.0 { 112.0 } else if round <= 19.0 { 72.0 } else { 15.0 }
        }
        43 => {
            // Prof. Quaffer: +$1/lager/round
            if round <= 14.0 { 68.0 + (state.total_lagers_drunk as f64) * 4.5 } else { 20.0 }
        }

        // ===== TIER 2: STRONG SCALING +MULT / +CHIPS (BRIDGES R1..R20 & PROVIDES BASE MULT FOR EXPONENTS!) =====
        67 => {
            // Assassin: +10 mult per card below 52! MASSIVE base mult with Decay thinning + Lorin!
            let missing = (52 - ds.total_active).max(0) as f64;
            if is_lorin {
                125.0 + missing * 1.5
            } else {
                48.0 + missing * 4.5
            }
        }
        71 => {
            // High Stability: +10 perm mult per 2 unscored
            let base = 78.0 + (j.mult as f64) * 0.45 + if round <= 12.0 { 22.0 } else { 0.0 };
            base.min(130.0)
        }
        54 => {
            // Twin Crown: +8 perm mult per Pair
            let base = 76.0 + (j.mult as f64) * 0.45 + if round <= 12.0 { 22.0 } else { 0.0 };
            base.min(128.0)
        }
        33 => {
            // Grand Debut: +6 mult per face card (scales with #34 Encore!)
            if is_lorin && !has(31) { 4.0 } else if has(34) { 88.0 } else if round <= 12.0 { 65.0 } else { 32.0 }
        }
        32 => {
            // Elite Privilege: +30 chips per face (scales with #34 Encore!)
            if is_lorin && !has(31) { 4.0 } else if has(34) { 78.0 } else if round <= 12.0 { 55.0 } else { 28.0 }
        }
        51 => {
            // Goodwill Crown: +2 mult per sum of all hand levels
            let lv_sum: i32 = state.hand_levels.iter().map(|&x| x as i32).sum();
            40.0 + (lv_sum as f64) * 1.8
        }
        59 => {
            // Higher Education: +15 chips per hand level
            let max_lv = state.hand_levels.iter().copied().max().unwrap_or(1) as f64;
            36.0 + max_lv * 5.0
        }
        46 => {
            // Wonder Crown: +31 chips per odd
            if is_lorin || has(26) { 74.0 } else if round <= 10.0 { 48.0 } else { 18.0 }
        }
        24 => {
            // Frugality: +25 chips per remaining discard (early bridge)
            if round <= 10.0 { 60.0 } else if round <= 16.0 { 38.0 } else { 18.0 }
        }
        41 => {
            // Fortune Crown: 25% hand level up!
            if round <= 14.0 { 65.0 } else { 30.0 }
        }
        49 => {
            // Fastidious: +1 discard/round (helps dig for 5 K/Q & Lurk + keeps #23 Austerity!)
            if has(23) { 82.0 } else { 42.0 }
        }
        21 => {
            // The Deal: -1 hand, +3 discards -> hurts Lurk hand size, avoid if Lurk/Coronation
            if ds.lurk_total >= 2 || has(35) { 8.0 } else if has(23) { 62.0 } else { 22.0 }
        }
        // Cheap early survival bridges (R1..R9 only — sell later!)
        1..=14 | 36 | 40 | 45 | 60 | 62 | 63 | 64 | 72 => {
            if round <= 7.0 {
                46.0
            } else if round <= 12.0 {
                26.0
            } else {
                10.0
            }
        }
        _ => 18.0,
    };

    // Edition modifiers
    match j.edition {
        Edition::None => {}
        Edition::Fear => v += 14.0,
        Edition::Cunning => v += 18.0,
        Edition::Delight => v += 58.0, // x1.5 is ALWAYS elite!
        Edition::Fervour => {
            // FREE EXTRA SLOT! Always buy!
            v += if is_in_shop { 140.0 } else { 90.0 };
        }
    }

    // Strict Fate discipline: NEVER lock a permanent slot with a non-endgame card!
    if is_in_shop && j.is_fate && j.edition != Edition::Fervour {
        let floor = if is_argos { 105.0 } else { 88.0 };
        if v < floor {
            v -= 90.0;
        }
    }

    // Ensure we don't die on R1-R8 by boosting our very first +Mult/+Chips bridge if empty-handed
    if is_in_shop && round <= 6.0 && state.jokers.len() < 2 && !j.is_fate {
        let is_early_power = matches!(j.id, 1..=14 | 24 | 32 | 33 | 36 | 40 | 45 | 46 | 54 | 63 | 67 | 71 | 72)
            || matches!(j.edition, Edition::Fear | Edition::Cunning | Edition::Delight);
        if is_early_power {
            v += 32.0;
        }
    }

    if is_in_shop {
        v -= (j.buy_price() as f64) * 0.45;
    }
    v
}

/// High-Score valuation of a Wax Seal offered in Shop.
pub fn eval_highscore_wax_shop(state: &GameState, wid: u8) -> f64 {
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);
    let ds = compute_exp_deck_stats(state);
    let has_exp_joker = has(35) || has(34) || has(26) || has(27);

    match wid {
        4 => {
            // Data Leak: instant up to +$20!
            let gain = (state.money - 4).clamp(0, 20) as f64;
            if gain >= 6.0 { 110.0 + gain * 4.0 } else { 15.0 }
        }
        15 => {
            // Ingratiation (Delight x1.5 edition — stacks with Sacrifice on the SAME card!)
            128.0 + if has_exp_joker { 45.0 } else { 0.0 } + (ds.kq_sac as f64) * 10.0
        }
        11 => {
            // Offering (Sacrifice x2 — stacks with Delight + Coronation + Encore!)
            122.0 + if has_exp_joker { 45.0 } else { 0.0 } + (ds.kq_delight as f64) * 10.0
        }
        10 => {
            // Disappearance (Lurk x1.5 while held in hand!)
            let hand_cap = (state.hand_limit().saturating_sub(5)).max(1) as i32;
            if ds.lurk_total < hand_cap + 6 {
                104.0 + if state.character == Character::Argos || has(48) || has(70) { 30.0 } else { 0.0 }
            } else {
                45.0
            }
        }
        18 => {
            // Decay (Destroy 2 cards — critical deck thinning so we reliably draw 5 K/Q + full Lurk!)
            if ds.total_active > 22 {
                108.0 + if has(67) || has(66) { 35.0 } else { 0.0 }
            } else {
                20.0
            }
        }
        12 => {
            // Chains (Bind +$3/round)
            if state.current_round <= 14 { 72.0 } else { 8.0 }
        }
        14 => 42.0, // Affectation (Cunning +10 mult)
        13 => 28.0, // Deterrence (Fear +50 chips)
        17 => if has(68) { 80.0 } else { 24.0 }, // Opportunity
        1 | 2 => if has(44) || has(69) { 48.0 } else { 20.0 },
        3 => if has(19) { 45.0 } else { 18.0 },
        5 | 6 | 7 | 8 => if state.character == Character::Gratia || has(19) { 44.0 } else { 12.0 },
        _ => 10.0,
    }
}

/// Surgical in-round Wax Seal targeting!
/// Returns `None` (HOLD THE SEAL!) if the ideal target card (e.g. K/Q for Sacrifice/Delight)
/// isn't in hand yet and we still have later turns/rounds!
pub fn highscore_wax_seal_use(state: &GameState) -> Option<Action> {
    if state.consumables.is_empty() {
        return None;
    }
    if state.phase == Phase::Shop {
        for (slot, &wid) in state.consumables.iter().enumerate() {
            if wid == 4 && (state.money >= 16 || (state.consumables.len() >= 2 && state.money >= 8)) {
                return Some(Action::UseWaxSeal {
                    slot: slot as u8,
                    target_mask: 0,
                });
            }
        }
        return None;
    }
    if state.phase != Phase::Playing || state.hand_cards.is_empty() {
        return None;
    }

    let n = state.hand_cards.len();
    let is_final_round = state.current_round >= state.tier_def().total_rounds;
    let is_last_play = is_final_round && state.hands_remaining <= 1;
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);

    for (slot, &wid) in state.consumables.iter().enumerate() {
        match wid {
            4 => {
                if state.money >= 16 || state.consumables.len() >= 2 {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 0,
                    });
                }
            }
            // #11 Offering (Sacrifice x2): ONLY apply to primary scoring target (K/Q or Lorin target)!
            // Strongly prefer a K/Q that ALREADY has Delight so both x2 * x1.5 = x3 stack on the same card!
            11 => {
                let best = (0..n)
                    .filter(|&i| {
                        let c = state.hand_cards[i];
                        is_primary_scoring_target(state, c) && c.insignia != Insignia::Sacrifice
                    })
                    .max_by_key(|&i| {
                        let c = state.hand_cards[i];
                        let mut sc = 0i32;
                        if c.edition == Edition::Delight { sc += 100; }
                        if c.insignia == Insignia::None { sc += 30; }
                        if c.insignia == Insignia::Lurk { sc -= 80; }
                        sc += c.sort_rank_weight() as i32;
                        sc
                    });
                if let Some(idx) = best {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 1 << idx,
                    });
                }
                // On final hand of R24, apply to highest card if desperate
                if is_last_play {
                    if let Some(idx) = (0..n)
                        .filter(|&i| state.hand_cards[i].insignia != Insignia::Sacrifice)
                        .max_by_key(|&i| state.hand_cards[i].sort_rank_weight())
                    {
                        return Some(Action::UseWaxSeal {
                            slot: slot as u8,
                            target_mask: 1 << idx,
                        });
                    }
                }
            }
            // #15 Ingratiation (Delight x1.5 edition): ONLY apply to primary scoring target (K/Q)!
            // Strongly prefer a K/Q that ALREADY has Sacrifice!
            15 => {
                let best = (0..n)
                    .filter(|&i| {
                        let c = state.hand_cards[i];
                        is_primary_scoring_target(state, c) && c.edition != Edition::Delight
                    })
                    .max_by_key(|&i| {
                        let c = state.hand_cards[i];
                        let mut sc = 0i32;
                        if c.insignia == Insignia::Sacrifice { sc += 120; }
                        if c.edition == Edition::None { sc += 25; }
                        sc += c.sort_rank_weight() as i32;
                        sc
                    });
                if let Some(idx) = best {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 1 << idx,
                    });
                }
                if is_last_play {
                    if let Some(idx) = (0..n)
                        .filter(|&i| state.hand_cards[i].edition != Edition::Delight)
                        .max_by_key(|&i| state.hand_cards[i].sort_rank_weight())
                    {
                        return Some(Action::UseWaxSeal {
                            slot: slot as u8,
                            target_mask: 1 << idx,
                        });
                    }
                }
            }
            // #10 Disappearance (Lurk x1.5 in hand): apply ONLY to non-target low-rank plain cards!
            10 => {
                let best = (0..n)
                    .filter(|&i| {
                        let c = state.hand_cards[i];
                        !is_primary_scoring_target(state, c)
                            && c.insignia != Insignia::Lurk
                            && c.insignia != Insignia::Sacrifice
                    })
                    .max_by_key(|&i| {
                        let c = state.hand_cards[i];
                        let mut sc = 25 - (c.sort_rank_weight() as i32);
                        if c.insignia == Insignia::None { sc += 50; }
                        if c.edition == Edition::None { sc += 15; }
                        sc
                    });
                if let Some(idx) = best {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 1 << idx,
                    });
                }
            }
            // #18 Decay (Destroy up to 2 cards): destroy plain non-target non-Lurk junk!
            18 => {
                if n <= 3 {
                    continue;
                }
                let want_j = has(66) && state.character != Character::Lorin;
                let mut candidates: Vec<usize> = (0..n)
                    .filter(|&i| {
                        let c = state.hand_cards[i];
                        !is_primary_scoring_target(state, c)
                            && c.insignia != Insignia::Lurk
                            && c.insignia != Insignia::Sacrifice
                            && c.edition != Edition::Delight
                    })
                    .collect();
                if !candidates.is_empty() {
                    candidates.sort_by_key(|&i| {
                        let c = state.hand_cards[i];
                        let mut bad = 20 - (c.sort_rank_weight() as i32);
                        if want_j && c.rank == 11 { bad += 100; } // Destroy J for #66 Spy without losing K/Q!
                        if c.insignia == Insignia::None { bad += 30; }
                        if c.edition == Edition::None { bad += 30; }
                        std::cmp::Reverse(bad)
                    });
                    let del_k = candidates.len().min(2).min(n - 2);
                    if del_k > 0 {
                        let mut mask = 0u16;
                        for &i in candidates.iter().take(del_k) {
                            mask |= 1 << i;
                        }
                        return Some(Action::UseWaxSeal {
                            slot: slot as u8,
                            target_mask: mask,
                        });
                    }
                }
            }
            // #12 Chains (Bind +$3): apply to non-target plain card
            12 => {
                let best = (0..n)
                    .filter(|&i| {
                        let c = state.hand_cards[i];
                        !is_primary_scoring_target(state, c)
                            && c.insignia == Insignia::None
                    })
                    .max_by_key(|&i| 20 - (state.hand_cards[i].sort_rank_weight() as i32));
                if let Some(idx) = best {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 1 << idx,
                    });
                }
            }
            // Other seals: use cleanly without overwriting Sacrifice/Lurk/Delight
            1 | 2 | 3 | 13 | 14 | 17 => {
                let max_t = if wid == 1 || wid == 2 { 2.min(n) } else { 1 };
                let mut idxs: Vec<usize> = (0..n)
                    .filter(|&i| {
                        let c = state.hand_cards[i];
                        if wid == 13 || wid == 14 {
                            c.edition == Edition::None
                        } else {
                            c.insignia == Insignia::None
                        }
                    })
                    .collect();
                if !idxs.is_empty() {
                    idxs.sort_by_key(|&i| {
                        let c = state.hand_cards[i];
                        std::cmp::Reverse(
                            (if is_primary_scoring_target(state, c) { 50 } else { 0 })
                                + c.sort_rank_weight() as i32,
                        )
                    });
                    let mut mask = 0u16;
                    for &i in idxs.iter().take(max_t) {
                        mask |= 1 << i;
                    }
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: mask,
                    });
                }
            }
            5 | 6 | 7 | 8 => {
                let target_suit = match wid {
                    5 => crate::types::Suit::Snowflake,
                    6 => crate::types::Suit::Feather,
                    7 => crate::types::Suit::Rose,
                    _ => crate::types::Suit::Moon,
                };
                let mut cands: Vec<usize> = (0..n)
                    .filter(|&i| state.hand_cards[i].suit != target_suit && !state.hand_cards[i].is_chaos())
                    .collect();
                if !cands.is_empty() {
                    cands.sort_by_key(|&i| std::cmp::Reverse(state.hand_cards[i].sort_rank_weight()));
                    let mut mask = 0u16;
                    for &i in cands.iter().take(3) {
                        mask |= 1 << i;
                    }
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: mask,
                    });
                }
            }
            _ => {}
        }
    }
    None
}

/// Shop decision for the Exponential High-Score Teacher.
pub fn highscore_shop_action(state: &GameState, _rng: &mut FastRng) -> Action {
    if state.phase != Phase::Shop || state.shop_actions_this_visit >= 22 {
        return Action::LeaveShop;
    }

    // 1. Use Data Leak (#4) first!
    if let Some(act) = highscore_wax_seal_use(state) {
        return act;
    }

    let round = state.current_round as f64;
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);
    let slots_full = state.jokers.len() >= state.max_joker_slots();

    // Find worst sellable owned Informant (non-Fate, non-Fervour)
    let worst_sellable = state
        .jokers
        .iter()
        .enumerate()
        .filter(|(_, j)| !j.is_fate && j.edition != Edition::Fervour)
        .map(|(i, j)| (i, eval_highscore_informant(state, j, false)))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    // Evaluate all 4 shop slots
    let mut best_buy: Option<(usize, f64, bool)> = None; // (slot, score, needs_sell_first)
    for s in 0..4 {
        let item = state.shop_slots[s];
        if item.is_empty() {
            continue;
        }
        let price = item.buy_price();
        match item {
            ShopItem::Empty => {}
            ShopItem::Informant { id, edition, is_fate } => {
                let cand = Informant::new(id, edition, is_fate);
                let val = eval_highscore_informant(state, &cand, true);
                let threshold = if edition == Edition::Fervour {
                    10.0
                } else if round <= 6.0 && state.jokers.len() < 3 {
                    38.0
                } else {
                    62.0
                };
                if val < threshold {
                    continue;
                }
                if state.can_buy_shop_slot(s) {
                    if best_buy.map_or(true, |b| val > b.1) {
                        best_buy = Some((s, val, false));
                    }
                } else if slots_full && edition != Edition::Fervour {
                    if let Some((w_idx, w_val)) = worst_sellable {
                        let sell_gain = state.jokers[w_idx].sell_price();
                        if val > w_val + 18.0 && state.money + sell_gain >= price {
                            let net = val - w_val * 0.45;
                            if best_buy.map_or(true, |b| net > b.1) {
                                best_buy = Some((s, net, true));
                            }
                        }
                    }
                } else if !slots_full && state.money < price {
                    // Consider selling a weak bridge to afford a Tier-0 exponential piece (#35/#34/Fervour/#58)
                    if let Some((w_idx, w_val)) = worst_sellable {
                        let sell_gain = state.jokers[w_idx].sell_price();
                        if val >= 120.0 && w_val < 65.0 && state.money + sell_gain >= price {
                            if best_buy.map_or(true, |b| val > b.1) {
                                best_buy = Some((s, val, true));
                            }
                        }
                    }
                }
            }
            ShopItem::WaxSeal { id } => {
                if !state.can_buy_shop_slot(s) {
                    continue;
                }
                let val = eval_highscore_wax_shop(state, id);
                let threshold = if round <= 4.0 && state.jokers.is_empty() { 95.0 } else { 58.0 };
                if val >= threshold && best_buy.map_or(true, |b| val > b.1) {
                    best_buy = Some((s, val, false));
                }
            }
            ShopItem::Lager { hand } => {
                if !state.can_buy_shop_slot(s) {
                    continue;
                }
                let lv = state.hand_levels[hand.idx()] as f64;
                let mut val = match hand {
                    HandType::FullHouse => 78.0, // KKKQQ scores 5 K/Q!
                    HandType::FourOfAKind => 62.0,
                    HandType::TwoPair => 64.0,
                    HandType::Flush => if state.character == Character::Gratia || has(19) { 76.0 } else { 42.0 },
                    HandType::OnePair => 54.0,
                    HandType::ThreeOfAKind => 50.0,
                    HandType::Straight => if has(30) || has(29) { 74.0 } else { 36.0 },
                    HandType::StraightFlush => 28.0,
                    HandType::HighCard => 30.0,
                };
                if has(51) { val += 26.0; }
                if has(43) { val += 20.0; }
                if lv >= 2.0 { val += (lv - 1.0) * 4.0; }
                // Respect $25 interest floor for non-essential lagers in mid-game
                let after_m = state.money - price;
                let keep_interest = state.character != Character::Bentham && round >= 4.0 && round <= 17.0 && state.money >= 25 && after_m < 25;
                let thresh = if keep_interest { 74.0 } else if round <= 4.0 && state.jokers.is_empty() { 72.0 } else { 52.0 };
                if val >= thresh && best_buy.map_or(true, |b| val > b.1) {
                    best_buy = Some((s, val, false));
                }
            }
        }
    }

    if let Some((slot, _val, needs_sell)) = best_buy {
        if needs_sell {
            if let Some((w_idx, _)) = worst_sellable {
                return Action::SellInformant(w_idx as u8);
            }
        }
        return Action::BuyShop(slot as u8);
    }

    // Aggressive refreshing to hunt #35/#34/#42/#11/#15/#10/#18 AND scale #58 Refreshing Approach!
    let rc = state.refresh_cost;
    if state.money >= rc && state.shop_actions_this_visit < 18 {
        let is_bentham = state.character == Character::Bentham;
        let has_58 = has(58);
        let reserve = if round >= 19.0 {
            // Endgame: spend down to hunt nuclear pieces & scale #58!
            if has_58 { 0 } else { 7 }
        } else if is_bentham {
            8
        } else if has_58 && round >= 10.0 {
            15
        } else if round <= 3.0 {
            12
        } else {
            25 // Keep $25 interest floor, spend ALL surplus above $25!
        };
        let max_rc = if round >= 20.0 || has_58 { 14 } else { 9 };
        if state.money - rc >= reserve && rc <= max_rc {
            return Action::RefreshShop;
        }
    }

    Action::LeaveShop
}

/// Build a discard mask that keeps high-value exponential cards (K/Q, Sacrifice, Delight, Lurk)
/// and discards up to 5 junk cards to dig deeper into the deck!
fn choose_highscore_discard(state: &GameState, nuclear_mode: bool) -> Option<u16> {
    let n = state.hand_cards.len();
    if n == 0 || state.discards_remaining <= 0 || state.deck_cards.is_empty() {
        return None;
    }

    let has_35 = state.jokers.iter().any(|j| j.id == 35);
    let has_34 = state.jokers.iter().any(|j| j.id == 34);
    let max_d = n.min(5).min(state.deck_cards.len());

    // Keep priority: Lurk (always keep in hand!), K/Q with Sacrifice/Delight, plain K/Q
    let keep_priority = |c: Card| -> i32 {
        let mut s = c.sort_rank_weight() as i32;
        if c.insignia == Insignia::Lurk {
            s += 200; // NEVER discard Lurk!
        }
        if is_primary_scoring_target(state, c) {
            s += if has_35 || has_34 || nuclear_mode { 160 } else { 65 };
        }
        if c.insignia == Insignia::Sacrifice {
            s += 150;
        }
        if c.edition == Edition::Delight {
            s += 140;
        }
        if !nuclear_mode && c.insignia == Insignia::Bind {
            s += 45;
        }
        s
    };

    let mut idxs: Vec<usize> = (0..n).collect();
    idxs.sort_by_key(|&i| keep_priority(state.hand_cards[i]));

    // Only discard cards that are genuinely low-priority junk (keep_priority < 110)
    let mut mask = 0u16;
    let mut cnt = 0usize;
    for &i in &idxs {
        if cnt >= max_d {
            break;
        }
        if keep_priority(state.hand_cards[i]) < 110 {
            mask |= 1 << i;
            cnt += 1;
        }
    }
    if mask != 0 {
        Some(mask)
    } else {
        None
    }
}

/// In-round decision for the Exponential High-Score Teacher.
pub fn highscore_play_action(state: &GameState, _rng: &mut FastRng) -> Action {
    // 1. Surgical Wax Seal usage first
    if let Some(act) = highscore_wax_seal_use(state) {
        return act;
    }

    let cands = generate_pareto_play_candidates(state, 48);
    if cands.is_empty() {
        return Action::Play(1);
    }

    let remaining_needed = (state.target_score - state.total_score).max(0);
    let is_final_round = state.current_round >= state.tier_def().total_rounds;
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);

    // ===== R24 NUCLEAR FINALE SCULPTING MODE =====
    if is_final_round {
        // Count remaining K/Q (or target cards) & Lurk still sitting in draw pile!
        let deck_has_treasure = state.deck_cards.iter().any(|&c| {
            c.insignia == Insignia::Lurk
                || c.insignia == Insignia::Sacrifice
                || c.edition == Edition::Delight
                || is_primary_scoring_target(state, c)
        });

        // Step A: Dig with ALL discards first to assemble 5 K/Q + full Lurk!
        if state.discards_remaining > 0 && deck_has_treasure {
            if let Some(dm) = choose_highscore_discard(state, true) {
                return Action::Discard(dm);
            }
        }

        // Step B: Hold back lethal on hands_remaining > 1 if we have #42 Final Throes (x3 on last play!)
        // OR if there is still treasure in deck to dig!
        if state.hands_remaining > 1 && (has(42) || deck_has_treasure) {
            // Find the best NON-LETHAL junk-cycle play that preserves all K/Q + Lurk + Sacrifice + Delight!
            let best_holdback = cands
                .iter()
                .filter(|c| c.eval.max_score < remaining_needed && c.eval.expected_breaks == 0.0)
                .max_by(|a, b| {
                    let junk_score = |c: &PlayCandidate| -> f64 {
                        let m = c.eval.hand_mask;
                        let mut sc = 0.0f64;
                        for (hi, &card) in state.hand_cards.iter().enumerate() {
                            if (m & (1u16 << hi)) != 0 {
                                let bad = if card.insignia == Insignia::Lurk {
                                    -25.0
                                } else if card.insignia == Insignia::Sacrifice || card.edition == Edition::Delight {
                                    -30.0
                                } else if is_primary_scoring_target(state, card) {
                                    -18.0
                                } else {
                                    4.0
                                };
                                sc += bad;
                            }
                        }
                        sc
                    };
                    junk_score(a)
                        .partial_cmp(&junk_score(b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            if let Some(hb) = best_holdback {
                // Only play holdback if it actually cycles junk without sacrificing treasures!
                let m = hb.eval.hand_mask;
                let loses_treasure = state.hand_cards.iter().enumerate().any(|(hi, &c)| {
                    (m & (1u16 << hi)) != 0
                        && (c.insignia == Insignia::Lurk
                            || c.insignia == Insignia::Sacrifice
                            || c.edition == Edition::Delight
                            || is_primary_scoring_target(state, c))
                });
                if !loses_treasure {
                    return Action::Play(hb.eval.hand_mask);
                }
            }
        }

        // Step C: UNLEASH THE NUCLEAR BOMB! Pick absolute highest ceiling (max_score, tie-break expected_score)!
        let nuke = cands
            .iter()
            .max_by(|a, b| {
                a.eval
                    .max_score
                    .cmp(&b.eval.max_score)
                    .then_with(|| {
                        a.eval
                            .expected_score
                            .partial_cmp(&b.eval.expected_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
            .unwrap();
        return Action::Play(nuke.eval.hand_mask);
    }

    // ===== PRE-R24 (R1..R23): SURVIVE CLEANLY WHILE PROTECTING SACRIFICE CARDS & FARMING ECONOMY =====
    // 1. If we have a ZERO-BREAK guaranteed lethal play, take it (preserving Sacrifice cards & Bind money)!
    let safe_lethal = cands
        .iter()
        .filter(|c| c.lethal_guaranteed && c.eval.expected_breaks == 0.0)
        .max_by(|a, b| {
            let sa = a.effective_money * 12.0 + a.eval.permanent_growth * 10.0 + a.eval.expected_score.ln_1p() * 1.5;
            let sb = b.effective_money * 12.0 + b.eval.permanent_growth * 10.0 + b.eval.expected_score.ln_1p() * 1.5;
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        });
    if let Some(sl) = safe_lethal {
        // If we are holding a #11/#15/#18 Wax Seal waiting for a target card and have spare discards (respecting #23), dig once!
        let holding_target_seal = state.consumables.iter().any(|&w| matches!(w, 11 | 15 | 10 | 18));
        let spare_discard = if has(23) {
            state.discards_remaining > 3
        } else {
            state.discards_remaining > 0
        };
        if holding_target_seal && spare_discard && !state.deck_cards.is_empty() {
            if let Some(dm) = choose_highscore_discard(state, false) {
                return Action::Discard(dm);
            }
        }
        return Action::Play(sl.eval.hand_mask);
    }

    // 2. If not safely lethal yet and we have discards (respecting #23 Austerity), discard junk to dig!
    let can_discard = state.discards_remaining > 0
        && !state.deck_cards.is_empty()
        && (!has(23) || state.discards_remaining > 3 || state.hands_remaining == 1);
    if can_discard {
        let best_no_break = cands
            .iter()
            .filter(|c| c.eval.expected_breaks == 0.0)
            .map(|c| c.eval.expected_score)
            .fold(0.0f64, f64::max);
        let need_f = (remaining_needed.max(1)) as f64;
        if best_no_break < need_f * (if state.hands_remaining == 1 { 1.0 } else { 0.65 }) {
            if let Some(dm) = choose_highscore_discard(state, false) {
                return Action::Discard(dm);
            }
        }
    }

    // 3. Pick best play (strongly avoiding breaking Sacrifice cards unless on last hand and required to live!)
    let best = cands
        .iter()
        .max_by(|a, b| {
            let score = |c: &PlayCandidate| -> f64 {
                let need = (remaining_needed.max(1)) as f64;
                let mut v = (c.eval.expected_score / need).min(1.5) * 100.0;
                if c.lethal_guaranteed {
                    v += 350.0;
                } else if c.lethal_expected {
                    v += 220.0;
                }
                // Heavy penalty for risking Sacrifice shatter BEFORE R24 (unless last hand desperate!)
                let break_pen = if state.hands_remaining == 1 && c.eval.expected_score >= need {
                    40.0
                } else {
                    280.0
                };
                v -= c.eval.expected_breaks * break_pen;
                v += c.effective_money * 8.0 + c.eval.permanent_growth * 8.0;
                v += c.eval.expected_score.ln_1p() * 1.2;
                v
            };
            score(a)
                .partial_cmp(&score(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();

    Action::Play(best.eval.hand_mask)
}

#[derive(Clone, Debug)]
pub struct HighScoreRunRec {
    pub ch: usize,
    pub seed: u64,
    pub r14: bool,
    pub r24: bool,
    pub rnd: u8,
    pub max_hand: i64,
    pub joker_ids: Vec<u8>,
    pub sac_cnt: usize,
    pub del_cnt: usize,
    pub lurk_cnt: usize,
    pub deck_sz: usize,
}

/// Run `games_per_char * 6` parallel Tier VIII games using the Exponential High-Score Teacher.
pub fn run_highscore_teacher_parallel(games_per_char: usize, base_seed: u64) -> Vec<HighScoreRunRec> {
    use rayon::prelude::*;
    use crate::solver::{apply_canonical_joker_order, apply_optimal_joker_order_for_play};
    use crate::types::Tier;

    let specs: Vec<(usize, u64)> = (0..6)
        .flat_map(|ch| {
            (0..games_per_char).map(move |i| (ch, base_seed + (ch as u64) * 10_000_000 + i as u64))
        })
        .collect();

    specs
        .into_par_iter()
        .map(|(ch, seed)| {
            let mut st = GameState::new(Character::from_idx(ch), Tier::from_u8(8), seed);
            let mut rng = FastRng::new(seed ^ 0x5A5A_A5A5_1234_5678);
            let mut steps = 0usize;
            while matches!(st.phase, Phase::Playing | Phase::Shop) && steps < 1500 {
                apply_canonical_joker_order(&mut st);
                let act = match st.phase {
                    Phase::Playing => highscore_play_action(&st, &mut rng),
                    Phase::Shop => highscore_shop_action(&st, &mut rng),
                    _ => Action::LeaveShop,
                };
                if let Action::Play(m) = act {
                    apply_optimal_joker_order_for_play(&mut st, m);
                }
                let info = st.step(act);
                if !info.valid {
                    let fb = if st.phase == Phase::Shop {
                        Action::LeaveShop
                    } else {
                        Action::Play(1)
                    };
                    st.step(fb);
                }
                steps += 1;
            }
            let mut sac_cnt = 0usize;
            let mut del_cnt = 0usize;
            let mut lurk_cnt = 0usize;
            let mut deck_sz = 0usize;
            for c in st
                .deck_cards
                .iter()
                .chain(&st.hand_cards)
                .chain(&st.played_cards)
                .chain(&st.discard_pile)
            {
                deck_sz += 1;
                if c.insignia == Insignia::Sacrifice {
                    sac_cnt += 1;
                }
                if c.edition == Edition::Delight {
                    del_cnt += 1;
                }
                if c.insignia == Insignia::Lurk {
                    lurk_cnt += 1;
                }
            }
            HighScoreRunRec {
                ch,
                seed,
                r14: st.reached_regular_clear,
                r24: st.phase == Phase::Won,
                rnd: st.current_round,
                max_hand: st.max_hand_score,
                joker_ids: st.jokers.iter().map(|j| j.id).collect(),
                sac_cnt,
                del_cnt,
                lurk_cnt,
                deck_sz,
            }
        })
        .collect()
}
