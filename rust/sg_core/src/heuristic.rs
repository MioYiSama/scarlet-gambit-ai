use crate::rng::FastRng;
use crate::solver::{
    apply_canonical_joker_order, apply_optimal_joker_order_for_play, generate_pareto_play_candidates,
    PlayCandidate,
};
use crate::state::GameState;
use crate::tables::informant_def;
use crate::types::{
    Action, Card, Character, Edition, HandType, Informant, Insignia, Phase, ShopItem, Suit,
};

/// Dominant target hand archetype inferred from current build (jokers, hand levels, character).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildArchetype {
    Flush,
    Straight,
    Pairs,     // OnePair / TwoPair / FullHouse / 3K / 4K
    HighCard,  // HighCard / #56 / #57 / #71 / #64
    Balanced,
}

pub fn infer_archetype(state: &GameState) -> BuildArchetype {
    let mut flush_w = 0.0f64;
    let mut straight_w = 0.0f64;
    let mut pair_w = 0.0f64;
    let mut hc_w = 0.0f64;

    if state.character == Character::Gratia {
        flush_w += 6.0;
    }

    for j in &state.jokers {
        match j.id {
            1 | 2 | 3 | 4 | 9 | 14 | 19 | 20 => flush_w += 3.0,
            8 | 13 | 28 | 29 | 30 | 61 => straight_w += 3.5,
            18 => {
                flush_w += 2.0;
                straight_w += 2.0;
            }
            5 | 6 | 7 | 10 | 11 | 12 | 52 | 54 | 63 => pair_w += 3.0,
            53 | 56 | 57 | 64 | 71 => hc_w += 3.0,
            62 => {
                flush_w += 1.5;
                straight_w += 1.5;
            }
            _ => {}
        }
    }

    flush_w += (state.hand_levels[HandType::Flush.idx()] as f64 - 1.0) * 1.5;
    straight_w += (state.hand_levels[HandType::Straight.idx()] as f64 - 1.0) * 1.5;
    pair_w += ((state.hand_levels[HandType::OnePair.idx()] as f64 - 1.0)
        + (state.hand_levels[HandType::TwoPair.idx()] as f64 - 1.0)
        + (state.hand_levels[HandType::ThreeOfAKind.idx()] as f64 - 1.0)
        + (state.hand_levels[HandType::FullHouse.idx()] as f64 - 1.0))
        * 1.1;
    hc_w += (state.hand_levels[HandType::HighCard.idx()] as f64 - 1.0) * 1.5;

    let max_w = flush_w.max(straight_w).max(pair_w).max(hc_w);
    if max_w < 2.0 {
        BuildArchetype::Balanced
    } else if (flush_w - max_w).abs() < 1e-9 {
        BuildArchetype::Flush
    } else if (straight_w - max_w).abs() < 1e-9 {
        BuildArchetype::Straight
    } else if (pair_w - max_w).abs() < 1e-9 {
        BuildArchetype::Pairs
    } else {
        BuildArchetype::HighCard
    }
}

/// Evaluate strategic value of an Informant (either currently owned or candidate in shop) for `state`.
/// Higher is better; roughly scaled in [0, 140].
pub fn evaluate_informant_value(state: &GameState, j: &Informant, is_in_shop: bool) -> f64 {
    let round = state.current_round as f64;
    let rounds_left = (state.tier_def().total_rounds as f64 - round).max(1.0);
    let late_factor = (round / 24.0).clamp(0.0, 1.0);
    let arch = infer_archetype(state);

    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);
    let zs = state.zone_stats();
    let is_lorin = state.character == Character::Lorin;
    let is_gratia = state.character == Character::Gratia;
    let is_alf = state.character == Character::Alf;

    let mut v: f64 = match j.id {
        // S-tier scalers & xMult powerhouses
        58 => {
            // Refreshing Approach: +20c & +0.1x per refresh! Absurdly strong if bought early/mid
            let base = 50.0 + (j.counter as f64) * 5.0 + rounds_left * 3.8;
            base.min(130.0)
        }
        23 => {
            // Austerity: +0.3x per round ending with >= 3 discards
            let base = 42.0 + (j.mult_mul - 1.0) * 28.0 + rounds_left * 2.4;
            let deal_bonus = if has(21) || has(49) || has(50) { 18.0 } else { 0.0 };
            (base + deal_bonus).min(125.0)
        }
        35 => {
            // Coronation: x2 on K & Q
            if is_lorin {
                1.0 // Lorin has NO J/Q/K!
            } else {
                let mut s = 72.0;
                if has(34) { s += 25.0; } // Encore retrigger!
                s
            }
        }
        42 => {
            // Final Throes: x3 on last hand (always reliable finisher!)
            68.0 + late_factor * 15.0
        }
        69 => {
            // Collector: 1 + 0.3 * distinct insignias
            let d = zs.distinct_insignia_count() as f64;
            48.0 + d * 10.0 + rounds_left * 0.8
        }
        44 => {
            // The Lurker: 1 + 0.15 * floor(insignia/2)
            38.0 + (zs.insignia_count as f64) * 3.2 + rounds_left * 0.9
        }
        47 => {
            // Devouring Crown
            let mut s = 34.0 + (j.mult_mul - 1.0) * 30.0 + (zs.insignia_count as f64) * 2.2;
            if has(57) { s += 42.0; } // Horned + Devouring combo!
            s
        }
        57 => {
            // Horned Crown
            let mut s = 36.0 + rounds_left * 1.2;
            if has(47) { s += 42.0; }
            if has(44) || has(69) { s += 16.0; }
            s
        }
        30 => {
            // Straight and Narrow (x3 Straight)
            let mut s = 44.0;
            if arch == BuildArchetype::Straight || has(29) || has(18) || has(28) || has(61) {
                s += 32.0;
            }
            s
        }
        19 => {
            // Family Ties (x2 Flush)
            let mut s = 38.0;
            if is_gratia || has(20) || has(18) || arch == BuildArchetype::Flush {
                s += 28.0;
            }
            s
        }
        67 => {
            // Assassin: +10 mult per card below 52!
            let missing = (52 - zs.total_active_cards).max(0) as f64;
            if is_lorin {
                88.0 + missing * 0.5 // +120 mult on R1 for Lorin!
            } else {
                18.0 + missing * 4.5
            }
        }
        71 => {
            // High Stability: permanently +10 mult whenever unscored == 2! Insane scaling!
            48.0 + (j.mult as f64) * 0.55 + rounds_left * 2.2
        }
        54 => {
            // Twin Crown: permanently +8 mult per OnePair!
            46.0 + (j.mult as f64) * 0.55 + rounds_left * 2.0
        }
        62 => {
            // Complete Set: permanently +4 mult per 5-card hand
            34.0 + (j.mult as f64) * 0.6 + rounds_left * 1.3
                + if arch == BuildArchetype::Flush || arch == BuildArchetype::Straight { 12.0 } else { 0.0 }
        }
        38 => {
            // The Benevolent: +0.2x per card added
            let mut s = 22.0 + (j.counter as f64) * 14.0;
            if has(39) { s += 45.0 + rounds_left * 1.6; }
            s
        }
        39 => {
            // Chaos Summoner
            let mut s = 20.0 + rounds_left * 0.6;
            if has(38) { s += 45.0; }
            if has(37) { s += 20.0; }
            s
        }
        66 => {
            // Spy: +0.3x per face card destroyed
            if is_lorin && !has(31) {
                5.0
            } else {
                32.0 + (j.mult_mul - 1.0) * 32.0 + rounds_left * 1.0
            }
        }
        68 => {
            // Speculator: +0.2x per lucky trigger
            let lucky_cnt = state
                .deck_cards
                .iter()
                .chain(&state.hand_cards)
                .filter(|c| c.insignia == Insignia::OpportuneChance)
                .count() as f64;
            30.0 + (j.mult_mul - 1.0) * 32.0 + lucky_cnt * 7.0
        }
        55 => {
            // Double Dealer: +0.1x per OTK round or +$3
            36.0 + (j.mult_mul - 1.0) * 28.0 + rounds_left * 1.2
        }
        16 => {
            // Wax Collector
            26.0 + (j.counter as f64) * 2.5 + rounds_left * 1.0
        }
        // Retriggers (force multipliers for PerCard builds!)
        34 => {
            // Encore (retrigger face)
            if is_lorin && !has(31) {
                4.0
            } else {
                let mut s = 34.0;
                if has(35) { s += 38.0; }
                if has(32) || has(33) || has(31) { s += 20.0; }
                s
            }
        }
        26 => {
            // Odd Supremacy
            let mut s = 32.0;
            if has(46) || has(1) || has(2) || has(3) || has(4) { s += 16.0; }
            if is_lorin { s += 12.0; } // 50% of Lorin deck is odd!
            s
        }
        27 => {
            // Even Supremacy
            let mut s = 28.0;
            if has(45) || has(1) || has(2) || has(3) || has(4) { s += 16.0; }
            if is_lorin { s += 12.0; } // 50% of Lorin deck is even!
            s
        }
        // Strong +Mult / +Chips engines & enablers
        51 => {
            // Goodwill Crown: +2 * sum(hand_levels) mult
            let lv_sum: i32 = state.hand_levels.iter().map(|&x| x as i32).sum();
            26.0 + (lv_sum as f64) * 1.4 + if has(43) { 8.0 } else { 0.0 }
        }
        33 => {
            // Grand Debut: +6 mult per face
            if is_lorin && !has(31) {
                2.0
            } else {
                32.0 + if has(34) || has(31) || has(35) { 18.0 } else { 0.0 }
            }
        }
        32 => {
            // Elite Privilege: +30 chips per face
            if is_lorin && !has(31) {
                2.0
            } else {
                26.0 + if has(34) || has(31) { 16.0 } else { 0.0 }
            }
        }
        31 => {
            // Ensemble: all cards are face
            let mut s = 18.0;
            if has(32) || has(33) || has(34) || has(22) || has(66) { s += 32.0; }
            s
        }
        45 => 26.0 + if has(27) { 16.0 } else { 0.0 } + if is_lorin { 10.0 } else { 0.0 },
        46 => 28.0 + if has(26) { 16.0 } else { 0.0 } + if is_lorin { 10.0 } else { 0.0 },
        1 | 2 => {
            if is_gratia { 2.0 } else { 22.0 + if arch == BuildArchetype::Flush { 12.0 } else { 0.0 } }
        }
        3 | 4 => {
            22.0 + if is_gratia { 20.0 } else { 0.0 } + if arch == BuildArchetype::Flush { 10.0 } else { 0.0 }
        }
        28 => {
            // Rhythm Crown
            24.0 + (j.chips as f64) * 0.25 + if arch == BuildArchetype::Straight { 16.0 } else { 0.0 }
        }
        61 => {
            // Cajoling
            22.0 + (j.chips as f64) * 0.25 + if arch == BuildArchetype::Straight { 14.0 } else { 0.0 }
        }
        29 => {
            // Leap of Faith
            22.0 + if arch == BuildArchetype::Straight || has(30) || has(28) || has(61) { 24.0 } else { 0.0 }
        }
        18 => {
            // Clemency
            28.0 + if has(19) || has(30) || arch == BuildArchetype::Flush || arch == BuildArchetype::Straight { 22.0 } else { 0.0 }
        }
        20 => {
            // Alliance
            if is_gratia {
                12.0 // Gratia has Moon & Feather which are DIFFERENT alliance groups!
            } else {
                26.0 + if has(19) || arch == BuildArchetype::Flush { 22.0 } else { 0.0 }
            }
        }
        24 => {
            // Frugality: +25*discards chips
            28.0 + if has(21) || has(49) || has(50) { 18.0 } else { 0.0 }
        }
        36 => {
            // Cornered Crown: +15 mult if discards >= 2
            26.0 + if has(21) || has(49) || has(50) { 14.0 } else { 0.0 }
        }
        21 => {
            // The Deal: -1 hand limit, +3 discards
            24.0 + if has(23) || has(24) || has(36) || has(22) { 26.0 } else { 0.0 }
        }
        49 => 18.0 + if has(23) || has(24) || has(36) { 18.0 } else { 0.0 },
        50 => 18.0 + if has(23) || has(24) || has(36) { 16.0 } else { 0.0 },
        48 => 22.0, // HandLimit +1
        70 => {
            // Miser: +2 hand, -1 play (dangerous on Alf who only has 3 plays!)
            if is_alf { 6.0 } else { 18.0 }
        }
        17 => {
            // Silverium Insight (+$4/round): great early, sell late
            if round <= 12.0 { 42.0 - round * 1.2 } else { 14.0 }
        }
        43 => {
            // Professional Quaffer
            if round <= 14.0 { 26.0 + (state.total_lagers_drunk as f64) * 3.0 } else { 12.0 }
        }
        53 => if round <= 12.0 { 24.0 } else { 8.0 },
        25 => if round <= 12.0 && zs.insignia_count >= 4 { 26.0 } else { 10.0 },
        41 => 28.0 + rounds_left * 0.7, // Fortune Crown
        52 => 22.0 + if arch == BuildArchetype::Pairs { 14.0 } else { 0.0 },
        59 => {
            let max_lv = state.hand_levels.iter().copied().max().unwrap_or(1) as f64;
            16.0 + max_lv * 4.5
        }
        37 => 14.0 + (zs.chaos_count as f64) * 7.0 + if has(39) { 18.0 } else { 0.0 },
        65 => 16.0 + (j.chips as f64) * 0.25,
        22 => {
            if is_lorin && !has(31) { 3.0 } else { 18.0 + (j.chips as f64) * 0.25 }
        }
        40 => 16.0 + (state.jokers.len() as f64) * 2.5 - late_factor * 10.0,
        56 => 22.0 + if arch == BuildArchetype::HighCard || has(71) { 12.0 } else { 0.0 },
        63 => 20.0 + if arch == BuildArchetype::Pairs { 10.0 } else { 0.0 },
        64 => 14.0 + if has(71) || has(56) { 10.0 } else { 0.0 },
        72 => 22.0 - (zs.insignia_count as f64) * 0.8,
        60 => 18.0 - late_factor * 10.0,
        15 => 16.0, // Radiatio
        // Flat early tempo crowns (good R1-R10, drop off late!)
        5 => 18.0 - late_factor * 12.0 + if arch == BuildArchetype::Pairs { 6.0 } else { 0.0 },
        6 => 20.0 - late_factor * 12.0 + if arch == BuildArchetype::Pairs { 8.0 } else { 0.0 },
        7 => 19.0 - late_factor * 12.0 + if arch == BuildArchetype::Pairs { 8.0 } else { 0.0 },
        8 => 20.0 - late_factor * 12.0 + if arch == BuildArchetype::Straight { 10.0 } else { 0.0 },
        9 => 20.0 - late_factor * 12.0 + if arch == BuildArchetype::Flush { 10.0 } else { 0.0 },
        10 => 18.0 - late_factor * 12.0 + if arch == BuildArchetype::Pairs { 6.0 } else { 0.0 },
        11 => 20.0 - late_factor * 12.0 + if arch == BuildArchetype::Pairs { 8.0 } else { 0.0 },
        12 => 18.0 - late_factor * 12.0 + if arch == BuildArchetype::Pairs { 8.0 } else { 0.0 },
        13 => 18.0 - late_factor * 12.0 + if arch == BuildArchetype::Straight { 8.0 } else { 0.0 },
        14 => 18.0 - late_factor * 12.0 + if arch == BuildArchetype::Flush { 8.0 } else { 0.0 },
        _ => 15.0,
    };

    // Edition value adjustments
    match j.edition {
        Edition::None => {}
        Edition::Fear => v += 14.0 - late_factor * 6.0,
        Edition::Cunning => v += 18.0 - late_factor * 6.0,
        Edition::Delight => v += 38.0 + late_factor * 14.0, // x1.5 mult is ALWAYS elite!
        Edition::Fervour => {
            // Free extra slot! Massive positive value in shop!
            if is_in_shop {
                v += 55.0;
            } else {
                v += 30.0;
            }
        }
    }

    // Fate tag penalty in shop for non-endgame informants (don't brick a slot on Tier VIII!)
    if is_in_shop && j.is_fate && j.edition != Edition::Fervour {
        if v < 46.0 {
            v -= 30.0; // Heavily penalize locking a slot with a mediocre Fate informant!
        } else if v < 62.0 {
            v -= 10.0;
        }
    }

    // Balance chips / +Mult / xMult composition!
    let mut has_add_mult = 0;
    let mut has_chips = 0;
    for own in &state.jokers {
        if matches!(own.id, 1..=9 | 33 | 36 | 40 | 45 | 51 | 54 | 56 | 62 | 63 | 67 | 71 | 72)
            || own.edition == Edition::Cunning
        {
            has_add_mult += 1;
        }
        if matches!(own.id, 10..=14 | 22 | 24 | 28 | 32 | 37 | 46 | 58 | 59 | 60 | 61 | 64 | 65 | 72)
            || own.edition == Edition::Fear
        {
            has_chips += 1;
        }
    }

    let is_xmult = matches!(j.id, 16 | 19 | 23 | 30 | 35 | 38 | 42 | 44 | 47 | 55 | 58 | 66 | 68 | 69)
        || j.edition == Edition::Delight;
    let is_add_mult = matches!(j.id, 1..=9 | 33 | 36 | 40 | 45 | 51 | 54 | 56 | 62 | 63 | 67 | 71 | 72)
        || j.edition == Edition::Cunning;
    let is_chips = matches!(j.id, 10..=14 | 22 | 24 | 28 | 32 | 37 | 46 | 58 | 59 | 60 | 61 | 64 | 65 | 72)
        || j.edition == Edition::Fear;

    if is_in_shop {
        if is_xmult && has_add_mult >= 1 {
            v += 12.0; // xMult multiplies our +Mult!
        }
        if is_add_mult && has_add_mult == 0 {
            v += 16.0; // Need at least 1 strong +Mult engine!
        }
        if is_chips && has_chips == 0 && round >= 4.0 {
            v += 10.0; // Need at least 1 Chips engine!
        }
        // Slight penalty for overpriced mediocre Q2/Q3 jokers
        let _ = informant_def(j.id);
        let cost = j.buy_price() as f64;
        v -= cost * 0.8;
    }

    v
}

/// Evaluate how valuable a Lager Shandy upgrade is for the current build.
pub fn evaluate_lager_value(state: &GameState, hand: HandType) -> f64 {
    let arch = infer_archetype(state);
    let lv = state.hand_levels[hand.idx()] as f64;
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);

    let mut v = match (arch, hand) {
        (BuildArchetype::Flush, HandType::Flush) => 34.0,
        (BuildArchetype::Flush, HandType::StraightFlush) => 16.0,
        (BuildArchetype::Straight, HandType::Straight) => 36.0,
        (BuildArchetype::Pairs, HandType::OnePair) => 28.0,
        (BuildArchetype::Pairs, HandType::TwoPair) => 30.0,
        (BuildArchetype::Pairs, HandType::ThreeOfAKind) => 26.0,
        (BuildArchetype::Pairs, HandType::FullHouse) => 28.0,
        (BuildArchetype::Pairs, HandType::FourOfAKind) => 22.0,
        (BuildArchetype::HighCard, HandType::HighCard) => 30.0,
        (_, HandType::Flush) => 22.0,
        (_, HandType::Straight) => 22.0,
        (_, HandType::FullHouse) => 20.0,
        (_, HandType::TwoPair) => 20.0,
        (_, HandType::OnePair) => 18.0,
        (_, HandType::ThreeOfAKind) => 18.0,
        (_, HandType::HighCard) => 14.0,
        _ => 12.0,
    };

    if has(51) { v += 14.0; } // Goodwill Crown (+2 mult per ANY level!)
    if has(43) { v += 10.0; } // Professional Quaffer (+$1/round per lager!)
    if has(59) && lv >= 2.0 { v += 6.0; }
    if lv >= 2.0 { v += (lv - 1.0) * 3.0; } // Reinforce already-leveled hand!
    v
}

/// Evaluate how valuable buying a Wax Seal in shop is for the current build.
pub fn evaluate_wax_seal_shop_value(state: &GameState, wid: u8) -> f64 {
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);
    let zs = state.zone_stats();
    let arch = infer_archetype(state);

    let mut v = match wid {
        4 => {
            // Data Leak: doubles money up to +$20! Insane ROI when money >= 8!
            let potential = (state.money - 4).clamp(0, 20) as f64;
            if potential >= 7.0 {
                45.0 + potential * 2.5
            } else {
                8.0
            }
        }
        11 => 34.0, // Offering (Sacrifice x2 mult!)
        15 => 36.0, // Ingratiation (Delight x1.5 mult edition!)
        10 => 32.0, // Disappearance (Lurk x1.5 in hand!)
        14 => 26.0, // Affectation (Cunning +10 mult)
        13 => 20.0, // Deterrence (Fear +50 chips)
        12 => if state.current_round <= 16 { 26.0 } else { 10.0 }, // Chains (Bind +$3)
        18 => {
            // Decay: deck thinning! Huge with #67 Assassin, #66 Spy, #65 Thief!
            let mut s = 26.0;
            if has(67) || has(66) || has(65) { s += 26.0; }
            s
        }
        17 => 22.0 + if has(68) { 28.0 } else { 0.0 }, // Opportunity (Lucky)
        1 => 24.0,  // Empowerment (2x Bellow)
        2 => 22.0,  // Ascension (2x Seize)
        3 => 20.0 + if arch == BuildArchetype::Flush { 12.0 } else { 0.0 }, // Alchemy (Morph)
        9 => 14.0 + if has(37) { 20.0 } else { 0.0 }, // Transformation (Chaos)
        5 | 6 | 7 | 8 => {
            // Suit converts (only $2!)
            let mut s = 14.0;
            if arch == BuildArchetype::Flush { s += 16.0; }
            if state.character == Character::Gratia && (wid == 6 || wid == 8) { s += 14.0; }
            if (wid == 5 && has(1)) || (wid == 7 && has(2)) || (wid == 8 && has(3)) || (wid == 6 && has(4)) {
                s += 14.0;
            }
            s
        }
        _ => 10.0,
    };

    // Synergy with #16 Wax Collector, #44 The Lurker, #47 Devouring, #69 Collector
    if has(16) { v += 10.0; }
    if has(44) && matches!(wid, 1 | 2 | 3 | 9 | 10 | 11 | 12 | 17) { v += 12.0; }
    if has(47) && matches!(wid, 1 | 2 | 3 | 9 | 10 | 11 | 12 | 17) { v += 12.0; }
    if has(69) {
        let target_ins = match wid {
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
                v += 24.0; // Brand new distinct insignia for +0.3x Collector!
            }
        }
    }
    v
}

/// Choose the best card target mask for a held Wax Seal during `Phase::Playing`, or `None` to hold it.
pub fn choose_wax_seal_use(state: &GameState) -> Option<Action> {
    if state.consumables.is_empty() {
        return None;
    }

    // In Shop: only #4 Data Leak can be used!
    if state.phase == Phase::Shop {
        for (slot, &wid) in state.consumables.iter().enumerate() {
            if wid == 4 {
                if state.money >= 18 || state.consumables.len() >= 2 || state.money >= 10 {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 0,
                    });
                }
            }
        }
        return None;
    }

    if state.phase != Phase::Playing || state.hand_cards.is_empty() {
        return None;
    }

    let n = state.hand_cards.len();
    let rules = state.rule_flags();
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);

    for (slot, &wid) in state.consumables.iter().enumerate() {
        match wid {
            4 => {
                // Data Leak: use immediately if money >= 18 or consumables full
                if state.money >= 18 || state.consumables.len() >= 2 {
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: 0,
                    });
                }
            }
            // Insignia-applying offensive seals (prefer high-value / K-Q / plain cards)
            1 | 2 | 3 | 11 | 17 => {
                let max_t = if wid == 1 || wid == 2 { 2.min(n) } else { 1 };
                let mut idxs: Vec<usize> = (0..n).collect();
                idxs.sort_by(|&a, &b| {
                    let score = |c: Card| -> i32 {
                        let mut s = c.sort_rank_weight() as i32 * 4;
                        if c.insignia == Insignia::None { s += 30; } // Don't overwrite existing!
                        if c.insignia == Insignia::Sacrifice || c.insignia == Insignia::Lurk { s -= 60; }
                        if has(35) && (c.rank == 12 || c.rank == 13) { s += 45; }
                        if has(34) && rules.is_card_considered_face(c) { s += 25; }
                        if has(26) && c.is_odd() { s += 20; }
                        if has(27) && c.is_even() { s += 20; }
                        s
                    };
                    score(state.hand_cards[b]).cmp(&score(state.hand_cards[a]))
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
            // Held-in-hand insignias (#10 Lurk, #12 Bind) or #9 Chaos: apply to plain low-rank cards
            9 | 10 | 12 => {
                let best_idx = (0..n)
                    .max_by_key(|&i| {
                        let c = state.hand_cards[i];
                        let mut s = 20 - (c.sort_rank_weight() as i32);
                        if c.insignia == Insignia::None { s += 40; }
                        if c.insignia == Insignia::Sacrifice || c.insignia == Insignia::Lurk { s -= 80; }
                        s
                    })
                    .unwrap_or(0);
                return Some(Action::UseWaxSeal {
                    slot: slot as u8,
                    target_mask: 1 << best_idx,
                });
            }
            // Editions (#13 Fear, #14 Cunning, #15 Delight): apply to best card without an edition!
            13 | 14 | 15 => {
                let best_idx = (0..n)
                    .max_by_key(|&i| {
                        let c = state.hand_cards[i];
                        let mut s = c.sort_rank_weight() as i32 * 4;
                        if c.edition == Edition::None { s += 50; }
                        if c.edition == Edition::Delight { s -= 100; }
                        if has(35) && (c.rank == 12 || c.rank == 13) { s += 45; }
                        if has(34) && rules.is_card_considered_face(c) { s += 25; }
                        if has(26) && c.is_odd() { s += 20; }
                        if has(27) && c.is_even() { s += 20; }
                        s
                    })
                    .unwrap_or(0);
                return Some(Action::UseWaxSeal {
                    slot: slot as u8,
                    target_mask: 1 << best_idx,
                });
            }
            // Suit converts (#5 Snowflake, #6 Feather, #7 Rose, #8 Moon): convert up to 3 non-matching cards!
            5 | 6 | 7 | 8 => {
                let target_suit = match wid {
                    5 => Suit::Snowflake,
                    6 => Suit::Feather,
                    7 => Suit::Rose,
                    _ => Suit::Moon,
                };
                let mut candidates: Vec<usize> = (0..n)
                    .filter(|&i| state.hand_cards[i].suit != target_suit && !state.hand_cards[i].is_chaos())
                    .collect();
                if !candidates.is_empty() {
                    candidates.sort_by_key(|&i| std::cmp::Reverse(state.hand_cards[i].sort_rank_weight()));
                    let mut mask = 0u16;
                    for &i in candidates.iter().take(3) {
                        mask |= 1 << i;
                    }
                    return Some(Action::UseWaxSeal {
                        slot: slot as u8,
                        target_mask: mask,
                    });
                }
            }
            // #18 Decay: destroy up to 2 trash cards (or face cards if #66 Spy owned & not Coronation!)
            18 => {
                if n <= 3 {
                    continue; // Don't risk emptying hand!
                }
                let want_faces = has(66) && !has(35);
                let mut idxs: Vec<usize> = (0..n).collect();
                idxs.sort_by_key(|&i| {
                    let c = state.hand_cards[i];
                    let mut badness = 0i32;
                    if want_faces && rules.is_card_considered_face(c) {
                        badness += 100;
                    }
                    if c.insignia != Insignia::None { badness -= 50; }
                    if c.edition != Edition::None { badness -= 60; }
                    if has(35) && (c.rank == 12 || c.rank == 13) { badness -= 80; }
                    badness += 15 - (c.sort_rank_weight() as i32);
                    std::cmp::Reverse(badness)
                });
                let max_del = 2.min(n - 2);
                let mut mask = 0u16;
                for &i in idxs.iter().take(max_del) {
                    mask |= 1 << i;
                }
                return Some(Action::UseWaxSeal {
                    slot: slot as u8,
                    target_mask: mask,
                });
            }
            _ => {}
        }
    }
    None
}

/// Generate top-K smart candidate discard masks (for heuristic bot AND MCTS/pointer guidance).
pub fn generate_smart_discard_masks(state: &GameState, max_k: usize) -> Vec<u16> {
    let n = state.hand_cards.len();
    if n == 0 || state.discards_remaining <= 0 || state.deck_cards.is_empty() {
        return Vec::new();
    }

    let rules = state.rule_flags();
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);
    let max_d = n.min(5).min(state.deck_cards.len().max(1));

    let mut masks: Vec<u16> = Vec::with_capacity(max_k + 4);
    let mut push_unique = |m: u16| {
        if m != 0 && (m.count_ones() as usize) <= 5 && !masks.contains(&m) {
            masks.push(m);
        }
    };

    // Helper: assign keep-score to each card (lower keep-score = discard first)
    let base_keep = |c: Card| -> i32 {
        let mut s = c.sort_rank_weight() as i32 * 2;
        if c.insignia == Insignia::Lurk { s += 95; }
        if c.insignia == Insignia::Sacrifice { s += 90; }
        if c.insignia == Insignia::Bind { s += 25; }
        if c.edition == Edition::Delight { s += 85; }
        if c.edition == Edition::Cunning { s += 30; }
        if c.edition == Edition::Fear { s += 20; }
        if has(35) && (c.rank == 12 || c.rank == 13) { s += 80; }
        if has(34) && rules.is_card_considered_face(c) { s += 35; }
        if has(22) && rules.is_card_considered_face(c) { s -= 15; } // Betrayal likes discarding faces!
        if has(25) && c.insignia != Insignia::None && c.insignia != Insignia::Lurk && c.insignia != Insignia::Sacrifice {
            s -= 12; // Commoner's Chronicle likes discarding 2+ insignia cards
        }
        s
    };

    let arch = infer_archetype(state);
    let has_flush_synergy =
        arch == BuildArchetype::Flush || has(19) || state.character == Character::Gratia;

    // Precompute dominant suit (Flush hunt)
    let mut best_suit = Suit::Rose;
    let mut best_suit_cnt = 0usize;
    for &suit in &Suit::ALL {
        let cnt = state
            .hand_cards
            .iter()
            .filter(|&&c| rules.card_matches_suit(c, suit))
            .count();
        if cnt > best_suit_cnt {
            best_suit_cnt = cnt;
            best_suit = suit;
        }
    }
    let flush_mask = if best_suit_cnt >= 3 {
        let mut off_suit: Vec<usize> = (0..n)
            .filter(|&i| !rules.card_matches_suit(state.hand_cards[i], best_suit))
            .collect();
        off_suit.sort_by_key(|&i| base_keep(state.hand_cards[i]));
        let mut m = 0u16;
        for &i in off_suit.iter().take(max_d) {
            if base_keep(state.hand_cards[i]) < 95 {
                m |= 1 << i;
            }
        }
        m
    } else {
        0u16
    };

    // Priority 0: Put Flush hunt FIRST only if we actually have a strong Flush draw (>=4 cards)
    // or a Flush build with >=3 suited cards! Otherwise DO NOT break pairs/K-Q/Lurk for a random 2-suit flush!
    if flush_mask != 0 && (best_suit_cnt >= 4 || (has_flush_synergy && best_suit_cnt >= 3)) {
        push_unique(flush_mask);
    }

    // Strategy 2: Keep duplicate ranks (Pairs / Trips / Full House / 4K hunt!) AND Lurk/Sacrifice/Delight!
    let mut rank_cnt = [0u8; 14];
    for c in &state.hand_cards {
        if !c.is_chaos() {
            rank_cnt[c.rank as usize] += 1;
        }
    }
    let has_any_pair = rank_cnt.iter().any(|&cnt| cnt >= 2);
    if has_any_pair {
        let mut non_paired: Vec<usize> = (0..n)
            .filter(|&i| {
                let c = state.hand_cards[i];
                c.is_chaos() || rank_cnt[c.rank as usize] < 2
            })
            .collect();
        non_paired.sort_by_key(|&i| base_keep(state.hand_cards[i]));
        let mut m = 0u16;
        for &i in non_paired.iter().take(max_d) {
            if base_keep(state.hand_cards[i]) < 95 {
                m |= 1 << i;
            }
        }
        push_unique(m);
    }

    // Strategy 4 (promoted!): Keep highest keep-score cards (K/Q/Lurk/Sacrifice/Delight/Pairs), discard lowest junk!
    let mut by_keep: Vec<usize> = (0..n).collect();
    by_keep.sort_by_key(|&i| {
        let c = state.hand_cards[i];
        let pair_bonus = if !c.is_chaos() && rank_cnt[c.rank as usize] >= 2 { 35 } else { 0 };
        base_keep(c) + pair_bonus
    });
    for take_k in [max_d, max_d.saturating_sub(1), 3.min(max_d)] {
        if take_k > 0 {
            let mut m = 0u16;
            for &i in by_keep.iter().take(take_k) {
                if base_keep(state.hand_cards[i]) < 95 || m == 0 {
                    m |= 1 << i;
                }
            }
            push_unique(m);
        }
    }

    // Add Flush hunt as secondary alternative if not already added
    if flush_mask != 0 {
        push_unique(flush_mask);
    }

    // Strategy 3: Keep longest connected rank window (Straight hunt!)
    let mut best_window_keep = 0u16;
    let mut best_window_cnt = 0u32;
    let gap_span = if rules.leap_of_faith { 6 } else { 4 };
    for lo in 1..=10u8 {
        let hi = lo + gap_span;
        let mut seen = 0u16;
        let mut keep_m = 0u16;
        for (i, &c) in state.hand_cards.iter().enumerate() {
            if c.is_chaos() {
                continue;
            }
            let r = if lo >= 9 && c.rank == 1 { 14 } else { c.rank };
            if r >= lo && r <= hi && (seen & (1 << r)) == 0 {
                seen |= 1 << r;
                keep_m |= 1 << i;
            }
        }
        let cnt = keep_m.count_ones();
        if cnt > best_window_cnt {
            best_window_cnt = cnt;
            best_window_keep = keep_m;
        }
    }
    if best_window_cnt >= 3 {
        let mut outside: Vec<usize> = (0..n)
            .filter(|&i| (best_window_keep & (1 << i)) == 0)
            .collect();
        outside.sort_by_key(|&i| base_keep(state.hand_cards[i]));
        let mut m = 0u16;
        for &i in outside.iter().take(max_d) {
            if base_keep(state.hand_cards[i]) < 95 {
                m |= 1 << i;
            }
        }
        push_unique(m);
    }

    // Strategy 5: If #22 Betrayal owned, discard face cards!
    if has(22) {
        let faces: Vec<usize> = (0..n)
            .filter(|&i| rules.is_card_considered_face(state.hand_cards[i]))
            .collect();
        if !faces.is_empty() {
            let mut m = 0u16;
            for &i in faces.iter().take(max_d) {
                m |= 1 << i;
            }
            push_unique(m);
        }
    }

    masks.truncate(max_k);
    masks
}

/// Score a PlayCandidate for the heuristic bot.
fn score_play_candidate(state: &GameState, c: &PlayCandidate, remaining_needed: i64) -> f64 {
    let need = (remaining_needed.max(1)) as f64;
    let progress = (c.eval.expected_score / need).min(2.0);
    let mut val = progress * 100.0;

    if c.lethal_guaranteed {
        val += 500.0;
        // Among guaranteed lethals: avoid breaking Sacrifice, keep Bind, get money & growth,
        // and if already very safe, push MaxHandScore slightly!
        val -= c.eval.expected_breaks * 45.0;
        val += c.effective_money * 8.0;
        val += c.eval.permanent_growth * 6.0;
        val += (c.eval.expected_score.ln_1p()) * 1.5;
    } else if c.lethal_expected {
        val += 320.0;
        val -= c.eval.expected_breaks * 30.0;
        val += c.effective_money * 5.0;
        val += c.eval.permanent_growth * 5.0;
    } else {
        // Non-lethal: prioritize clearing the round safely + scaling growth
        if state.hands_remaining == 1 {
            // Last hand! Maximize chance to survive (use max_score tiebreak if expected < need)
            val = c.eval.expected_score;
            if c.eval.expected_score < need && c.eval.max_score >= remaining_needed {
                val += need * 0.5;
            }
            return val;
        }
        val += c.eval.permanent_growth * 5.5;
        val += c.eval.expected_money * 4.0;
        val -= c.eval.expected_breaks * 25.0;
        if state.hands_remaining >= 3 && c.eval.expected_score < need * 0.45 {
            // Slight bonus for cycling more cards when digging
            val += (c.cards_played as f64) * 2.5;
        }
    }
    val
}

/// Choose an action in `Phase::Playing` (fast heuristic; `use_rollout_discard` does fair Monte Carlo check for discards).
pub fn heuristic_play_action(state: &GameState, rng: &mut FastRng, use_rollout_discard: bool) -> Action {
    // 1. Use held Wax Seals first if beneficial
    if let Some(act) = choose_wax_seal_use(state) {
        return act;
    }

    let cands = generate_pareto_play_candidates(state, 32);
    if cands.is_empty() {
        return Action::Play(1);
    }

    let remaining_needed = (state.target_score - state.total_score).max(0);
    let has = |id: u8| state.jokers.iter().any(|x| x.id == id);

    // Best play candidate
    let best_play = cands
        .iter()
        .max_by(|a, b| {
            score_play_candidate(state, a, remaining_needed)
                .partial_cmp(&score_play_candidate(state, b, remaining_needed))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .unwrap();

    // If guaranteed lethal on hand 1 with #55 Double Dealer, or guaranteed lethal and not farming: PLAY NOW!
    if best_play.lethal_guaranteed {
        // Optional safe scaling farm if we have a scaling joker (#54/#71/#62/#47) and >=2 hands left and early round
        let has_scaler = has(54) || has(71) || has(62) || has(47) || has(28) || has(61);
        if has_scaler && !has(55) && state.hands_remaining >= 3 && state.current_round <= 14 {
            // Check if there is a high-growth non-lethal play that still leaves us well-positioned
            if let Some(farm) = cands
                .iter()
                .filter(|c| !c.lethal_expected && c.eval.permanent_growth >= 3.0 && c.eval.expected_breaks == 0.0)
                .max_by(|a, b| {
                    a.eval
                        .permanent_growth
                        .partial_cmp(&b.eval.permanent_growth)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                if best_play.eval.min_score > remaining_needed * 2 {
                    return Action::Play(farm.eval.hand_mask);
                }
            }
        }
        return Action::Play(best_play.eval.hand_mask);
    }

    // Consider discarding if discards_remaining > 0 and deck has cards
    if state.discards_remaining > 0 && !state.deck_cards.is_empty() {
        // Protect #23 Austerity (needs discards_remaining >= 3 at round end), EXCEPT NEVER die on last hand for it!
        let austerity_lock = has(23) && state.discards_remaining <= 3 && state.hands_remaining > 1;
        let per_hand_pace = (remaining_needed as f64) / (state.hands_remaining.max(1) as f64);

        // Should we even look at discards?
        let want_discard = if austerity_lock {
            // Only break Austerity if our current play is way below pace!
            best_play.eval.expected_score < per_hand_pace * 0.72
        } else {
            best_play.eval.expected_score < (remaining_needed as f64) * 0.95
                && (best_play.eval.expected_score < per_hand_pace * 1.35
                    || best_play.eval.primary_hand == HandType::HighCard
                    || state.hands_remaining == 1
                    || has(22))
        };

        if want_discard {
            let d_masks = generate_smart_discard_masks(state, 5);
            if !d_masks.is_empty() {
                if use_rollout_discard {
                    // Fair Monte Carlo 1-step evaluation (strictly determinized — zero deck peeking!)
                    let samples = 4;
                    let mut best_d_mask = 0u16;
                    let mut best_d_score = best_play.eval.expected_score * 1.08;
                    for &dm in &d_masks {
                        let mut sum_s = 0.0;
                        for _ in 0..samples {
                            let mut det = state.determinize_for_mcts(rng);
                            det.step(Action::Discard(dm));
                            let next_cands = generate_pareto_play_candidates(&det, 8);
                            if let Some(top) = next_cands.first() {
                                sum_s += top.eval.expected_score;
                            }
                        }
                        let avg_s = sum_s / (samples as f64);
                        if avg_s > best_d_score {
                            best_d_score = avg_s;
                            best_d_mask = dm;
                        }
                    }
                    if best_d_mask != 0 {
                        return Action::Discard(best_d_mask);
                    }
                } else {
                    // Ultra-fast mode (used inside SO-ISMCTS rollouts & shop rollouts):
                    // Aggressively use build-aware discard when dead on last hand, stuck on HighCard, or below pace!
                    let desperate_last = state.hands_remaining == 1 && !best_play.lethal_expected;
                    let weak_high_card = best_play.eval.primary_hand == HandType::HighCard
                        && best_play.eval.expected_score < (remaining_needed as f64) * 0.90;
                    if desperate_last || weak_high_card || best_play.eval.expected_score < per_hand_pace * 0.95 {
                        return Action::Discard(d_masks[0]);
                    }
                }
            }
        }
    }

    Action::Play(best_play.eval.hand_mask)
}

/// Fast greedy simulation of the NEXT round (from a `Phase::Shop` state) using fair determinization.
/// Used to anchor Shop decisions to real next-round `GoalPoint`!
pub fn simulate_next_round_clear_prob(
    shop_state: &GameState,
    rng: &mut FastRng,
    trials: usize,
) -> (f64, f64) {
    let mut wins = 0usize;
    let mut max_ratio_sum = 0.0f64;

    for _ in 0..trials {
        let mut sim = shop_state.determinize_for_mcts(rng);
        apply_canonical_joker_order(&mut sim);
        sim.step(Action::LeaveShop);
        let goal = sim.target_score.max(1) as f64;
        let mut steps = 0;
        while sim.phase == Phase::Playing && steps < 25 {
            apply_canonical_joker_order(&mut sim);
            let act = heuristic_play_action(&sim, rng, false);
            if let Action::Play(m) = act {
                apply_optimal_joker_order_for_play(&mut sim, m);
            }
            let info = sim.step(act);
            steps += 1;
            if info.round_won || sim.phase == Phase::Won {
                wins += 1;
                break;
            }
            if sim.phase == Phase::Lost {
                break;
            }
        }
        let achieved = if sim.phase == Phase::Shop || sim.phase == Phase::Won {
            1.0
        } else {
            (sim.total_score as f64 / goal).clamp(0.0, 1.0)
        };
        max_ratio_sum += achieved;
    }

    (
        (wins as f64) / (trials.max(1) as f64),
        max_ratio_sum / (trials.max(1) as f64),
    )
}

/// Choose an action in `Phase::Shop` for the Day-1 heuristic + local-search baseline bot.
pub fn heuristic_shop_action(state: &GameState, rng: &mut FastRng, use_sim_anchor: bool) -> Action {
    // Hard safety cap on shop actions per visit to avoid infinite loops
    if state.shop_actions_this_visit >= 24 {
        return Action::LeaveShop;
    }

    // 1. Use held Data Leak (#4) if money >= 12 (or consumable slots full)
    if let Some(act) = choose_wax_seal_use(state) {
        return act;
    }

    // Determine interest floor: keep $25 for max $5 interest (except Bentham, or late rounds R21+, or emergency)
    let is_bentham = state.character == Character::Bentham;
    let round = state.current_round;
    let has_refreshing = state.jokers.iter().any(|j| j.id == 58);

    // Check next-round survival risk via fast rollout anchor!
    let next_clear_prob = if use_sim_anchor && round >= 4 {
        simulate_next_round_clear_prob(state, rng, 4).0
    } else {
        1.0
    };
    let in_danger = next_clear_prob < 0.75;

    let interest_floor = if is_bentham || round >= 22 || in_danger {
        0
    } else if round <= 3 {
        if state.character == Character::RedRose { 10 } else { 0 }
    } else if round <= 6 {
        15
    } else {
        25
    };

    // 2. Evaluate all 4 shop slots
    let mut best_buy: Option<(usize, f64, i32)> = None; // (slot, score, price)

    // Find worst sellable owned Informant (in case slots are full and a much stronger Informant is in shop)
    let worst_owned: Option<(usize, f64)> = state
        .jokers
        .iter()
        .enumerate()
        .filter(|(_, j)| !j.is_fate && j.edition != Edition::Fervour)
        .map(|(i, j)| (i, evaluate_informant_value(state, j, false)))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    for (slot, &item) in state.shop_slots.iter().enumerate() {
        let price = item.buy_price();
        match item {
            ShopItem::Empty => {}
            ShopItem::Informant {
                id,
                edition,
                is_fate,
            } => {
                if state.jokers.iter().any(|j| j.id == id) {
                    continue;
                }
                let cand = Informant::new(id, edition, is_fate);
                let val = evaluate_informant_value(state, &cand, true);

                let slots_full =
                    edition != Edition::Fervour && state.jokers.len() >= state.max_joker_slots();

                if !slots_full {
                    if state.money >= price {
                        let min_thresh = if edition == Edition::Fervour {
                            15.0
                        } else if state.jokers.len() < 3 {
                            20.0
                        } else if in_danger {
                            24.0
                        } else if state.money - price >= interest_floor {
                            30.0
                        } else {
                            48.0 // Willing to dip into interest for S/A-tier!
                        };
                        if val >= min_thresh {
                            if best_buy.map_or(true, |(_, bs, _)| val > bs) {
                                best_buy = Some((slot, val, price));
                            }
                        }
                    }
                } else if let Some((w_idx, w_val)) = worst_owned {
                    // Check if selling worst owned + buying this Informant is a clear upgrade!
                    let sell_gain = state.jokers[w_idx].sell_price();
                    if state.money + sell_gain >= price && val > w_val + 16.0 {
                        // Sell worst_owned right now so next step buys this Informant!
                        return Action::SellInformant(w_idx as u8);
                    }
                }
            }
            ShopItem::Lager { hand } => {
                if state.money >= price {
                    let val = evaluate_lager_value(state, hand);
                    let min_thresh = if in_danger {
                        18.0
                    } else if state.money - price >= interest_floor {
                        22.0
                    } else {
                        34.0
                    };
                    if val >= min_thresh {
                        if best_buy.map_or(true, |(_, bs, _)| val > bs) {
                            best_buy = Some((slot, val, price));
                        }
                    }
                }
            }
            ShopItem::WaxSeal { id } => {
                if state.money >= price && state.consumables.len() < 2 {
                    let val = evaluate_wax_seal_shop_value(state, id);
                    let min_thresh = if id == 4 {
                        30.0
                    } else if in_danger {
                        22.0
                    } else if state.money - price >= interest_floor {
                        24.0
                    } else {
                        38.0
                    };
                    if val >= min_thresh {
                        if best_buy.map_or(true, |(_, bs, _)| val > bs) {
                            best_buy = Some((slot, val, price));
                        }
                    }
                }
            }
        }
    }

    if let Some((slot, _, _)) = best_buy {
        return Action::BuyShop(slot as u8);
    }

    // 3. Should we RefreshShop?
    if state.money >= state.refresh_cost {
        let can_afford_above_floor = state.money - state.refresh_cost >= interest_floor;
        if has_refreshing && (can_afford_above_floor || round >= 18) && state.refresh_cost <= 14 {
            // #58 Refreshing Approach: refreshes directly scale +20c & +0.1x mult!
            return Action::RefreshShop;
        }
        if in_danger && state.refresh_cost <= 9 {
            return Action::RefreshShop;
        }
        if can_afford_above_floor && state.refresh_cost <= 7 && (round >= 6 || state.jokers.len() < state.max_joker_slots()) {
            return Action::RefreshShop;
        }
    }

    Action::LeaveShop
}

/// Run a full game from start to finish with the Day-1 heuristic + local-search bot.
pub fn play_full_game_heuristic(
    character: Character,
    tier: crate::types::Tier,
    seed: u64,
    use_local_search: bool,
) -> GameState {
    let mut state = GameState::new(character, tier, seed);
    let mut bot_rng = FastRng::new(seed.wrapping_mul(0x517cc1b727220a95) ^ 0xA5A5_5A5A);
    let mut safety_steps = 0usize;

    while matches!(state.phase, Phase::Playing | Phase::Shop) && safety_steps < 4000 {
        apply_canonical_joker_order(&mut state);
        let act = match state.phase {
            Phase::Playing => heuristic_play_action(&state, &mut bot_rng, use_local_search),
            Phase::Shop => heuristic_shop_action(&state, &mut bot_rng, use_local_search),
            _ => break,
        };
        if let Action::Play(m) = act {
            apply_optimal_joker_order_for_play(&mut state, m);
        }
        let info = state.step(act);
        if !info.valid {
            // Fallback safe action
            if state.phase == Phase::Shop {
                state.step(Action::LeaveShop);
            } else if state.phase == Phase::Playing {
                state.step(Action::Play(1));
            }
        }
        safety_steps += 1;
    }

    state
}
