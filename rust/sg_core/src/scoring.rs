use crate::hand::{find_flush_mask, recognize_hand, RecognizedHand, RuleFlags};
use crate::rng::LcgRandom;
use crate::tables::hand_base_values;
use crate::types::{Card, Edition, HandType, Informant, Insignia, Suit};

/// Active-zone statistics across all 4 active zones (`Deck + Hand + Played + Discard`),
/// needed by #37 Chaos Crown, #44 The Lurker, #67 Assassin, #69 Collector.
#[derive(Clone, Copy, Debug, Default)]
pub struct ZoneStats {
    pub total_active_cards: i32,
    pub chaos_count: i32,
    pub insignia_count: i32,
    pub insignia_type_counts: [i32; 9], // index 1..=8
}

impl ZoneStats {
    pub fn compute<'a>(zones: [&'a [Card]; 4]) -> Self {
        let mut s = Self::default();
        for z in zones {
            s.total_active_cards += z.len() as i32;
            for c in z {
                let ins = c.insignia as usize;
                if ins != 0 {
                    s.insignia_count += 1;
                    s.insignia_type_counts[ins] += 1;
                    if c.insignia == Insignia::Chaos {
                        s.chaos_count += 1;
                    }
                }
            }
        }
        s
    }

    #[inline]
    pub fn add_insignia(&mut self, ins: Insignia) {
        let idx = ins as usize;
        if idx != 0 {
            self.insignia_count += 1;
            self.insignia_type_counts[idx] += 1;
            if ins == Insignia::Chaos {
                self.chaos_count += 1;
            }
        }
    }

    #[inline]
    pub fn remove_insignia(&mut self, ins: Insignia) {
        let idx = ins as usize;
        if idx != 0 {
            self.insignia_count -= 1;
            self.insignia_type_counts[idx] = (self.insignia_type_counts[idx] - 1).max(0);
            if ins == Insignia::Chaos {
                self.chaos_count -= 1;
            }
        }
    }

    #[inline]
    pub fn distinct_insignia_count(self) -> i32 {
        let mut cnt = 0;
        for i in 1..=8 {
            if self.insignia_type_counts[i] > 0 {
                cnt += 1;
            }
        }
        cnt
    }
}

/// Output of executing a real 9-phase PlayHand score calculation.
#[derive(Clone, Copy, Debug)]
pub struct PlayOutcome {
    pub score: i64,
    pub primary_hand: HandType,
    pub scoring_count: u8,
    pub money_gained: i32,
    pub broken_cards: u8,
    pub lucky_triggers: u8,
    pub discards_recovered: i32,
}

/// Analytical (zero-RNG) evaluation of playing a specific card subset under a specific Informant ordering.
#[derive(Clone, Copy, Debug)]
pub struct PlayEvaluation {
    pub hand_mask: u16,
    pub primary_hand: HandType,
    pub scoring_count: u8,
    pub expected_score: f64,
    pub min_score: i64,
    pub max_score: i64,
    pub expected_money: f64,
    pub expected_breaks: f64,
    pub permanent_growth: f64,
    pub discards_recovered: i32,
    pub held_lurk_count: u8,
    pub held_bind_count: u8,
}

/// Compute per-card retrigger count from owned Informants (skipped on Chaos or already broken).
#[inline]
fn card_retrigger_count(card: Card, jokers: &[Informant], rules: RuleFlags) -> u8 {
    if card.is_chaos() || card.is_broken {
        return 0;
    }
    let mut extra = 0u8;
    for j in jokers {
        match j.id {
            26 if card.is_odd() => extra += 1,
            27 if card.is_even() => extra += 1,
            34 if rules.is_card_considered_face(card) => extra += 1,
            _ => {}
        }
    }
    extra
}

/// Count how many distinct non-Chaos/raw ranks exist in `scoring_cards` for #60 Diversity Set.
/// Note rules.txt: "+60 Chips if >= 2 scored cards (`ctx.cards`) have all distinct raw `Number` values (does NOT filter Chaos)."
#[inline]
fn diversity_set_applies(played: &[Card], scoring_mask: u8) -> bool {
    let mut seen = 0u16;
    let mut count = 0u8;
    for (i, &c) in played.iter().enumerate() {
        if (scoring_mask & (1 << i)) != 0 {
            count += 1;
            let bit = 1u16 << c.rank;
            if (seen & bit) != 0 {
                return false;
            }
            seen |= bit;
        }
    }
    count >= 2
}

#[inline]
fn count_plain_scored(played: &[Card], scoring_mask: u8) -> i32 {
    let mut cnt = 0;
    for (i, &c) in played.iter().enumerate() {
        if (scoring_mask & (1 << i)) != 0 && c.insignia == Insignia::None {
            cnt += 1;
        }
    }
    cnt
}

/// Execute the exact 9-phase scoring pipeline with real RNG and state mutations.
/// `played_cards` and `held_cards` are slices of the played and remaining hand cards.
/// `zone_stats` reflects active zones BEFORE any Sacrifice break in this hand (broken cards stay in PlayedCards until EndRound,
/// EXCEPT Horned/Devouring modify `played_cards` insignias in CardModify — we adjust `zone_stats` live for #37/#44/#69!).
#[allow(clippy::too_many_arguments)]
pub fn execute_play_scoring(
    played_cards: &mut [Card],
    held_cards: &[Card],
    jokers: &mut [Informant],
    hand_levels: &mut [u16; 9],
    hands_remaining: i32,
    discards_remaining: &mut i32,
    money: &mut i32,
    mut zone_stats: ZoneStats,
    rng: &mut LcgRandom,
) -> PlayOutcome {
    let rules = RuleFlags::from_jokers(jokers);

    // Phase 1: Recognize
    let rec: RecognizedHand = recognize_hand(played_cards, rules);
    let primary_hand = rec.primary_hand;
    let contained_mask = rec.contained_mask;
    let scoring_mask = rec.scoring_mask;
    let scoring_count = rec.scoring_count;
    let unscored_count = (played_cards.len() as i32) - (scoring_count as i32);

    let mut money_gained = 0i32;

    // Phase 2: Setup (left -> right, BEFORE BaseScore)
    for j in jokers.iter_mut() {
        match j.id {
            41 => {
                // Fortune Crown: 25% (2500 >= randomInt(10000)) upgrade played primary hand immediately
                if 2500 >= rng.random_int_1_to(10000) {
                    hand_levels[primary_hand.idx()] = hand_levels[primary_hand.idx()].saturating_add(1);
                }
            }
            52 => {
                // Favoured Crown: every 4th primary TwoPair upgrades TwoPair immediately
                if primary_hand == HandType::TwoPair {
                    j.counter += 1;
                    if j.counter % 4 == 0 {
                        hand_levels[HandType::TwoPair.idx()] =
                            hand_levels[HandType::TwoPair.idx()].saturating_add(1);
                    }
                }
            }
            53 => {
                // Streak Crown: consecutive primary HighCard within same round -> +7 money immediately
                if primary_hand == HandType::HighCard && j.round_aux == HandType::HighCard as i16 {
                    *money += 7;
                    money_gained += 7;
                }
                j.round_aux = primary_hand as i16;
            }
            _ => {}
        }
    }

    // Phase 3: BaseScore
    let (base_chips, base_mult) = hand_base_values(primary_hand, hand_levels[primary_hand.idx()]);
    let mut total_chips = base_chips as f64;
    let mut total_mult = base_mult as f64;

    // Phase 4: CardModify (left -> right, BEFORE PerCard)
    // Track if zone_stats insignia counts changed (Horned Crown #57 adds, Devouring Crown #47 strips).
    let mut insignias_mutated = false;
    for j in jokers.iter_mut() {
        match j.id {
            57 => {
                // Horned Crown: if primary hand is High Card, grant random insignia (1..=8) to scored plain cards
                if primary_hand == HandType::HighCard {
                    for (i, c) in played_cards.iter_mut().enumerate() {
                        if (scoring_mask & (1 << i)) != 0 && c.insignia == Insignia::None {
                            let new_ins = Insignia::from_u8(rng.random_int_1_to(8) as u8);
                            c.insignia = new_ins;
                            zone_stats.add_insignia(new_ins);
                            insignias_mutated = true;
                        }
                    }
                }
            }
            47 => {
                // Devouring Crown: loops over ALL played cards, strips BuffType > 0, +0.1x per devoured
                for c in played_cards.iter_mut() {
                    if c.insignia != Insignia::None {
                        zone_stats.remove_insignia(c.insignia);
                        c.insignia = Insignia::None;
                        j.mult_mul += 0.1;
                        insignias_mutated = true;
                    }
                }
            }
            50 => {
                // Ouroboros Crown: counts BuffType > 0 across ALL played cards; per 2 cards grants +1 discard during PerJoker (resets at round end)
                let cnt = played_cards.iter().filter(|c| c.insignia != Insignia::None).count() as i32;
                let before_pairs = j.counter / 2;
                j.counter += cnt;
                let after_pairs = j.counter / 2;
                j.round_aux = (after_pairs - before_pairs) as i16;
            }
            55 => {
                // Double Dealer: increment hands_played_this_round
                j.round_aux += 1;
            }
            _ => {}
        }
    }
    let _ = insignias_mutated;

    // Phase 5: PerCard (scoring cards left -> right)
    let mut total_card_chips = 0i32;
    let mut lucky_triggers = 0u8;
    let mut broken_cards = 0u8;
    let mut broken_face_cards = 0u8;

    for i in 0..played_cards.len() {
        if (scoring_mask & (1 << i)) == 0 {
            continue;
        }
        let triggers = 1 + card_retrigger_count(played_cards[i], jokers, rules);
        for _ in 0..triggers {
            let card = played_cards[i];
            // 5.1 Card Chips
            total_card_chips += card.base_chips();

            // 5.2 Card Insignia Mult / Money
            let mut broke_this_trigger = false;
            match card.insignia {
                Insignia::Bellow => total_mult += 4.0,
                Insignia::Sacrifice => {
                    total_mult *= 2.0;
                    if 25 >= rng.random_int_1_to(100) {
                        played_cards[i].is_broken = true;
                        broke_this_trigger = true;
                        broken_cards += 1;
                        if rules.is_card_considered_face(card) {
                            broken_face_cards += 1;
                        }
                    }
                }
                Insignia::OpportuneChance => {
                    if 2000 >= rng.random_int_1_to(10000) {
                        total_mult += 20.0;
                        lucky_triggers += 1;
                    }
                    if 700 >= rng.random_int_1_to(10000) {
                        *money += 20;
                        money_gained += 20;
                        lucky_triggers += 1;
                    }
                }
                _ => {}
            }

            // 5.3 Card Edition (executes even if Chaos or if card just broke on this trigger)
            match card.edition {
                Edition::Fear => total_card_chips += 50,
                Edition::Cunning => total_mult += 10.0,
                Edition::Delight => total_mult *= 1.5,
                Edition::None | Edition::Fervour => {}
            }

            // 5.4 Per-card Informant hooks (COMPLETELY SKIPPED for Chaos!)
            if !card.is_chaos() {
                for j in jokers.iter() {
                    match j.id {
                        1 => {
                            if rules.card_matches_suit(card, Suit::Snowflake) {
                                total_mult += 3.0;
                            }
                        }
                        2 => {
                            if rules.card_matches_suit(card, Suit::Rose) {
                                total_mult += 3.0;
                            }
                        }
                        3 => {
                            if rules.card_matches_suit(card, Suit::Moon) {
                                total_mult += 3.0;
                            }
                        }
                        4 => {
                            if rules.card_matches_suit(card, Suit::Feather) {
                                total_mult += 3.0;
                            }
                        }
                        32 => {
                            if rules.is_card_considered_face(card) {
                                total_card_chips += 30;
                            }
                        }
                        33 => {
                            if rules.is_card_considered_face(card) {
                                total_mult += 6.0;
                            }
                        }
                        35 => {
                            if card.rank == 12 || card.rank == 13 {
                                total_mult *= 2.0;
                            }
                        }
                        45 => {
                            if card.is_even() {
                                total_mult += 4.0;
                            }
                        }
                        46 => {
                            if card.is_odd() {
                                total_card_chips += 31;
                            }
                        }
                        _ => {}
                    }
                }
            }

            if broke_this_trigger {
                // Finishes current trigger's Edition & Joker hooks, then skips subsequent retriggers.
                break;
            }
        }
    }
    total_chips += total_card_chips as f64;

    // Notify #65 Thief and #66 Spy for any Sacrifice cards broken during PerCard (clean fix: Spy checks face!)
    if broken_cards > 0 {
        for j in jokers.iter_mut() {
            match j.id {
                65 => j.chips += 20 * (broken_cards as i32),
                66 => j.mult_mul += 0.3 * (broken_face_cards as f64),
                _ => {}
            }
        }
    }

    // Phase 6: PerHeld (Lurk x1.5 per held card)
    for c in held_cards {
        if c.insignia == Insignia::Lurk {
            total_mult *= 1.5;
        }
    }

    // Precompute hand-level summaries for Phase 7
    let total_hand_levels: i32 = hand_levels.iter().map(|&lv| lv as i32).sum();
    let primary_hand_level: i32 = hand_levels[primary_hand.idx()] as i32;
    let num_jokers = jokers.len() as i32;
    let diversity_ok = diversity_set_applies(played_cards, scoring_mask);
    let plain_scored = count_plain_scored(played_cards, scoring_mask);
    let cajoling_ok = HandType::mask_contains(contained_mask, HandType::Straight)
        && find_flush_mask(played_cards, 3, rules).is_some();

    let mut discards_recovered = 0i32;

    // Phase 7: PerJoker (left -> right: OnJokerChips -> OnJokerMult -> OnJokerMultMul -> Edition)
    for j in jokers.iter_mut() {
        match j.id {
            // +Mult hand checks
            5 => {
                if HandType::mask_contains(contained_mask, HandType::OnePair) {
                    total_mult += 8.0;
                }
            }
            6 => {
                if HandType::mask_contains(contained_mask, HandType::ThreeOfAKind) {
                    total_mult += 12.0;
                }
            }
            7 => {
                if HandType::mask_contains(contained_mask, HandType::TwoPair) {
                    total_mult += 10.0;
                }
            }
            8 => {
                if HandType::mask_contains(contained_mask, HandType::Straight) {
                    total_mult += 12.0;
                }
            }
            9 => {
                if HandType::mask_contains(contained_mask, HandType::Flush) {
                    total_mult += 10.0;
                }
            }
            // +Chips hand checks
            10 => {
                if HandType::mask_contains(contained_mask, HandType::OnePair) {
                    total_chips += 50.0;
                }
            }
            11 => {
                if HandType::mask_contains(contained_mask, HandType::ThreeOfAKind) {
                    total_chips += 80.0;
                }
            }
            12 => {
                if HandType::mask_contains(contained_mask, HandType::TwoPair) {
                    total_chips += 60.0;
                }
            }
            13 => {
                if HandType::mask_contains(contained_mask, HandType::Straight) {
                    total_chips += 60.0;
                }
            }
            14 => {
                if HandType::mask_contains(contained_mask, HandType::Flush) {
                    total_chips += 60.0;
                }
            }
            16 => total_mult *= j.effective_mult_mul(),
            19 => {
                if HandType::mask_contains(contained_mask, HandType::Flush) {
                    total_mult *= 2.0;
                }
            }
            22 => total_chips += j.chips as f64,
            23 => total_mult *= j.mult_mul,
            24 => total_chips += (25 * (*discards_remaining)) as f64,
            28 => {
                if HandType::mask_contains(contained_mask, HandType::Straight) {
                    j.chips += 15;
                }
                total_chips += j.chips as f64;
            }
            30 => {
                if HandType::mask_contains(contained_mask, HandType::Straight) {
                    total_mult *= 3.0;
                }
            }
            36 => {
                if *discards_remaining >= 2 {
                    total_mult += 15.0;
                }
            }
            37 => total_chips += (25 * zone_stats.chaos_count) as f64,
            38 => total_mult *= j.effective_mult_mul(),
            40 => total_mult += (3 * num_jokers) as f64,
            42 => {
                if hands_remaining == 1 {
                    total_mult *= 3.0;
                }
            }
            44 => {
                let mul = 1.0 + ((zone_stats.insignia_count / 2) as f64) * 0.15;
                total_mult *= mul;
            }
            47 => total_mult *= j.mult_mul,
            50 => {
                // Ouroboros Crown grants pending discards during OnJokerChips!
                if j.round_aux > 0 {
                    let rec = j.round_aux as i32;
                    *discards_remaining += rec;
                    discards_recovered += rec;
                    j.round_aux = 0;
                }
            }
            51 => total_mult += (total_hand_levels * 2) as f64,
            54 => {
                if HandType::mask_contains(contained_mask, HandType::OnePair) {
                    j.mult += 8;
                }
                total_mult += j.mult as f64;
            }
            55 => total_mult *= j.mult_mul,
            56 => {
                // Clean bug fix: Solitary Crown counts current hand's unscored played cards
                total_mult += (4 * unscored_count) as f64;
            }
            58 => {
                total_chips += (20 * j.counter) as f64;
                total_mult *= 1.0 + 0.1 * (j.counter as f64);
            }
            59 => total_chips += (15 * primary_hand_level) as f64,
            60 => {
                if diversity_ok {
                    total_chips += 60.0;
                }
            }
            61 => {
                if cajoling_ok {
                    j.chips += 50;
                }
                total_chips += j.chips as f64;
            }
            62 => {
                if scoring_count == 5 {
                    j.mult += 4;
                }
                total_mult += j.mult as f64;
            }
            63 => {
                if scoring_count == 2 {
                    total_mult += 15.0;
                }
            }
            64 => total_chips += (20 * unscored_count) as f64,
            65 => total_chips += j.chips as f64,
            66 => total_mult *= j.mult_mul,
            67 => {
                // Clean bug fix: Assassin lower bound clamped >= 0
                let missing = (52 - zone_stats.total_active_cards).max(0);
                total_mult += (10 * missing) as f64;
            }
            68 => {
                if lucky_triggers > 0 {
                    j.mult_mul += 0.2 * (lucky_triggers as f64);
                }
                total_mult *= j.mult_mul;
            }
            69 => {
                let mul = 1.0 + (zone_stats.distinct_insignia_count() as f64) * 0.3;
                total_mult *= mul;
            }
            71 => {
                if unscored_count == 2 {
                    j.mult += 10;
                }
                total_mult += j.mult as f64;
            }
            72 => {
                total_chips += (3 * plain_scored) as f64;
                total_mult += (2 * plain_scored) as f64;
            }
            _ => {}
        }

        // Informant's own Edition
        match j.edition {
            Edition::Fear => total_chips += 50.0,
            Edition::Cunning => total_mult += 10.0,
            Edition::Delight => total_mult *= 1.5,
            Edition::None | Edition::Fervour => {}
        }
    }

    // Phase 8 & 9: FinalScore with math.floor
    let final_score = (total_chips * total_mult).floor().max(0.0) as i64;

    PlayOutcome {
        score: final_score,
        primary_hand,
        scoring_count,
        money_gained,
        broken_cards,
        lucky_triggers,
        discards_recovered,
    }
}

/// Fast deterministic / analytical evaluation mode for solver & Pareto candidate extraction.
/// `mode`: 0 = expected, -1 = strict worst-case lower bound, +1 = best-case upper bound.
#[allow(clippy::too_many_arguments)]
fn eval_play_mode(
    played_in: &[Card],
    held_cards: &[Card],
    jokers: &[Informant],
    hand_levels: &[u16; 9],
    hands_remaining: i32,
    discards_remaining: i32,
    zone_stats: ZoneStats,
    rec: RecognizedHand,
    rules: RuleFlags,
    mode: i8,
) -> (f64, f64, f64, f64, i32) {
    let primary_hand = rec.primary_hand;
    let contained_mask = rec.contained_mask;
    let scoring_mask = rec.scoring_mask;
    let scoring_count = rec.scoring_count;
    let unscored_count = (played_in.len() as i32) - (scoring_count as i32);

    let mut played = [Card::new(0, Suit::Rose, 1); 5];
    let n = played_in.len();
    played[..n].copy_from_slice(played_in);

    // Phase 2: Setup
    let mut lv = hand_levels[primary_hand.idx()];
    let mut total_hand_levels: i32 = hand_levels.iter().map(|&x| x as i32).sum();
    let mut fortune_count = 0u8;
    let mut exp_money = 0.0f64;
    let mut growth = 0.0f64;

    for j in jokers {
        match j.id {
            41 => {
                fortune_count += 1;
                growth += 0.25 * 2.5;
                if mode > 0 {
                    lv += 1;
                    total_hand_levels += 1;
                }
            }
            52 => {
                if primary_hand == HandType::TwoPair {
                    growth += 0.8;
                    if (j.counter + 1) % 4 == 0 {
                        lv += 1;
                        total_hand_levels += 1;
                    }
                }
            }
            53 => {
                if primary_hand == HandType::HighCard && j.round_aux == HandType::HighCard as i16 {
                    exp_money += 7.0;
                }
            }
            _ => {}
        }
    }

    // Phase 3: BaseScore (expected mode adds 0.25 * growth_chips/mult per Fortune Crown!)
    let (bc, bm) = hand_base_values(primary_hand, lv);
    let mut total_chips = bc as f64;
    let mut total_mult = bm as f64;
    if mode == 0 && fortune_count > 0 {
        let d = crate::tables::HAND_DEFS[primary_hand.idx()];
        let f = 0.25 * (fortune_count as f64);
        total_chips += f * (d.growth_chips as f64);
        total_mult += f * (d.growth_mult as f64);
    }

    // Phase 4: CardModify
    let mut zs = zone_stats;
    let mut devouring_delta = [0.0f64; 12];
    let mut ouroboros_rec = [0i32; 12];
    let mut horned_plain_mask = 0u8;

    for (ji, j) in jokers.iter().enumerate() {
        match j.id {
            57 => {
                if primary_hand == HandType::HighCard {
                    for i in 0..n {
                        if (scoring_mask & (1 << i)) != 0 && played[i].insignia == Insignia::None {
                            // In min mode, worst insignia is Bind/Morph (0 immediate score);
                            // in max mode, Sacrifice (x2); in expected mode, mark for analytical average.
                            if mode < 0 {
                                played[i].insignia = Insignia::Bind;
                            } else if mode > 0 {
                                played[i].insignia = Insignia::Sacrifice;
                            } else {
                                horned_plain_mask |= 1 << i;
                                // Represent as Morph temporarily so Devouring/Ouroboros see an insignia!
                                played[i].insignia = Insignia::Morph;
                            }
                            zs.add_insignia(played[i].insignia);
                            growth += 1.5;
                        }
                    }
                }
            }
            47 => {
                let mut dev = 0;
                for i in 0..n {
                    if played[i].insignia != Insignia::None {
                        zs.remove_insignia(played[i].insignia);
                        played[i].insignia = Insignia::None;
                        horned_plain_mask &= !(1 << i);
                        dev += 1;
                    }
                }
                if dev > 0 {
                    devouring_delta[ji] = 0.1 * (dev as f64);
                    growth += 4.0 * (dev as f64);
                }
            }
            50 => {
                let cnt = played[..n].iter().filter(|c| c.insignia != Insignia::None).count() as i32;
                let before_pairs = j.counter / 2;
                let after_pairs = (j.counter + cnt) / 2;
                ouroboros_rec[ji] = after_pairs - before_pairs;
            }
            _ => {}
        }
    }

    // Phase 5: PerCard
    let mut card_chips_sum = 0.0f64;
    let mut exp_breaks = 0.0f64;
    let mut exp_face_breaks = 0.0f64;
    let mut exp_lucky_triggers = 0.0f64;

    for i in 0..n {
        if (scoring_mask & (1 << i)) == 0 {
            continue;
        }
        let card = played[i];
        let is_horned_avg = (horned_plain_mask & (1 << i)) != 0;
        let triggers = 1 + card_retrigger_count(card, jokers, rules);

        // Compute per-card deterministic hook contributions for one trigger (non-Chaos)
        // Applied in EXACT left-to-right joker order (respecting +Mult vs #35 Coronation x2!).
        let mut hook_chips = 0.0f64;
        if !card.is_chaos() {
            for j in jokers {
                match j.id {
                    32 if rules.is_card_considered_face(card) => hook_chips += 30.0,
                    46 if card.is_odd() => hook_chips += 31.0,
                    _ => {}
                }
            }
        }
        let apply_card_joker_mult = |mut m: f64| -> f64 {
            if !card.is_chaos() {
                for j in jokers {
                    match j.id {
                        1 if rules.card_matches_suit(card, Suit::Snowflake) => m += 3.0,
                        2 if rules.card_matches_suit(card, Suit::Rose) => m += 3.0,
                        3 if rules.card_matches_suit(card, Suit::Moon) => m += 3.0,
                        4 if rules.card_matches_suit(card, Suit::Feather) => m += 3.0,
                        33 if rules.is_card_considered_face(card) => m += 6.0,
                        35 if card.rank == 12 || card.rank == 13 => m *= 2.0,
                        45 if card.is_even() => m += 4.0,
                        _ => {}
                    }
                }
            }
            m
        };

        let (ed_chips, ed_mult, ed_mul) = match card.edition {
            Edition::Fear => (50.0, 0.0, 1.0),
            Edition::Cunning => (0.0, 10.0, 1.0),
            Edition::Delight => (0.0, 0.0, 1.5),
            Edition::None | Edition::Fervour => (0.0, 0.0, 1.0),
        };

        if is_horned_avg {
            let base_rank_chips = Card::new(card.id, card.suit, card.rank).base_chips() as f64;
            let trig_f = triggers as f64;
            let non_chaos_chips =
                trig_f * (base_rank_chips + ed_chips + hook_chips) + (trig_f * 30.0) / 7.0;
            let chaos_chips = 50.0 + ed_chips;
            card_chips_sum += (7.0 * non_chaos_chips + chaos_chips) / 8.0;
            let mut sum_mult = 0.0f64;
            for ins in 1..=7u8 {
                let mut m = total_mult;
                let mut surv = 1.0f64;
                for _ in 0..triggers {
                    let add = match ins {
                        2 => 4.0,
                        7 => 4.0,
                        _ => 0.0,
                    };
                    let mul = if ins == 4 { 2.0 } else { 1.0 };
                    let after_ed = ((m + add) * mul + ed_mult) * ed_mul;
                    let after_j = apply_card_joker_mult(after_ed);
                    m = (1.0 - surv) * m + surv * after_j;
                    if ins == 4 {
                        surv *= 0.75;
                    }
                }
                sum_mult += m;
            }
            sum_mult += (total_mult + ed_mult) * ed_mul;
            total_mult = sum_mult / 8.0;
            exp_breaks += (1.0 - 0.75f64.powi(triggers as i32)) / 8.0;
            exp_money += (1.4 * trig_f) / 8.0;
            exp_lucky_triggers += (0.27 * trig_f) / 8.0;
            continue;
        }

        let mut surv_prob = 1.0f64;
        for t in 0..triggers {
            let p = if card.insignia == Insignia::Sacrifice {
                if mode < 0 {
                    if t == 0 { 1.0 } else { 0.0 }
                } else if mode > 0 {
                    1.0
                } else {
                    surv_prob
                }
            } else {
                1.0
            };
            if p <= 0.0 {
                break;
            }

            let step_chips = (card.base_chips() as f64) + ed_chips + hook_chips;
            card_chips_sum += p * step_chips;

            let (ins_add, ins_mul) = match card.insignia {
                Insignia::Bellow => (4.0, 1.0),
                Insignia::Sacrifice => (0.0, 2.0),
                Insignia::OpportuneChance => {
                    if mode < 0 {
                        (0.0, 1.0)
                    } else if mode > 0 {
                        exp_money += 20.0;
                        exp_lucky_triggers += 2.0;
                        (20.0, 1.0)
                    } else {
                        exp_money += 1.4;
                        exp_lucky_triggers += 0.27;
                        (4.0, 1.0)
                    }
                }
                _ => (0.0, 1.0),
            };

            // Apply exact card mult order: Insignia -> Edition -> PerCard hooks (left -> right)
            let after_ed = ((total_mult + ins_add) * ins_mul + ed_mult) * ed_mul;
            let new_m = apply_card_joker_mult(after_ed);
            total_mult = (1.0 - p) * total_mult + p * new_m;

            if card.insignia == Insignia::Sacrifice {
                if mode < 0 {
                    exp_breaks += 1.0;
                    if rules.is_card_considered_face(card) {
                        exp_face_breaks += 1.0;
                    }
                    break;
                } else if mode == 0 {
                    let b = surv_prob * 0.25;
                    exp_breaks += b;
                    if rules.is_card_considered_face(card) {
                        exp_face_breaks += b;
                    }
                    surv_prob *= 0.75;
                }
            }
        }
    }
    total_chips += card_chips_sum;

    // Phase 6: PerHeld
    for c in held_cards {
        if c.insignia == Insignia::Lurk {
            total_mult *= 1.5;
        }
    }

    // Phase 7: PerJoker
    let mut cur_discards = discards_remaining;
    let mut total_rec_discards = 0i32;
    let num_jokers = jokers.len() as i32;
    let diversity_ok = diversity_set_applies(&played[..n], scoring_mask);
    let plain_scored = count_plain_scored(&played[..n], scoring_mask);
    let cajoling_ok = HandType::mask_contains(contained_mask, HandType::Straight)
        && find_flush_mask(&played[..n], 3, rules).is_some();

    for (ji, j) in jokers.iter().enumerate() {
        match j.id {
            5 if HandType::mask_contains(contained_mask, HandType::OnePair) => total_mult += 8.0,
            6 if HandType::mask_contains(contained_mask, HandType::ThreeOfAKind) => total_mult += 12.0,
            7 if HandType::mask_contains(contained_mask, HandType::TwoPair) => total_mult += 10.0,
            8 if HandType::mask_contains(contained_mask, HandType::Straight) => total_mult += 12.0,
            9 if HandType::mask_contains(contained_mask, HandType::Flush) => total_mult += 10.0,
            10 if HandType::mask_contains(contained_mask, HandType::OnePair) => total_chips += 50.0,
            11 if HandType::mask_contains(contained_mask, HandType::ThreeOfAKind) => total_chips += 80.0,
            12 if HandType::mask_contains(contained_mask, HandType::TwoPair) => total_chips += 60.0,
            13 if HandType::mask_contains(contained_mask, HandType::Straight) => total_chips += 60.0,
            14 if HandType::mask_contains(contained_mask, HandType::Flush) => total_chips += 60.0,
            16 => total_mult *= j.effective_mult_mul(),
            19 if HandType::mask_contains(contained_mask, HandType::Flush) => total_mult *= 2.0,
            22 => total_chips += j.chips as f64,
            23 => total_mult *= j.mult_mul,
            24 => total_chips += (25 * cur_discards) as f64,
            28 => {
                let inc = if HandType::mask_contains(contained_mask, HandType::Straight) {
                    growth += 1.5;
                    15
                } else {
                    0
                };
                total_chips += (j.chips + inc) as f64;
            }
            30 if HandType::mask_contains(contained_mask, HandType::Straight) => total_mult *= 3.0,
            36 if cur_discards >= 2 => total_mult += 15.0,
            37 => total_chips += (25 * zs.chaos_count) as f64,
            38 => total_mult *= j.effective_mult_mul(),
            40 => total_mult += (3 * num_jokers) as f64,
            42 if hands_remaining == 1 => total_mult *= 3.0,
            44 => total_mult *= 1.0 + ((zs.insignia_count / 2) as f64) * 0.15,
            47 => total_mult *= j.mult_mul + devouring_delta[ji],
            50 => {
                let rec = ouroboros_rec[ji];
                cur_discards += rec;
                total_rec_discards += rec;
            }
            51 => total_mult += (total_hand_levels * 2) as f64,
            54 => {
                let inc = if HandType::mask_contains(contained_mask, HandType::OnePair) {
                    growth += 3.5;
                    8
                } else {
                    0
                };
                total_mult += (j.mult + inc) as f64;
            }
            55 => total_mult *= j.mult_mul,
            56 => total_mult += (4 * unscored_count) as f64,
            58 => {
                total_chips += (20 * j.counter) as f64;
                total_mult *= 1.0 + 0.1 * (j.counter as f64);
            }
            59 => total_chips += (15 * (lv as i32)) as f64,
            60 if diversity_ok => total_chips += 60.0,
            61 => {
                let inc = if cajoling_ok {
                    growth += 2.5;
                    50
                } else {
                    0
                };
                total_chips += (j.chips + inc) as f64;
            }
            62 => {
                let inc = if scoring_count == 5 {
                    growth += 2.5;
                    4
                } else {
                    0
                };
                total_mult += (j.mult + inc) as f64;
            }
            63 if scoring_count == 2 => total_mult += 15.0,
            64 => total_chips += (20 * unscored_count) as f64,
            65 => {
                let inc = 20.0 * exp_breaks;
                growth += 0.5 * exp_breaks;
                total_chips += (j.chips as f64) + inc;
            }
            66 => {
                let inc = 0.3 * exp_face_breaks;
                growth += 5.0 * exp_face_breaks;
                total_mult *= j.mult_mul + inc;
            }
            67 => {
                let missing = (52 - zs.total_active_cards).max(0);
                total_mult += (10 * missing) as f64;
            }
            68 => {
                let inc = 0.2 * exp_lucky_triggers;
                growth += 4.0 * exp_lucky_triggers;
                total_mult *= j.mult_mul + inc;
            }
            69 => total_mult *= 1.0 + (zs.distinct_insignia_count() as f64) * 0.3,
            71 => {
                let inc = if unscored_count == 2 {
                    growth += 4.5;
                    10
                } else {
                    0
                };
                total_mult += (j.mult + inc) as f64;
            }
            72 => {
                total_chips += (3 * plain_scored) as f64;
                total_mult += (2 * plain_scored) as f64;
            }
            _ => {}
        }

        match j.edition {
            Edition::Fear => total_chips += 50.0,
            Edition::Cunning => total_mult += 10.0,
            Edition::Delight => total_mult *= 1.5,
            Edition::None | Edition::Fervour => {}
        }
    }

    let score = (total_chips * total_mult).max(0.0);
    (score, exp_money, exp_breaks, growth, total_rec_discards)
}

/// Fast analytical evaluation for a candidate hand mask (used by exact ordering solver and Pareto generator).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_play_analytical(
    hand: &[Card],
    hand_mask: u16,
    jokers: &[Informant],
    hand_levels: &[u16; 9],
    hands_remaining: i32,
    discards_remaining: i32,
    zone_stats: ZoneStats,
) -> PlayEvaluation {
    let mut played = [Card::new(0, Suit::Rose, 1); 5];
    let mut held = [Card::new(0, Suit::Rose, 1); 16];
    let mut pn = 0usize;
    let mut hn = 0usize;
    let mut held_lurk = 0u8;
    let mut held_bind = 0u8;

    for (i, &c) in hand.iter().enumerate() {
        if (hand_mask & (1 << i)) != 0 {
            played[pn] = c;
            pn += 1;
        } else {
            if c.insignia == Insignia::Lurk {
                held_lurk += 1;
            }
            if c.insignia == Insignia::Bind {
                held_bind += 1;
            }
            held[hn] = c;
            hn += 1;
        }
    }

    let rules = RuleFlags::from_jokers(jokers);
    let rec = recognize_hand(&played[..pn], rules);

    let (exp_s, exp_m, exp_b, growth, rec_disc) = eval_play_mode(
        &played[..pn],
        &held[..hn],
        jokers,
        hand_levels,
        hands_remaining,
        discards_remaining,
        zone_stats,
        rec,
        rules,
        0,
    );

    // Check if there is any stochasticity at all (Fortune #41, Horned #57 on HighCard plain, Sacrifice, Lucky).
    let has_rng = jokers.iter().any(|j| j.id == 41 || (j.id == 57 && rec.primary_hand == HandType::HighCard))
        || (0..pn).any(|i| {
            (rec.scoring_mask & (1 << i)) != 0
                && matches!(
                    played[i].insignia,
                    Insignia::Sacrifice | Insignia::OpportuneChance
                )
        });

    let (min_score, max_score) = if !has_rng {
        let s = exp_s.floor() as i64;
        (s, s)
    } else {
        let (min_s, _, _, _, _) = eval_play_mode(
            &played[..pn],
            &held[..hn],
            jokers,
            hand_levels,
            hands_remaining,
            discards_remaining,
            zone_stats,
            rec,
            rules,
            -1,
        );
        let (max_s, _, _, _, _) = eval_play_mode(
            &played[..pn],
            &held[..hn],
            jokers,
            hand_levels,
            hands_remaining,
            discards_remaining,
            zone_stats,
            rec,
            rules,
            1,
        );
        (min_s.floor() as i64, max_s.floor() as i64)
    };

    PlayEvaluation {
        hand_mask,
        primary_hand: rec.primary_hand,
        scoring_count: rec.scoring_count,
        expected_score: exp_s,
        min_score,
        max_score,
        expected_money: exp_m,
        expected_breaks: exp_b,
        permanent_growth: growth,
        discards_recovered: rec_disc,
        held_lurk_count: held_lurk,
        held_bind_count: held_bind,
    }
}

/// Fast expected score only (used inside the exact Informant ordering solver).
#[allow(clippy::too_many_arguments)]
pub fn eval_expected_score_only(
    played: &[Card],
    held: &[Card],
    jokers: &[Informant],
    hand_levels: &[u16; 9],
    hands_remaining: i32,
    discards_remaining: i32,
    zone_stats: ZoneStats,
    rec: RecognizedHand,
    rules: RuleFlags,
) -> f64 {
    eval_play_mode(
        played,
        held,
        jokers,
        hand_levels,
        hands_remaining,
        discards_remaining,
        zone_stats,
        rec,
        rules,
        0,
    )
    .0
}
