use serde::{Deserialize, Serialize};

use crate::hand::RuleFlags;
use crate::rng::{FastRng, LcgRandom};
use crate::scoring::{execute_play_scoring, PlayOutcome, ZoneStats};
use crate::tables::{
    informant_shop_weight, tier_def, wax_seal_def, EDITION_WEIGHTS, LAGER_MIXED_WEIGHT,
    SHOP_WAX_SEAL_IDS,
};
use crate::types::{
    Action, Card, Character, Edition, HandType, Informant, Insignia, Phase, ShopItem, Suit, Tier,
};

pub const MAX_CONSUMABLE_SLOTS: usize = 2;
pub const INITIAL_REFRESH_COST: i32 = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GameState {
    pub character: Character,
    pub tier: Tier,
    pub base_seed: u64,
    pub rng: LcgRandom,
    pub next_card_id: u16,

    pub phase: Phase,
    pub current_round: u8, // 1..=total_rounds
    pub target_score: i64,
    pub total_score: i64,
    pub max_hand_score: i64,
    pub reached_regular_clear: bool,

    pub money: i32,
    pub hands_remaining: i32,
    pub discards_remaining: i32,
    pub hand_levels: [u16; 9],
    pub total_lagers_drunk: i32,
    pub total_cards_played: i32,
    pub total_cards_discarded: i32,

    pub deck_cards: Vec<Card>,
    pub hand_cards: Vec<Card>,
    pub played_cards: Vec<Card>,
    pub discard_pile: Vec<Card>,
    pub destruct_cards: Vec<Card>,

    pub jokers: Vec<Informant>,
    pub consumables: Vec<u8>, // Wax Seal IDs (max 2)

    pub shop_slots: [ShopItem; 4],
    pub refresh_cost: i32,
    pub shop_refresh_count: i32,
    pub shop_actions_this_visit: u16,
    /// Optional target scaling multiplier for difficulty curriculum (1.0 = canonical).
    pub goal_scale: f64,
}

#[derive(Clone, Debug, Default)]
pub struct StepInfo {
    pub valid: bool,
    pub play_outcome: Option<PlayOutcome>,
    pub round_won: bool,
    pub game_over: bool,
    pub won_run: bool,
}

impl GameState {
    pub fn new(character: Character, tier: Tier, base_seed: u64) -> Self {
        Self::new_with_goal_scale(character, tier, base_seed, 1.0)
    }

    pub fn new_with_goal_scale(
        character: Character,
        tier: Tier,
        base_seed: u64,
        goal_scale: f64,
    ) -> Self {
        let mut deck_cards = Vec::with_capacity(52);
        let mut next_id = 1u16;
        match character {
            Character::Lorin => {
                // 40 cards: ranks 1..=10 across all 4 suits (removes J, Q, K)
                for &suit in &Suit::ALL {
                    for rank in 1..=10u8 {
                        deck_cards.push(Card::new(next_id, suit, rank));
                        next_id += 1;
                    }
                }
            }
            Character::Gratia => {
                // 52 cards: 26 Moon + 26 Feather (no Rose/Snowflake)
                for &suit in &[Suit::Moon, Suit::Moon, Suit::Feather, Suit::Feather] {
                    for rank in 1..=13u8 {
                        deck_cards.push(Card::new(next_id, suit, rank));
                        next_id += 1;
                    }
                }
            }
            _ => {
                for &suit in &Suit::ALL {
                    for rank in 1..=13u8 {
                        deck_cards.push(Card::new(next_id, suit, rank));
                        next_id += 1;
                    }
                }
            }
        }

        let start_money = match character {
            Character::RedRose => 14,
            _ => 4,
        };

        let mut st = Self {
            character,
            tier,
            base_seed,
            rng: LcgRandom::new(base_seed.wrapping_mul(6364136223846793005).wrapping_add(1)),
            next_card_id: next_id,
            phase: Phase::Playing,
            current_round: 1,
            target_score: 0,
            total_score: 0,
            max_hand_score: 0,
            reached_regular_clear: false,
            money: start_money,
            hands_remaining: 4,
            discards_remaining: 4,
            hand_levels: [1; 9],
            total_lagers_drunk: 0,
            total_cards_played: 0,
            total_cards_discarded: 0,
            deck_cards,
            hand_cards: Vec::with_capacity(12),
            played_cards: Vec::with_capacity(24),
            discard_pile: Vec::with_capacity(32),
            destruct_cards: Vec::with_capacity(16),
            jokers: Vec::with_capacity(10),
            consumables: Vec::with_capacity(MAX_CONSUMABLE_SLOTS),
            shop_slots: [ShopItem::Empty; 4],
            refresh_cost: INITIAL_REFRESH_COST,
            shop_refresh_count: 0,
            shop_actions_this_visit: 0,
            goal_scale,
        };
        st.start_round();
        st
    }

    #[inline]
    pub fn tier_def(&self) -> crate::tables::TierDef {
        tier_def(self.tier)
    }

    #[inline]
    pub fn max_joker_slots(&self) -> usize {
        let base: i32 = match self.character {
            Character::Alf => 6,
            Character::Argos => 4,
            _ => 5,
        };
        let neg: i32 = self
            .jokers
            .iter()
            .filter(|j| j.edition == Edition::Fervour)
            .count() as i32;
        (base + neg).max(1) as usize
    }

    #[inline]
    pub fn hand_limit(&self) -> usize {
        let mut lim: i32 = match self.character {
            Character::Argos => 10,
            _ => 8,
        };
        for j in &self.jokers {
            match j.id {
                21 => lim -= 1, // The Deal
                48 => lim += 1, // The Privileged
                70 => lim += 2, // Miser
                _ => {}
            }
        }
        lim.max(1) as usize
    }

    #[inline]
    pub fn max_hands_per_round(&self) -> i32 {
        let mut h: i32 = match self.character {
            Character::Alf => 3,
            _ => 4,
        };
        for j in &self.jokers {
            if j.id == 70 {
                h -= 1; // Miser
            }
        }
        h.max(1)
    }

    #[inline]
    pub fn max_discards_per_round(&self) -> i32 {
        let mut d: i32 = 4;
        if self.tier_def().blue_notes {
            d -= 1;
        }
        for j in &self.jokers {
            match j.id {
                21 => d += 3, // The Deal
                49 => d += 1, // The Fastidious
                _ => {}
            }
        }
        d.max(0)
    }

    #[inline]
    pub fn rule_flags(&self) -> RuleFlags {
        RuleFlags::from_jokers(&self.jokers)
    }

    #[inline]
    pub fn zone_stats(&self) -> ZoneStats {
        ZoneStats::compute([
            &self.deck_cards,
            &self.hand_cards,
            &self.played_cards,
            &self.discard_pile,
        ])
    }

    pub fn round_goal(&self, round: u8) -> i64 {
        let td = self.tier_def();
        let idx = (round.saturating_sub(1) as usize).min(td.goals.len() - 1);
        let raw = td.goals[idx];
        if (self.goal_scale - 1.0).abs() < 1e-9 {
            raw
        } else {
            ((raw as f64) * self.goal_scale).round().max(50.0) as i64
        }
    }

    pub fn sort_hand_cards(&mut self) {
        // Default Rank priority: Rank weight desc (A=14..2=2), Suit asc (1..4), Buff desc, Edition desc, id asc
        self.hand_cards.sort_by(|a, b| {
            b.sort_rank_weight()
                .cmp(&a.sort_rank_weight())
                .then_with(|| (a.suit as u8).cmp(&(b.suit as u8)))
                .then_with(|| (b.insignia as u8).cmp(&(a.insignia as u8)))
                .then_with(|| (b.edition as u8).cmp(&(a.edition as u8)))
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    pub fn refill_hand(&mut self) {
        let lim = self.hand_limit();
        while self.hand_cards.len() < lim {
            if let Some(c) = self.deck_cards.pop() {
                self.hand_cards.push(c);
            } else {
                break;
            }
        }
        self.sort_hand_cards();
    }

    /// Add a card to deck_cards and notify #38 The Benevolent (clean fix: counter properly tracked).
    fn add_card_to_deck(&mut self, card: Card) {
        self.deck_cards.push(card);
        for j in &mut self.jokers {
            if j.id == 38 {
                j.counter += 1;
            }
        }
    }

    /// Start current_round: reset round state, trigger OnRoundStart, deterministic Fisher-Yates shuffle, draw hand.
    pub fn start_round(&mut self) {
        self.phase = Phase::Playing;
        self.total_score = 0;
        self.target_score = self.round_goal(self.current_round);

        // OnRoundStart for Informants
        let mut summon_chaos_count = 0usize;
        for j in &mut self.jokers {
            match j.id {
                39 => summon_chaos_count += 1, // Chaos Summoner
                50 => {
                    j.counter = 0;
                    j.round_aux = 0;
                }
                53 => {
                    j.round_aux = -1; // reset LastHandType
                }
                55 => {
                    // CLEAN BUG FIX: Double Dealer resets AddMoney & hands_played at round start!
                    j.round_flag = false;
                    j.round_aux = 0;
                }
                _ => {}
            }
        }
        for _ in 0..summon_chaos_count {
            let suit = Suit::from_u8(self.rng.random_int_1_to(4) as u8);
            let rank = self.rng.random_int_1_to(13) as u8;
            let mut card = Card::new(self.next_card_id, suit, rank);
            self.next_card_id = self.next_card_id.wrapping_add(1);
            card.insignia = Insignia::Chaos;
            self.add_card_to_deck(card);
        }

        self.hands_remaining = self.max_hands_per_round();
        self.discards_remaining = self.max_discards_per_round();

        // Deterministic round shuffle
        let mut shuffle_rng = LcgRandom::for_round(self.base_seed, self.current_round as u32);
        shuffle_rng.shuffle(&mut self.deck_cards);

        self.refill_hand();
    }

    /// Fair-information determinization for SO-ISMCTS:
    /// Preserves exact observable state (including unordered deck composition) while randomly
    /// shuffling `deck_cards` and replacing RNG state so the search NEVER peeks at true deck order or seed!
    pub fn determinize_for_mcts(&self, mcts_rng: &mut FastRng) -> Self {
        let mut cloned = self.clone();
        // Sort deck_cards canonically before shuffling so no bit of original order leaks!
        cloned.deck_cards.sort_by_key(|c| c.id);
        mcts_rng.shuffle(&mut cloned.deck_cards);
        // Replace both base_seed and rng with fresh MCTS randomness
        let new_seed = (mcts_rng.next_u64() % (LcgRandom::MOD - 1)) + 1;
        cloned.base_seed = new_seed;
        cloned.rng = LcgRandom::new(mcts_rng.next_u64() % LcgRandom::MOD);
        cloned
    }

    /// EndRound settlement, rewards, interest, advance round or enter Shop / Win.
    fn end_round(&mut self) -> bool {
        let td = self.tier_def();

        // 1. Settle Bind (GoldCard) in remaining hand_cards
        let mut gold_card_reward = 0i32;
        for c in &self.hand_cards {
            if c.insignia == Insignia::Bind {
                gold_card_reward += 3;
            }
        }

        // 2. ReturnCards: non-broken -> deck_cards, broken -> destruct_cards
        for c in self
            .hand_cards
            .drain(..)
            .chain(self.played_cards.drain(..))
            .chain(self.discard_pile.drain(..))
        {
            if c.is_broken {
                self.destruct_cards.push(c);
            } else {
                self.deck_cards.push(c);
            }
        }

        // 3. OnRoundEnd for Informants
        let mut joker_reward = 0i32;
        for j in &mut self.jokers {
            match j.id {
                17 => joker_reward += 4,                       // Silverium Insight
                23 => {
                    if self.discards_remaining >= 3 {
                        j.mult_mul += 0.3;                     // Austerity
                    }
                }
                43 => joker_reward += self.total_lagers_drunk, // Professional Quaffer
                50 => {
                    j.counter = 0;
                    j.round_aux = 0;
                }
                53 => {
                    j.round_aux = -1;
                }
                55 => {
                    // Double Dealer: OTK -> +0.1x, else AddMoney (+3 info on settle)
                    if j.round_aux <= 1 {
                        j.mult_mul += 0.1;
                        j.round_flag = false;
                    } else {
                        j.round_flag = true;
                        joker_reward += 3;
                    }
                }
                _ => {}
            }
        }

        // 4. CalcBlindReward
        let round_bonus = td.round_reward;
        let left_hands_bonus = self.hands_remaining.max(0);
        let interest = if self.character == Character::Bentham {
            0
        } else {
            ((self.money + gold_card_reward) / 5).clamp(0, 5)
        };
        let player_effect_bonus = if self.character == Character::Bentham {
            self.hands_remaining.max(0) + self.discards_remaining.max(0)
        } else {
            0
        };

        self.money +=
            gold_card_reward + round_bonus + left_hands_bonus + interest + player_effect_bonus + joker_reward;

        if self.current_round >= td.regular_clear_round {
            self.reached_regular_clear = true;
        }

        if self.current_round >= td.total_rounds {
            self.phase = Phase::Won;
            return true;
        }

        self.current_round += 1;
        self.enter_shop();
        false
    }

    /// Enter Table Service shop for next round.
    pub fn enter_shop(&mut self) {
        self.phase = Phase::Shop;
        self.refresh_cost = INITIAL_REFRESH_COST;
        self.shop_actions_this_visit = 0;
        self.roll_shop_slots();
    }

    fn roll_edition(&mut self) -> Edition {
        let r = self.rng.random_int_1_to(10000);
        let mut acc = 0u32;
        for &(ed, w) in &EDITION_WEIGHTS {
            acc += w;
            if r <= acc {
                return ed;
            }
        }
        Edition::None
    }

    fn roll_fate(&mut self) -> bool {
        let bps = self.tier_def().fate_bps;
        bps > 0 && self.rng.random_int_1_to(10000) <= bps
    }

    fn is_informant_excluded(&self, id: u8, rolled_ids: &[u8]) -> bool {
        self.jokers.iter().any(|j| j.id == id) || rolled_ids.contains(&id)
    }

    fn roll_mixed_slot(&mut self, rolled_ids: &mut Vec<u8>) -> ShopItem {
        // Compute total weight excluding owned & already-rolled Informants
        let mut total_w = 0u32;
        for id in 1..=72u8 {
            if !self.is_informant_excluded(id, rolled_ids) {
                total_w += informant_shop_weight(id);
            }
        }
        total_w += 9 * LAGER_MIXED_WEIGHT;
        for &wid in &SHOP_WAX_SEAL_IDS {
            total_w += wax_seal_def(wid).mixed_weight;
        }

        let r = self.rng.random_int_1_to(total_w);
        let mut acc = 0u32;

        for id in 1..=72u8 {
            if !self.is_informant_excluded(id, rolled_ids) {
                acc += informant_shop_weight(id);
                if r <= acc {
                    rolled_ids.push(id);
                    let edition = self.roll_edition();
                    let is_fate = self.roll_fate();
                    return ShopItem::Informant {
                        id,
                        edition,
                        is_fate,
                    };
                }
            }
        }

        for &h in &HandType::ALL {
            acc += LAGER_MIXED_WEIGHT;
            if r <= acc {
                return ShopItem::Lager { hand: h };
            }
        }

        for &wid in &SHOP_WAX_SEAL_IDS {
            acc += wax_seal_def(wid).mixed_weight;
            if r <= acc {
                return ShopItem::WaxSeal { id: wid };
            }
        }

        ShopItem::Lager {
            hand: HandType::HighCard,
        }
    }

    fn roll_dedicated_lager(&mut self) -> ShopItem {
        let idx = self.rng.next_usize(9);
        ShopItem::Lager {
            hand: HandType::from_idx(idx),
        }
    }

    fn roll_dedicated_wax_seal(&mut self) -> ShopItem {
        let r = self.rng.random_int_1_to(10000);
        let mut acc = 0u32;
        for &wid in &SHOP_WAX_SEAL_IDS {
            acc += wax_seal_def(wid).dedicated_weight;
            if r <= acc {
                return ShopItem::WaxSeal { id: wid };
            }
        }
        ShopItem::WaxSeal { id: 18 }
    }

    pub fn roll_shop_slots(&mut self) {
        let mut rolled_ids = Vec::with_capacity(2);
        self.shop_slots[0] = self.roll_mixed_slot(&mut rolled_ids);
        self.shop_slots[1] = self.roll_mixed_slot(&mut rolled_ids);
        self.shop_slots[2] = self.roll_dedicated_lager();
        self.shop_slots[3] = self.roll_dedicated_wax_seal();
    }

    /// Check if buying a specific shop slot is currently legal (clean bug fix: checks slots BEFORE deducting money!).
    pub fn can_buy_shop_slot(&self, slot: usize) -> bool {
        if self.phase != Phase::Shop || slot >= 4 {
            return false;
        }
        let item = self.shop_slots[slot];
        if item.is_empty() || self.money < item.buy_price() {
            return false;
        }
        match item {
            ShopItem::Empty => false,
            ShopItem::Informant { id, edition, .. } => {
                // Cannot own duplicate Informant ID; Fervour (Negative) can be bought even at full slots!
                if self.jokers.iter().any(|j| j.id == id) {
                    return false;
                }
                edition == Edition::Fervour || self.jokers.len() < self.max_joker_slots()
            }
            ShopItem::Lager { .. } => true,
            ShopItem::WaxSeal { .. } => self.consumables.len() < MAX_CONSUMABLE_SLOTS,
        }
    }

    /// Check whether using consumable at `slot` with `target_mask` is valid in current phase.
    pub fn can_use_wax_seal(&self, slot: usize, target_mask: u16) -> bool {
        if !matches!(self.phase, Phase::Playing | Phase::Shop) || slot >= self.consumables.len() {
            return false;
        }
        let wid = self.consumables[slot];
        let def = wax_seal_def(wid);
        if def.max_targets == 0 {
            // Targetless (#4 Data Leak): allowed in BOTH Shop and Playing!
            return target_mask == 0;
        }
        // Card-targeting Wax Seals: allowed in Playing phase ONLY!
        if self.phase != Phase::Playing {
            return false;
        }
        let n = self.hand_cards.len();
        if n == 0 || (target_mask >> n) != 0 {
            return false;
        }
        let cnt = target_mask.count_ones() as u8;
        cnt >= def.min_targets && cnt <= def.max_targets
    }

    /// Execute one action. Returns `StepInfo`.
    pub fn step(&mut self, action: Action) -> StepInfo {
        let mut info = StepInfo::default();
        if matches!(self.phase, Phase::Won | Phase::Lost) {
            info.game_over = true;
            info.won_run = self.phase == Phase::Won;
            return info;
        }

        match action {
            Action::Play(mask) => {
                if self.phase != Phase::Playing || self.hands_remaining <= 0 {
                    return info;
                }
                let n = self.hand_cards.len();
                let cnt = mask.count_ones();
                if cnt == 0 || cnt > 5 || (mask >> n) != 0 {
                    return info;
                }
                info.valid = true;

                let mut played = Vec::with_capacity(5);
                let mut held = Vec::with_capacity(n);
                for (i, &c) in self.hand_cards.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        played.push(c);
                    } else {
                        held.push(c);
                    }
                }

                let zone_stats = self.zone_stats();
                let outcome = execute_play_scoring(
                    &mut played,
                    &held,
                    &mut self.jokers,
                    &mut self.hand_levels,
                    self.hands_remaining,
                    &mut self.discards_remaining,
                    &mut self.money,
                    zone_stats,
                    &mut self.rng,
                );

                self.hand_cards = held;
                self.total_cards_played += played.len() as i32;
                self.played_cards.extend(played);
                self.hands_remaining -= 1;
                if outcome.score > self.max_hand_score {
                    self.max_hand_score = outcome.score;
                }
                self.total_score += outcome.score;
                info.play_outcome = Some(outcome);

                if self.total_score >= self.target_score {
                    info.round_won = true;
                    let won_run = self.end_round();
                    if won_run {
                        info.game_over = true;
                        info.won_run = true;
                    }
                } else if self.hands_remaining <= 0
                    || (self.deck_cards.is_empty() && self.hand_cards.is_empty())
                {
                    self.phase = Phase::Lost;
                    info.game_over = true;
                    info.won_run = false;
                } else {
                    self.refill_hand();
                }
            }

            Action::Discard(mask) => {
                if self.phase != Phase::Playing || self.discards_remaining <= 0 {
                    return info;
                }
                let n = self.hand_cards.len();
                let cnt = mask.count_ones();
                if cnt == 0 || cnt > 5 || (mask >> n) != 0 {
                    return info;
                }
                info.valid = true;

                let mut discarded = Vec::with_capacity(5);
                let mut kept = Vec::with_capacity(n);
                for (i, &c) in self.hand_cards.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        discarded.push(c);
                    } else {
                        kept.push(c);
                    }
                }
                self.hand_cards = kept;
                self.total_cards_discarded += discarded.len() as i32;
                self.discards_remaining -= 1;
                self.discard_pile.extend_from_slice(&discarded);

                // Exact Lua order: RefillHand FIRST, THEN OnDiscard Informants!
                self.refill_hand();

                let rules = self.rule_flags();
                let face_count = discarded
                    .iter()
                    .filter(|&&c| rules.is_card_considered_face(c))
                    .count() as i32;
                let insignia_count = discarded
                    .iter()
                    .filter(|c| c.insignia != Insignia::None)
                    .count();

                for j in &mut self.jokers {
                    match j.id {
                        22 => j.chips += 5 * face_count, // Betrayal
                        25 => {
                            if insignia_count >= 2 {
                                self.money += 5; // Commoner's Chronicle
                            }
                        }
                        _ => {}
                    }
                }

                // Check deck+hand exhaustion after discard
                if self.deck_cards.is_empty() && self.hand_cards.is_empty() {
                    self.phase = Phase::Lost;
                    info.game_over = true;
                    info.won_run = false;
                }
            }

            Action::UseWaxSeal { slot, target_mask } => {
                let s = slot as usize;
                if !self.can_use_wax_seal(s, target_mask) {
                    return info;
                }
                info.valid = true;
                let wid = self.consumables.remove(s);
                if self.phase == Phase::Shop {
                    self.shop_actions_this_visit = self.shop_actions_this_visit.saturating_add(1);
                }

                let rules = self.rule_flags();
                match wid {
                    1 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Bellow;
                            }
                        }
                    }
                    2 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Seize;
                            }
                        }
                    }
                    3 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Morph;
                            }
                        }
                    }
                    4 => {
                        // Data Leak: +min(money, 20)
                        let gain = self.money.clamp(0, 20);
                        self.money += gain;
                    }
                    5 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.suit = Suit::Snowflake;
                            }
                        }
                        self.sort_hand_cards();
                    }
                    6 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.suit = Suit::Feather;
                            }
                        }
                        self.sort_hand_cards();
                    }
                    7 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.suit = Suit::Rose;
                            }
                        }
                        self.sort_hand_cards();
                    }
                    8 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.suit = Suit::Moon;
                            }
                        }
                        self.sort_hand_cards();
                    }
                    9 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Chaos;
                            }
                        }
                    }
                    10 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Lurk;
                            }
                        }
                    }
                    11 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Sacrifice;
                            }
                        }
                    }
                    12 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::Bind;
                            }
                        }
                    }
                    13 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.edition = Edition::Fear;
                            }
                        }
                    }
                    14 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.edition = Edition::Cunning;
                            }
                        }
                    }
                    15 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.edition = Edition::Delight;
                            }
                        }
                    }
                    17 => {
                        for (i, c) in self.hand_cards.iter_mut().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                c.insignia = Insignia::OpportuneChance;
                            }
                        }
                    }
                    18 => {
                        // Decay: move selected hand card(s) to DestructCards; does NOT auto-redraw!
                        let mut destroyed_total = 0i32;
                        let mut destroyed_faces = 0i32;
                        let mut kept = Vec::with_capacity(self.hand_cards.len());
                        for (i, &c) in self.hand_cards.iter().enumerate() {
                            if (target_mask & (1 << i)) != 0 {
                                destroyed_total += 1;
                                if rules.is_card_considered_face(c) {
                                    destroyed_faces += 1;
                                }
                                self.destruct_cards.push(c);
                            } else {
                                kept.push(c);
                            }
                        }
                        self.hand_cards = kept;
                        // Notify #65 Thief and #66 Spy
                        for j in &mut self.jokers {
                            match j.id {
                                65 => j.chips += 20 * destroyed_total,
                                66 => j.mult_mul += 0.3 * (destroyed_faces as f64),
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }

                // OnItemUsed -> #16 Wax Collector
                for j in &mut self.jokers {
                    if j.id == 16 {
                        j.counter += 1;
                    }
                }

                // Check deck+hand exhaustion if Decay emptied hand & deck is empty
                if self.phase == Phase::Playing
                    && self.deck_cards.is_empty()
                    && self.hand_cards.is_empty()
                {
                    self.phase = Phase::Lost;
                    info.game_over = true;
                    info.won_run = false;
                }
            }

            Action::SellInformant(idx) => {
                let i = idx as usize;
                if !matches!(self.phase, Phase::Playing | Phase::Shop) || i >= self.jokers.len() {
                    return info;
                }
                if self.jokers[i].is_fate {
                    return info; // Fate informants cannot be sold!
                }
                info.valid = true;
                if self.phase == Phase::Shop {
                    self.shop_actions_this_visit = self.shop_actions_this_visit.saturating_add(1);
                }
                let removed = self.jokers.remove(i);
                self.money += removed.sell_price();

                // OnRemoveFromHand modifiers during Playing phase
                if self.phase == Phase::Playing {
                    match removed.id {
                        21 => {
                            // The Deal: restore limit (+1), reduce discards (-3), refill hand
                            self.discards_remaining = (self.discards_remaining - 3).max(0);
                            self.refill_hand();
                        }
                        49 => {
                            self.discards_remaining = (self.discards_remaining - 1).max(0);
                        }
                        70 => {
                            // Miser: HandsPerRound restored (+1)
                            self.hands_remaining += 1;
                        }
                        _ => {}
                    }
                }
            }

            Action::SellWaxSeal(slot) => {
                let s = slot as usize;
                if !matches!(self.phase, Phase::Playing | Phase::Shop)
                    || s >= self.consumables.len()
                {
                    return info;
                }
                info.valid = true;
                if self.phase == Phase::Shop {
                    self.shop_actions_this_visit = self.shop_actions_this_visit.saturating_add(1);
                }
                let wid = self.consumables.remove(s);
                self.money += wax_seal_def(wid).sell;
            }

            Action::SwapInformants(a, b) => {
                let ia = a as usize;
                let ib = b as usize;
                if ia < self.jokers.len() && ib < self.jokers.len() && ia != ib {
                    self.jokers.swap(ia, ib);
                    info.valid = true;
                }
            }

            Action::BuyShop(slot) => {
                let s = slot as usize;
                if !self.can_buy_shop_slot(s) {
                    return info;
                }
                info.valid = true;
                self.shop_actions_this_visit = self.shop_actions_this_visit.saturating_add(1);
                let item = self.shop_slots[s];
                self.money -= item.buy_price();
                self.shop_slots[s] = ShopItem::Empty;

                match item {
                    ShopItem::Informant {
                        id,
                        edition,
                        is_fate,
                    } => {
                        self.jokers.push(Informant::new(id, edition, is_fate));
                    }
                    ShopItem::Lager { hand } => {
                        self.hand_levels[hand.idx()] =
                            self.hand_levels[hand.idx()].saturating_add(1);
                        self.total_lagers_drunk += 1;
                    }
                    ShopItem::WaxSeal { id } => {
                        self.consumables.push(id);
                    }
                    ShopItem::Empty => {}
                }
            }

            Action::RefreshShop => {
                if self.phase != Phase::Shop || self.money < self.refresh_cost {
                    return info;
                }
                info.valid = true;
                self.shop_actions_this_visit = self.shop_actions_this_visit.saturating_add(1);
                self.money -= self.refresh_cost;
                self.refresh_cost += 1;
                // CLEAN BUG FIX: RefreshShopManual properly increments ShopRefreshCount & #58 Refreshing Approach!
                self.shop_refresh_count += 1;
                for j in &mut self.jokers {
                    if j.id == 58 {
                        j.counter += 1;
                    }
                }
                self.roll_shop_slots();
            }

            Action::LeaveShop => {
                if self.phase != Phase::Shop {
                    return info;
                }
                info.valid = true;
                self.start_round();
            }
        }

        info
    }
}
