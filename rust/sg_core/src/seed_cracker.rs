//! Parallel exact seed reverse-engineer for Scarlet Gambit's `lc_B_LCGRandom` Fisher-Yates shuffle.
//!
//! Two built-in profiles:
//! - `ShuffleProfile::live_lua()`: Verified 1:1 against `assets/lua` (`lc_B_LCGRandom.lua`,
//!   `lc_B_GameManager.lua`, `lc_B_Poker.lua`) AND cracked live recording `assets/video.mp4`
//!   (`BaseSeed = 455532886`, exact match on R1 10+4+2 = 16/16 cards AND R2 10/10 cards):
//!   - Suit order: `[Moon(Spades), Rose(Hearts), Snowflake(Diamonds), Feather(Clubs)]` (Lua 1..4)
//!   - `RngMode::FloatMod`: `math.floor((next_state / 2147483647.0) * max)`
//!   - Backward Fisher-Yates (`for i = #deck, 2, -1`), pop from back (`table.remove(deck)`)
//!   - Round 1 applies `ShuffleDeck()` **3×** (`Start` + `Query` + `LeaveShop`), Round 2+ **2×**
//! - `ShuffleProfile::canonical()`: Matches `sg_core::rng::LcgRandom` + `GameState::new` simulator
//!   (`Suit::ALL`, `RngMode::Mod`, `shuffle_count = 1`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::rng::LcgRandom;
use crate::types::{Card, Character, Suit};

pub const DEFAULT_ROUND_MUL: u64 = 2_654_435_761;
pub const MOD_2P31: u64 = 2_147_483_648;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RankOrder {
    Asc1To13,  // A, 2, 3, ..., K
    Desc13To1, // K, Q, J, ..., A
    Asc2ToAce, // 2, 3, ..., K, A
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RngMode {
    /// `(next_state % max)` — exact match for `sg_core::rng::LcgRandom`.
    Mod,
    /// `floor((next_state / mod) * max)` — exact match for Lua `lc_B_LCGRandom:randomInt`.
    FloatMod,
    /// `(s * mul + inc) & 0x7fff_ffff` modulo `2^31`, then `% max`.
    Mod2p31,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShuffleDir {
    /// `for i = n-1 down to 1: j = pick(i+1); swap(i, j)`
    Backward,
    /// `for i = 0 up to n-2: j = i + pick(n-i); swap(i, j)`
    Forward,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShuffleProfile {
    pub suit_order: [Suit; 4],
    pub rank_order: RankOrder,
    pub suit_outer: bool,
    pub rng_mode: RngMode,
    pub shuffle_dir: ShuffleDir,
    pub draw_from_back: bool,
    /// How many times `ShuffleDeck()` is called consecutively with the same `roundSeed`.
    pub shuffle_count: usize,
    pub lcg_mul: u64,
    pub lcg_inc: u64,
    pub lcg_mod: u64,
    pub round_mul: u64,
    pub round_num: u32,
}

impl ShuffleProfile {
    /// Exact match for `sg_core::rng::LcgRandom` + `GameState::new` simulator.
    pub fn canonical() -> Self {
        Self {
            suit_order: Suit::ALL, // [Rose, Feather, Snowflake, Moon]
            rank_order: RankOrder::Asc1To13,
            suit_outer: true,
            rng_mode: RngMode::Mod,
            shuffle_dir: ShuffleDir::Backward,
            draw_from_back: true,
            shuffle_count: 1,
            lcg_mul: LcgRandom::MUL,
            lcg_inc: LcgRandom::INC,
            lcg_mod: LcgRandom::MOD,
            round_mul: DEFAULT_ROUND_MUL,
            round_num: 1,
        }
    }

    /// Exact match for live Scarlet Gambit Lua 5.4 (`assets/lua`, verified on `assets/video.mp4`).
    /// Note: Round 1 calls `ShuffleDeck()` 3× (`P^3`); Round 2+ calls it 2× (`P^2`).
    pub fn live_lua(shuffle_count: usize) -> Self {
        Self {
            // `lc_B_Poker.lua`: 1=黑桃(Spades/Moon), 2=红桃(Hearts/Rose), 3=方块(Diamonds/Snowflake), 4=梅花(Clubs/Feather)
            suit_order: [Suit::Moon, Suit::Rose, Suit::Snowflake, Suit::Feather],
            rank_order: RankOrder::Asc1To13,
            suit_outer: true,
            rng_mode: RngMode::FloatMod,
            shuffle_dir: ShuffleDir::Backward,
            draw_from_back: true,
            shuffle_count: shuffle_count.max(1),
            lcg_mul: LcgRandom::MUL,
            lcg_inc: LcgRandom::INC,
            lcg_mod: LcgRandom::MOD,
            round_mul: DEFAULT_ROUND_MUL,
            round_num: 1,
        }
    }

    #[inline]
    pub fn effective_mod(&self) -> u64 {
        match self.rng_mode {
            RngMode::Mod2p31 => MOD_2P31,
            _ => self.lcg_mod,
        }
    }

    #[inline]
    pub fn step_lcg(&self, s: u64) -> u64 {
        match self.rng_mode {
            RngMode::Mod2p31 => {
                s.wrapping_mul(self.lcg_mul).wrapping_add(self.lcg_inc) & 0x7fff_ffff
            }
            _ => (s.wrapping_mul(self.lcg_mul).wrapping_add(self.lcg_inc)) % self.lcg_mod,
        }
    }

    #[inline]
    pub fn pick(&self, s: u64, max: u64) -> usize {
        match self.rng_mode {
            RngMode::Mod | RngMode::Mod2p31 => (s % max) as usize,
            RngMode::FloatMod => (((s as f64) / (self.lcg_mod as f64)) * (max as f64)).floor() as usize,
        }
    }

    #[inline]
    pub fn round_seed(&self, base_seed: u64, round_num: u32) -> u64 {
        let m = self.effective_mod();
        base_seed
            .wrapping_mul(self.round_mul)
            .wrapping_add(round_num as u64)
            % m
    }

    /// True when the first `k` LCG outputs directly select the first `k` drawn cards (for 1× shuffle).
    #[inline]
    pub fn is_aligned(&self) -> bool {
        matches!(
            (self.shuffle_dir, self.draw_from_back),
            (ShuffleDir::Backward, true) | (ShuffleDir::Forward, false)
        )
    }

    pub fn build_initial_deck(&self, character: Character) -> Vec<Card> {
        let mut deck = Vec::with_capacity(52);
        let mut next_id = 1u16;
        let ranks_full: [u8; 13] = match self.rank_order {
            RankOrder::Asc1To13 => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            RankOrder::Desc13To1 => [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            RankOrder::Asc2ToAce => [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1],
        };
        let ranks_lorin: Vec<u8> = ranks_full.iter().copied().filter(|&r| r <= 10).collect();

        match character {
            Character::Lorin => {
                if self.suit_outer {
                    for &suit in &self.suit_order {
                        for &rank in &ranks_lorin {
                            deck.push(Card::new(next_id, suit, rank));
                            next_id += 1;
                        }
                    }
                } else {
                    for &rank in &ranks_lorin {
                        for &suit in &self.suit_order {
                            deck.push(Card::new(next_id, suit, rank));
                            next_id += 1;
                        }
                    }
                }
            }
            Character::Gratia => {
                // Canonical Gratia deck: 26 Moon + 26 Feather (no Rose/Snowflake)
                for &suit in &[Suit::Moon, Suit::Moon, Suit::Feather, Suit::Feather] {
                    for &rank in &ranks_full {
                        deck.push(Card::new(next_id, suit, rank));
                        next_id += 1;
                    }
                }
            }
            _ => {
                if self.suit_outer {
                    for &suit in &self.suit_order {
                        for &rank in &ranks_full {
                            deck.push(Card::new(next_id, suit, rank));
                            next_id += 1;
                        }
                    }
                } else {
                    for &rank in &ranks_full {
                        for &suit in &self.suit_order {
                            deck.push(Card::new(next_id, suit, rank));
                            next_id += 1;
                        }
                    }
                }
            }
        }
        deck
    }

    /// Shuffle deck in-place `times` times with the same `roundSeed` and return cards in draw order.
    pub fn shuffle_draw_order_n(
        &self,
        deck: &mut [Card],
        base_seed: u64,
        round_num: u32,
        times: usize,
    ) -> Vec<Card> {
        let round_seed = self.round_seed(base_seed, round_num);
        let n = deck.len();
        if n > 1 {
            for _ in 0..times.max(1) {
                let mut s = round_seed;
                match self.shuffle_dir {
                    ShuffleDir::Backward => {
                        for i in (1..n).rev() {
                            s = self.step_lcg(s);
                            let j = self.pick(s, (i + 1) as u64);
                            deck.swap(i, j);
                        }
                    }
                    ShuffleDir::Forward => {
                        for i in 0..(n - 1) {
                            s = self.step_lcg(s);
                            let j = i + self.pick(s, (n - i) as u64);
                            deck.swap(i, j);
                        }
                    }
                }
            }
        }
        if self.draw_from_back {
            deck.iter().rev().copied().collect()
        } else {
            deck.to_vec()
        }
    }

    /// Shuffle deck using `self.shuffle_count` and return cards in draw order (index 0 = first drawn).
    pub fn shuffle_draw_order(&self, deck: &mut [Card], base_seed: u64, round_num: u32) -> Vec<Card> {
        self.shuffle_draw_order_n(deck, base_seed, round_num, self.shuffle_count)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoundPrediction {
    pub round_num: u32,
    pub opening_hand: Vec<(u8, u8)>, // sorted like UI (suit, rank)
    pub draw_order: Vec<(u8, u8)>,   // remaining deck cards in exact draw order
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeedMatch {
    pub base_seed: u64,
    /// Equivalent `uint32` seed mapping to the exact same `round_seed` mod `2^31 - 1`, if any.
    pub alt_u32_seed: Option<u64>,
    pub round_seed: u64,
    /// Which `ShuffleDeck()` multiplicity (`1`, `2`, `3`, ...) matched this candidate.
    pub shuffle_count: usize,
    /// Remaining cards in the cracked round's deck, in exact draw order (index 0 = next drawn).
    pub draw_order: Vec<(u8, u8)>,
    /// Full deck order of the cracked round from first drawn card to last.
    pub full_round_order: Vec<(u8, u8)>,
    /// Predicted opening hands & draw orders for subsequent rounds (assuming unchanged deck order).
    pub next_rounds: Vec<RoundPrediction>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrackResult {
    pub matches: Vec<SeedMatch>,
    pub elapsed_ms: f64,
    pub searched_space: u64,
    pub truncated: bool,
    pub hand_size: usize,
    pub known_cards: usize,
    pub extra_draw_batches: usize,
    pub shuffle_counts: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
struct LinearInverse {
    m: u64,
    mul_inv: u64,
    round_mul_inv: u64,
    can_invert: bool,
}

fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % m as u128) as u64;
        }
        base = ((base as u128 * base as u128) % m as u128) as u64;
        exp >>= 1;
    }
    res
}

fn extended_gcd(a: i128, b: i128) -> (i128, i128, i128) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = extended_gcd(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

fn mod_inv_general(a: u64, m: u64) -> Option<u64> {
    let a = a % m;
    if m == LcgRandom::MOD {
        if a == 0 {
            return None;
        }
        return Some(mod_pow(a, m - 2, m));
    }
    let (g, x, _) = extended_gcd(a as i128, m as i128);
    if g != 1 {
        return None;
    }
    Some(((x % m as i128 + m as i128) % m as i128) as u64)
}

impl LinearInverse {
    fn new(profile: &ShuffleProfile) -> Self {
        let m = profile.effective_mod();
        let mul_inv = mod_inv_general(profile.lcg_mul, m);
        let round_mul_inv = mod_inv_general(profile.round_mul, m);
        match (mul_inv, round_mul_inv) {
            (Some(mi), Some(ri)) => Self {
                m,
                mul_inv: mi,
                round_mul_inv: ri,
                can_invert: true,
            },
            _ => Self {
                m,
                mul_inv: 0,
                round_mul_inv: 0,
                can_invert: false,
            },
        }
    }

    #[inline]
    fn s0_to_base_seed(&self, s0: u64, round_num: u32) -> Option<u64> {
        if !self.can_invert {
            return None;
        }
        let m = self.m;
        Some(
            (((s0 + m - (round_num as u64 % m)) % m) as u128 * self.round_mul_inv as u128
                % m as u128) as u64,
        )
    }

    #[inline]
    fn s1_to_base_seed(&self, s1: u64, inc: u64, round_num: u32) -> Option<(u64, u64)> {
        if !self.can_invert {
            return None;
        }
        let m = self.m;
        let s0 = (((s1 + m - (inc % m)) % m) as u128 * self.mul_inv as u128 % m as u128) as u64;
        let base = self.s0_to_base_seed(s0, round_num)?;
        Some((base, s0))
    }
}

#[inline]
pub fn default_hand_size(character: Character) -> usize {
    match character {
        Character::Argos => 10,
        _ => 8,
    }
}

#[inline]
fn sort_opening_hand(mut hand: Vec<(u8, u8)>, suit_order: [Suit; 4]) -> Vec<(u8, u8)> {
    let mut suit_prio = [0u8; 5];
    for (idx, &s) in suit_order.iter().enumerate() {
        suit_prio[s as usize] = idx as u8;
    }
    hand.sort_by(|&(s1, r1), &(s2, r2)| {
        let w1 = if r1 == 1 { 14 } else { r1 };
        let w2 = if r2 == 1 { 14 } else { r2 };
        w2.cmp(&w1).then_with(|| suit_prio[s1 as usize].cmp(&suit_prio[s2 as usize]))
    });
    hand
}

/// Predict full draw order and opening hands starting at `round_num` for a known `base_seed`.
pub fn predict_rounds(
    base_seed: u64,
    character: Character,
    profile: &ShuffleProfile,
    start_round: u32,
    num_rounds: usize,
) -> Vec<RoundPrediction> {
    let hand_size = default_hand_size(character);
    let mut deck = profile.build_initial_deck(character);
    let mut preds = Vec::with_capacity(num_rounds);
    for offset in 0..num_rounds {
        let r = start_round + offset as u32;
        // In live Lua, R1 shuffles 3× while R2+ shuffles 2× after ReturnCards()
        let sc = if r == 1 && profile.shuffle_count == 3 {
            3
        } else if r >= 2 && profile.shuffle_count == 3 {
            2
        } else {
            profile.shuffle_count
        };
        let order = profile.shuffle_draw_order_n(&mut deck, base_seed, r, sc);
        let split = hand_size.min(order.len());
        let opening: Vec<(u8, u8)> = sort_opening_hand(
            order[..split].iter().map(|c| (c.suit as u8, c.rank)).collect(),
            profile.suit_order,
        );
        let remaining: Vec<(u8, u8)> =
            order[split..].iter().map(|c| (c.suit as u8, c.rank)).collect();
        preds.push(RoundPrediction {
            round_num: r,
            opening_hand: opening,
            draw_order: remaining,
        });
    }
    preds
}

fn build_seed_match(
    base_seed: u64,
    round_seed: u64,
    shuffle_count: usize,
    character: Character,
    hand_size: usize,
    total_drawn: usize,
    profile: &ShuffleProfile,
    predict_extra_rounds: usize,
) -> SeedMatch {
    let mut deck = profile.build_initial_deck(character);
    let full = profile.shuffle_draw_order_n(&mut deck, base_seed, profile.round_num, shuffle_count);
    let full_round_order: Vec<(u8, u8)> = full.iter().map(|c| (c.suit as u8, c.rank)).collect();
    let skip = total_drawn.min(full_round_order.len());
    let draw_order = full_round_order[skip..].to_vec();

    let m = profile.effective_mod();
    let alt_u32_seed = if m == LcgRandom::MOD && base_seed + m <= u32::MAX as u64 {
        Some(base_seed + m)
    } else {
        None
    };

    let mut next_rounds = Vec::with_capacity(predict_extra_rounds);
    if predict_extra_rounds > 0 {
        let mut r_deck = deck; // start from R1-shuffled deck reference (same Lua table as FormalDeckCards)
        let next_sc = if profile.round_num == 1 && shuffle_count == 3 {
            2
        } else {
            shuffle_count
        };
        for off in 1..=predict_extra_rounds {
            let r = profile.round_num + off as u32;
            let order = profile.shuffle_draw_order_n(&mut r_deck, base_seed, r, next_sc);
            let split = hand_size.min(order.len());
            let opening = sort_opening_hand(
                order[..split].iter().map(|c| (c.suit as u8, c.rank)).collect(),
                profile.suit_order,
            );
            let rem = order[split..].iter().map(|c| (c.suit as u8, c.rank)).collect();
            next_rounds.push(RoundPrediction {
                round_num: r,
                opening_hand: opening,
                draw_order: rem,
            });
        }
    }

    SeedMatch {
        base_seed,
        alt_u32_seed,
        round_seed,
        shuffle_count,
        draw_order,
        full_round_order,
        next_rounds,
    }
}

fn encode_card_counts(cards: &[(u8, u8)]) -> [[u8; 14]; 5] {
    let mut cnt = [[0u8; 14]; 5];
    for &(s, r) in cards {
        if (1..=4).contains(&s) && (1..=13).contains(&r) {
            cnt[s as usize][r as usize] += 1;
        }
    }
    cnt
}

fn check_batch_counts(slice: &[Card], needed: &[[u8; 14]; 5]) -> bool {
    let mut seen = [[0u8; 14]; 5];
    for c in slice {
        let s = c.suit as usize;
        let r = c.rank as usize;
        seen[s][r] += 1;
        if seen[s][r] > needed[s][r] {
            return false;
        }
    }
    true
}

fn check_full_match_general_s0(
    s0: u64,
    shuffle_count: usize,
    deck_init: &[Card],
    profile: &ShuffleProfile,
    hand_size: usize,
    hand_counts: &[[u8; 14]; 5],
    known_hand_len: usize,
    extra_batches: &[(usize, [[u8; 14]; 5])],
    inv: &LinearInverse,
) -> Option<(u64, u64, usize)> {
    let base = inv.s0_to_base_seed(s0, profile.round_num)?;
    let mut deck = deck_init.to_vec();
    let order = profile.shuffle_draw_order_n(&mut deck, base, profile.round_num, shuffle_count);

    if hand_size > order.len() {
        return None;
    }
    let mut matched = 0usize;
    let mut used = [[0u8; 14]; 5];
    for c in &order[..hand_size] {
        let s = c.suit as usize;
        let r = c.rank as usize;
        if used[s][r] < hand_counts[s][r] {
            used[s][r] += 1;
            matched += 1;
        }
    }
    if matched < known_hand_len {
        return None;
    }

    let mut cursor = hand_size;
    for (blen, bcounts) in extra_batches {
        if cursor + *blen > order.len() {
            return None;
        }
        if !check_batch_counts(&order[cursor..cursor + *blen], bcounts) {
            return None;
        }
        cursor += *blen;
    }
    Some((base, s0, shuffle_count))
}

fn check_full_match_general(
    s1: u64,
    shuffle_count: usize,
    deck_init: &[Card],
    profile: &ShuffleProfile,
    hand_size: usize,
    hand_counts: &[[u8; 14]; 5],
    known_hand_len: usize,
    extra_batches: &[(usize, [[u8; 14]; 5])],
    inv: &LinearInverse,
) -> Option<(u64, u64, usize)> {
    let (_, s0) = inv.s1_to_base_seed(s1, profile.lcg_inc, profile.round_num)?;
    check_full_match_general_s0(
        s0,
        shuffle_count,
        deck_init,
        profile,
        hand_size,
        hand_counts,
        known_hand_len,
        extra_batches,
        inv,
    )
}

#[inline(always)]
fn apply_perm_times(p: &[u8; 52], mut idx: usize, times: usize) -> usize {
    for _ in 0..times {
        idx = p[idx] as usize;
    }
    idx
}

/// Crack the `BaseSeed` from Round 1 (or any `profile.round_num`) opening hand cards and optional
/// subsequent ordered draw batches, using `profile.shuffle_count`.
pub fn crack_seed(
    character: Character,
    hand_size: usize,
    known_hand: &[(u8, u8)],
    extra_draws: &[Vec<(u8, u8)>],
    profile: &ShuffleProfile,
    max_results: usize,
    predict_extra_rounds: usize,
) -> Result<CrackResult, String> {
    let sc = [profile.shuffle_count.max(1)];
    crack_seed_multi(
        character,
        hand_size,
        known_hand,
        extra_draws,
        profile,
        &sc,
        max_results,
        predict_extra_rounds,
    )
}

/// Crack the `BaseSeed` checking one or more `ShuffleDeck()` multiplicities (e.g. `&[1, 2, 3]`)
/// simultaneously in a single parallel sweep.
#[allow(clippy::too_many_arguments)]
pub fn crack_seed_multi(
    character: Character,
    hand_size: usize,
    known_hand: &[(u8, u8)],
    extra_draws: &[Vec<(u8, u8)>],
    profile: &ShuffleProfile,
    shuffle_counts: &[usize],
    max_results: usize,
    predict_extra_rounds: usize,
) -> Result<CrackResult, String> {
    let t0 = Instant::now();
    let deck_init = profile.build_initial_deck(character);
    let n = deck_init.len();

    if hand_size == 0 || hand_size > n {
        return Err(format!("hand_size ({hand_size}) must be between 1 and {n}"));
    }
    if known_hand.is_empty() {
        return Err("known_hand must contain at least 1 card".to_string());
    }
    if known_hand.len() > hand_size {
        return Err(format!(
            "known_hand has {} cards, exceeding hand_size ({hand_size}); put subsequent draws in extra_draws",
            known_hand.len()
        ));
    }

    let mut counts: Vec<usize> = shuffle_counts.iter().copied().filter(|&c| c >= 1).collect();
    counts.sort_unstable();
    counts.dedup();
    if counts.is_empty() {
        counts.push(profile.shuffle_count.max(1));
    }

    let inv = LinearInverse::new(profile);
    if !inv.can_invert {
        return Err("LCG multiplier or round multiplier is not invertible modulo mod".to_string());
    }

    // Validate card counts against character's actual deck composition
    let deck_counts: [[u8; 14]; 5] = {
        let mut c = [[0u8; 14]; 5];
        for card in &deck_init {
            c[card.suit as usize][card.rank as usize] += 1;
        }
        c
    };
    let hand_counts = encode_card_counts(known_hand);
    let mut total_used = hand_counts;
    for &(s, r) in known_hand {
        if !(1..=4).contains(&s) || !(1..=13).contains(&r) {
            return Err(format!("Invalid card (suit={s}, rank={r})"));
        }
        if hand_counts[s as usize][r as usize] > deck_counts[s as usize][r as usize] {
            return Err(format!(
                "Card (suit={s}, rank={r}) appears more times than in deck"
            ));
        }
    }
    let mut extra_batches: Vec<(usize, [[u8; 14]; 5])> = Vec::with_capacity(extra_draws.len());
    let mut total_drawn = hand_size;
    for batch in extra_draws {
        if batch.is_empty() {
            continue;
        }
        let bc = encode_card_counts(batch);
        for &(s, r) in batch {
            if !(1..=4).contains(&s) || !(1..=13).contains(&r) {
                return Err(format!("Invalid card in extra_draws (suit={s}, rank={r})"));
            }
            total_used[s as usize][r as usize] += 1;
            if total_used[s as usize][r as usize] > deck_counts[s as usize][r as usize] {
                return Err(format!(
                    "Card (suit={s}, rank={r}) appears more times across hand+draws than in deck"
                ));
            }
        }
        total_drawn += batch.len();
        if total_drawn > n {
            return Err(format!(
                "Total drawn cards ({total_drawn}) exceeds deck size ({n})"
            ));
        }
        extra_batches.push((batch.len(), bc));
    }

    let has_duplicates = character == Character::Gratia;
    let mod_val = profile.effective_mod();
    let max_res = max_results.max(1);
    let found_count = AtomicUsize::new(0);
    let truncated = AtomicBool::new(false);
    let single_1x = counts.len() == 1 && counts[0] == 1;

    let mut pos_of = [[255usize; 14]; 5];
    if !has_duplicates {
        for (idx, c) in deck_init.iter().enumerate() {
            pos_of[c.suit as usize][c.rank as usize] = idx;
        }
    }
    let mut hand_mask: u64 = 0;
    if !has_duplicates {
        for &(s, r) in known_hand {
            hand_mask |= 1u64 << pos_of[s as usize][r as usize];
        }
    }

    let raw_hits: Vec<(u64, u64, usize)> = if single_1x
        && !has_duplicates
        && profile.is_aligned()
        && matches!(profile.rng_mode, RngMode::Mod | RngMode::Mod2p31)
    {
        // Fast bitmask-pruned aligned 1× Fisher-Yates (Mod / Mod2p31)
        let forward = profile.shuffle_dir == ShuffleDir::Forward;
        let mul = profile.lcg_mul;
        let inc = profile.lcg_inc;
        let is_2p31 = profile.rng_mode == RngMode::Mod2p31;
        let step_lcg = |s: u64| -> u64 {
            if is_2p31 {
                s.wrapping_mul(mul).wrapping_add(inc) & 0x7fff_ffff
            } else {
                s.wrapping_mul(mul).wrapping_add(inc) % mod_val
            }
        };
        let exact_opening = known_hand.len() == hand_size;
        let step_s2 = if is_2p31 {
            ((n as u64).wrapping_mul(mul)) & 0x7fff_ffff
        } else {
            ((n as u64).wrapping_mul(mul)) % mod_val
        };

        if exact_opening && hand_size >= 2 {
            let valid_r: Vec<u64> = (0..n as u64)
                .filter(|&r| (hand_mask >> r) & 1 != 0)
                .collect();
            let n1 = (n - 1) as u64;
            valid_r
                .par_iter()
                .flat_map_iter(|&r1| {
                    let mut out = Vec::new();
                    let mut s1 = r1;
                    let mut s2 = step_lcg(s1);
                    let mut base_m = hand_mask;
                    let (i0, j0) = if forward { (0usize, r1 as usize) } else { (n - 1, r1 as usize) };
                    let bit_i0 = (base_m >> i0) & 1;
                    base_m = (base_m & !(1u64 << j0)) | (bit_i0 << j0);

                    while s1 < mod_val {
                        if truncated.load(Ordering::Relaxed) {
                            break;
                        }
                        let j_off1 = (s2 % n1) as usize;
                        let (i1, j1) = if forward {
                            (1usize, 1 + j_off1)
                        } else {
                            (n - 2, j_off1)
                        };
                        if (base_m >> j1) & 1 != 0 {
                            let mut m = base_m;
                            let bit_i1 = (m >> i1) & 1;
                            m = (m & !(1u64 << j1)) | (bit_i1 << j1);
                            let mut s = s2;
                            let mut ok = true;
                            for step in 2..hand_size {
                                s = step_lcg(s);
                                let j_off = (s % (n - step) as u64) as usize;
                                let (i, j) = if forward {
                                    (step, step + j_off)
                                } else {
                                    (n - 1 - step, j_off)
                                };
                                if (m >> j) & 1 == 0 {
                                    ok = false;
                                    break;
                                }
                                let bit_i = (m >> i) & 1;
                                m = (m & !(1u64 << j)) | (bit_i << j);
                            }
                            if ok {
                                let res = if extra_batches.is_empty() {
                                    inv.s1_to_base_seed(s1, inc, profile.round_num)
                                        .map(|(b, s0)| (b, s0, 1))
                                } else {
                                    check_full_match_general(
                                        s1,
                                        1,
                                        &deck_init,
                                        profile,
                                        hand_size,
                                        &hand_counts,
                                        known_hand.len(),
                                        &extra_batches,
                                        &inv,
                                    )
                                };
                                if let Some(hit) = res {
                                    let c = found_count.fetch_add(1, Ordering::Relaxed);
                                    if c < max_res {
                                        out.push(hit);
                                    }
                                    if c + 1 >= max_res {
                                        truncated.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        }
                        s1 += n as u64;
                        if is_2p31 {
                            s2 = s2.wrapping_add(step_s2) & 0x7fff_ffff;
                        } else {
                            s2 += step_s2;
                            if s2 >= mod_val {
                                s2 -= mod_val;
                            }
                        }
                    }
                    out
                })
                .collect()
        } else {
            // Partial opening hand (1× aligned Mod/Mod2p31)
            let n_chunks = 96u64;
            let chunk = mod_val / n_chunks;
            let k_known = known_hand.len() as i32;
            (0..n_chunks)
                .into_par_iter()
                .flat_map_iter(|ci| {
                    let lo = ci * chunk;
                    let hi = if ci + 1 == n_chunks {
                        mod_val
                    } else {
                        (ci + 1) * chunk
                    };
                    let mut out = Vec::new();
                    let mut s1 = lo;
                    while s1 < hi {
                        if truncated.load(Ordering::Relaxed) {
                            break;
                        }
                        let mut m = hand_mask;
                        let mut rem_targets = k_known;
                        let mut cur = s1;
                        let mut ok = true;
                        for step in 0..hand_size {
                            let j_off = (cur % (n - step) as u64) as usize;
                            let (i, j) = if forward {
                                (step, step + j_off)
                            } else {
                                (n - 1 - step, j_off)
                            };
                            if (m >> j) & 1 != 0 {
                                rem_targets -= 1;
                                if rem_targets == 0 {
                                    break;
                                }
                            }
                            if rem_targets > (hand_size - 1 - step) as i32 {
                                ok = false;
                                break;
                            }
                            let bit_i = (m >> i) & 1;
                            m = (m & !(1u64 << j)) | (bit_i << j);
                            cur = step_lcg(cur);
                        }
                        if ok && rem_targets == 0 {
                            let res = if extra_batches.is_empty() {
                                inv.s1_to_base_seed(s1, inc, profile.round_num)
                                    .map(|(b, s0)| (b, s0, 1))
                            } else {
                                check_full_match_general(
                                    s1,
                                    1,
                                    &deck_init,
                                    profile,
                                    hand_size,
                                    &hand_counts,
                                    known_hand.len(),
                                    &extra_batches,
                                    &inv,
                                )
                            };
                            if let Some(hit) = res {
                                let c = found_count.fetch_add(1, Ordering::Relaxed);
                                if c < max_res {
                                    out.push(hit);
                                }
                                if c + 1 >= max_res {
                                    truncated.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        s1 += 1;
                    }
                    out
                })
                .collect()
        }
    } else if single_1x
        && !has_duplicates
        && profile.is_aligned()
        && profile.rng_mode == RngMode::FloatMod
    {
        // Ultra-fast contiguous-range scan for 1× FloatMod
        let forward = profile.shuffle_dir == ShuffleDir::Forward;
        let mul = profile.lcg_mul;
        let inc = profile.lcg_inc;
        let mod_f64 = mod_val as f64;
        let n_u128 = n as u128;
        let valid_r: Vec<u64> = (0..n as u64)
            .filter(|&r| known_hand.len() < hand_size || (hand_mask >> r) & 1 != 0)
            .collect();
        valid_r
            .par_iter()
            .flat_map_iter(|&r1| {
                let lo = (((r1 as u128 * mod_val as u128) / n_u128) as u64).saturating_sub(2);
                let hi = ((((r1 + 1) as u128 * mod_val as u128 + n_u128 - 1) / n_u128) as u64 + 2)
                    .min(mod_val);
                let mut out = Vec::new();
                let mut s1 = lo;
                let mut s2 = (s1.wrapping_mul(mul).wrapping_add(inc)) % mod_val;
                while s1 < hi {
                    if truncated.load(Ordering::Relaxed) {
                        break;
                    }
                    let j0 = (((s1 as f64) / mod_f64) * (n as f64)).floor() as usize;
                    if j0 == r1 as usize {
                        let mut m = hand_mask;
                        let mut rem_targets = known_hand.len() as i32;
                        let (i0, _) = if forward { (0usize, j0) } else { (n - 1, j0) };
                        if (m >> j0) & 1 != 0 {
                            rem_targets -= 1;
                        }
                        let bit_i0 = (m >> i0) & 1;
                        m = (m & !(1u64 << j0)) | (bit_i0 << j0);
                        let mut ok = rem_targets <= (hand_size as i32 - 1);
                        if ok && rem_targets > 0 {
                            let mut cur = s2;
                            for step in 1..hand_size {
                                let max_v = (n - step) as f64;
                                let j_off = (((cur as f64) / mod_f64) * max_v).floor() as usize;
                                let (i, j) = if forward {
                                    (step, step + j_off)
                                } else {
                                    (n - 1 - step, j_off)
                                };
                                if (m >> j) & 1 != 0 {
                                    rem_targets -= 1;
                                    if rem_targets == 0 {
                                        break;
                                    }
                                }
                                if rem_targets > (hand_size - 1 - step) as i32 {
                                    ok = false;
                                    break;
                                }
                                let bit_i = (m >> i) & 1;
                                m = (m & !(1u64 << j)) | (bit_i << j);
                                cur = (cur.wrapping_mul(mul).wrapping_add(inc)) % mod_val;
                            }
                        }
                        if ok && rem_targets == 0 {
                            if let Some(hit) = check_full_match_general(
                                s1,
                                1,
                                &deck_init,
                                profile,
                                hand_size,
                                &hand_counts,
                                known_hand.len(),
                                &extra_batches,
                                &inv,
                            ) {
                                let c = found_count.fetch_add(1, Ordering::Relaxed);
                                if c < max_res {
                                    out.push(hit);
                                }
                                if c + 1 >= max_res {
                                    truncated.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                    s1 += 1;
                    s2 += mul;
                    if s2 >= mod_val {
                        s2 -= mod_val;
                    }
                }
                out
            })
            .collect()
    } else if !has_duplicates && n <= 52 {
        // Fast multi-shuffle permutation sweep (checks ALL requested `counts` in ONE pass!).
        // Computes single-shuffle permutation `p` using precomputed `mul_max` (no division in inner loop).
        let mul = profile.lcg_mul;
        let inc = profile.lcg_inc;
        let is_2p31 = profile.rng_mode == RngMode::Mod2p31;
        let is_float = profile.rng_mode == RngMode::FloatMod;
        let forward = profile.shuffle_dir == ShuffleDir::Forward;
        let draw_from_back = profile.draw_from_back;
        let k_known = known_hand.len() as i32;

        let mut mul_max = [0.0f64; 53];
        for m in 1..=52 {
            mul_max[m] = (m as f64) / (mod_val as f64);
        }

        let start_k = if draw_from_back { n - hand_size } else { 0 };
        let end_k = if draw_from_back { n } else { hand_size };

        let n_chunks = 96u64;
        let chunk = mod_val / n_chunks;
        (0..n_chunks)
            .into_par_iter()
            .flat_map_iter(|ci| {
                let lo = ci * chunk;
                let hi = if ci + 1 == n_chunks {
                    mod_val
                } else {
                    (ci + 1) * chunk
                };
                let mut out = Vec::new();
                let mut p = [0u8; 52];
                for s0 in lo..hi {
                    if truncated.load(Ordering::Relaxed) {
                        break;
                    }
                    for k in 0..n {
                        p[k] = k as u8;
                    }
                    let mut s = s0;
                    if forward {
                        for i in 0..(n - 1) {
                            s = if is_2p31 {
                                s.wrapping_mul(mul).wrapping_add(inc) & 0x7fff_ffff
                            } else {
                                s.wrapping_mul(mul).wrapping_add(inc) % mod_val
                            };
                            let max_v = n - i;
                            let j_off = if is_float {
                                let v = ((s as f64) * mul_max[max_v]) as usize;
                                if v >= max_v { max_v - 1 } else { v }
                            } else {
                                (s % max_v as u64) as usize
                            };
                            p.swap(i, i + j_off);
                        }
                    } else {
                        for i in (1..n).rev() {
                            s = if is_2p31 {
                                s.wrapping_mul(mul).wrapping_add(inc) & 0x7fff_ffff
                            } else {
                                s.wrapping_mul(mul).wrapping_add(inc) % mod_val
                            };
                            let max_v = i + 1;
                            let j = if is_float {
                                let v = ((s as f64) * mul_max[max_v]) as usize;
                                if v > i { i } else { v }
                            } else {
                                (s % max_v as u64) as usize
                            };
                            p.swap(i, j);
                        }
                    }

                    for &sc in &counts {
                        let mut rem_targets = k_known;
                        let mut ok = true;
                        for step in 0..hand_size {
                            let k = if draw_from_back {
                                end_k - 1 - step
                            } else {
                                start_k + step
                            };
                            let card_idx = apply_perm_times(&p, k, sc);
                            if (hand_mask >> card_idx) & 1 != 0 {
                                rem_targets -= 1;
                                if rem_targets == 0 {
                                    break;
                                }
                            }
                            if rem_targets > (hand_size - 1 - step) as i32 {
                                ok = false;
                                break;
                            }
                        }
                        if ok && rem_targets == 0 {
                            if let Some(hit) = check_full_match_general_s0(
                                s0,
                                sc,
                                &deck_init,
                                profile,
                                hand_size,
                                &hand_counts,
                                known_hand.len(),
                                &extra_batches,
                                &inv,
                            ) {
                                let c = found_count.fetch_add(1, Ordering::Relaxed);
                                if c < max_res {
                                    out.push(hit);
                                }
                                if c + 1 >= max_res {
                                    truncated.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
                out
            })
            .collect()
    } else {
        // Fully general fallback (handles Gratia duplicate deck and any custom deck > 52 cards)
        let n_chunks = 96u64;
        let chunk = mod_val / n_chunks;
        (0..n_chunks)
            .into_par_iter()
            .flat_map_iter(|ci| {
                let lo = ci * chunk;
                let hi = if ci + 1 == n_chunks {
                    mod_val
                } else {
                    (ci + 1) * chunk
                };
                let mut out = Vec::new();
                for s0 in lo..hi {
                    if truncated.load(Ordering::Relaxed) {
                        break;
                    }
                    for &sc in &counts {
                        if let Some(hit) = check_full_match_general_s0(
                            s0,
                            sc,
                            &deck_init,
                            profile,
                            hand_size,
                            &hand_counts,
                            known_hand.len(),
                            &extra_batches,
                            &inv,
                        ) {
                            let c = found_count.fetch_add(1, Ordering::Relaxed);
                            if c < max_res {
                                out.push(hit);
                            }
                            if c + 1 >= max_res {
                                truncated.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                }
                out
            })
            .collect()
    };

    let mut matches: Vec<SeedMatch> = raw_hits
        .into_iter()
        .map(|(base, rseed, sc)| {
            build_seed_match(
                base,
                rseed,
                sc,
                character,
                hand_size,
                total_drawn,
                profile,
                predict_extra_rounds,
            )
        })
        .collect();
    matches.sort_by_key(|m| (m.shuffle_count, m.base_seed));
    matches.dedup_by_key(|m| (m.shuffle_count, m.base_seed));

    Ok(CrackResult {
        matches,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        searched_space: mod_val,
        truncated: truncated.load(Ordering::Relaxed),
        hand_size,
        known_cards: known_hand.len(),
        extra_draw_batches: extra_batches.len(),
        shuffle_counts: counts,
    })
}
