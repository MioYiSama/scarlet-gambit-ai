use crate::types::{Card, HandType, Informant, Suit};

#[derive(Clone, Copy, Debug, Default)]
pub struct RuleFlags {
    pub radiatio: bool,      // #15 Splash
    pub clemency: bool,      // #18 FourFinger
    pub alliance: bool,      // #20 BlurredJoker
    pub leap_of_faith: bool, // #29 Shortcut
    pub ensemble: bool,      // #31 Vision
}

impl RuleFlags {
    #[inline]
    pub fn from_jokers(jokers: &[Informant]) -> Self {
        let mut f = Self::default();
        for j in jokers {
            match j.id {
                15 => f.radiatio = true,
                18 => f.clemency = true,
                20 => f.alliance = true,
                29 => f.leap_of_faith = true,
                31 => f.ensemble = true,
                _ => {}
            }
        }
        f
    }

    #[inline]
    pub fn is_card_considered_face(self, card: Card) -> bool {
        self.ensemble || card.is_native_face()
    }

    #[inline]
    pub fn card_matches_suit(self, card: Card, target: Suit) -> bool {
        if card.is_chaos() {
            return false;
        }
        if card.is_morph() {
            return true;
        }
        if self.alliance {
            card.suit.alliance_group() == target.alliance_group()
        } else {
            card.suit == target
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecognizedHand {
    pub primary_hand: HandType,
    pub contained_mask: u16,
    /// Bitmask over `0..played_cards.len()` of primary hand cards.
    pub primary_mask: u8,
    /// Bitmask over `0..played_cards.len()` of all scoring cards (primary + Chaos, or all if Radiatio).
    pub scoring_mask: u8,
    pub scoring_count: u8,
}

/// Checks whether at least `min_count` cards in `cards` share a suit (respecting Morph, Alliance, ignoring Chaos).
/// Returns `(true, best_suit_mask)` where `best_suit_mask` marks all matching cards for the best suit.
pub fn find_flush_mask(cards: &[Card], min_count: usize, rules: RuleFlags) -> Option<u8> {
    let mut best_count = 0usize;
    let mut best_mask = 0u8;
    for &suit in &Suit::ALL {
        let mut cnt = 0usize;
        let mut mask = 0u8;
        for (i, &c) in cards.iter().enumerate() {
            if rules.card_matches_suit(c, suit) {
                cnt += 1;
                mask |= 1 << i;
            }
        }
        if cnt >= min_count && cnt > best_count {
            best_count = cnt;
            best_mask = mask;
        }
    }
    if best_count >= min_count {
        Some(best_mask)
    } else {
        None
    }
}

/// Returns true if a subset of cards (given by bitmask over `cards`) forms a valid Straight
/// with exact length `mask.count_ones() >= min_len` and `max_gap` (`1` normal, `2` Leap of Faith).
/// Every card in `mask` must be non-Chaos and have a distinct rank in the chain.
fn subset_is_straight(cards: &[Card], mask: u8, max_gap: u8) -> bool {
    let mut ranks = [0u8; 5];
    let mut n = 0usize;
    let mut has_ace = false;
    for (i, &c) in cards.iter().enumerate() {
        if (mask & (1 << i)) != 0 {
            if c.is_chaos() {
                return false;
            }
            if c.rank == 1 {
                has_ace = true;
            }
            ranks[n] = c.rank;
            n += 1;
        }
    }
    if n < 4 {
        return false;
    }

    let check_sorted = |mut arr: [u8; 5], len: usize| -> bool {
        arr[..len].sort_unstable();
        for i in 1..len {
            let diff = arr[i] - arr[i - 1];
            if diff == 0 || diff > max_gap {
                return false;
            }
        }
        true
    };

    // Try Ace as 1 (low)
    if check_sorted(ranks, n) {
        return true;
    }
    // Try Ace as 14 (high)
    if has_ace {
        let mut high = ranks;
        for r in &mut high[..n] {
            if *r == 1 {
                *r = 14;
            }
        }
        if check_sorted(high, n) {
            return true;
        }
    }
    false
}

/// Checks if ALL cards in `mask` share a suit (respecting Morph & Alliance, ignoring Chaos).
fn subset_all_same_suit(cards: &[Card], mask: u8, rules: RuleFlags) -> bool {
    let needed = mask.count_ones() as usize;
    if needed == 0 {
        return false;
    }
    for &suit in &Suit::ALL {
        let mut cnt = 0usize;
        for (i, &c) in cards.iter().enumerate() {
            if (mask & (1 << i)) != 0 && rules.card_matches_suit(c, suit) {
                cnt += 1;
            }
        }
        if cnt == needed {
            return true;
        }
    }
    false
}

/// Tie-break score for selecting among multiple 4-card straights when Clemency is active:
/// prefers higher suit coherence and higher card rank sum.
fn straight_tiebreak_score(cards: &[Card], mask: u8, rules: RuleFlags) -> u32 {
    let mut best_suit_cnt = 0u32;
    for &suit in &Suit::ALL {
        let mut cnt = 0u32;
        for (i, &c) in cards.iter().enumerate() {
            if (mask & (1 << i)) != 0 && rules.card_matches_suit(c, suit) {
                cnt += 1;
            }
        }
        if cnt > best_suit_cnt {
            best_suit_cnt = cnt;
        }
    }
    let mut rank_sum = 0u32;
    for (i, &c) in cards.iter().enumerate() {
        if (mask & (1 << i)) != 0 {
            rank_sum += c.sort_rank_weight() as u32;
        }
    }
    (best_suit_cnt << 12) | rank_sum
}

/// Finds a Straight Flush subset mask (checks size 5 first, then size 4 if Clemency).
fn find_straight_flush(cards: &[Card], rules: RuleFlags) -> Option<u8> {
    let n = cards.len();
    let min_len = if rules.clemency { 4 } else { 5 };
    if n < min_len {
        return None;
    }
    let max_gap = if rules.leap_of_faith { 2 } else { 1 };

    // Try size 5 first
    if n == 5 {
        let full = 0b1_1111u8;
        if subset_all_same_suit(cards, full, rules) && subset_is_straight(cards, full, max_gap) {
            return Some(full);
        }
    }
    // Try size 4 if Clemency
    if rules.clemency && n >= 4 {
        let mut best: Option<(u32, u8)> = None;
        for mask in 0u8..(1u8 << n) {
            if mask.count_ones() != 4 {
                continue;
            }
            if subset_all_same_suit(cards, mask, rules) && subset_is_straight(cards, mask, max_gap) {
                let score = straight_tiebreak_score(cards, mask, rules);
                if best.map_or(true, |(bs, _)| score > bs) {
                    best = Some((score, mask));
                }
            }
        }
        if let Some((_, m)) = best {
            return Some(m);
        }
    }
    None
}

/// Finds a Straight subset mask (checks size 5 first, then size 4 if Clemency).
fn find_straight(cards: &[Card], rules: RuleFlags) -> Option<u8> {
    let n = cards.len();
    let min_len = if rules.clemency { 4 } else { 5 };
    if n < min_len {
        return None;
    }
    let max_gap = if rules.leap_of_faith { 2 } else { 1 };

    if n == 5 {
        let full = 0b1_1111u8;
        if subset_is_straight(cards, full, max_gap) {
            return Some(full);
        }
    }
    if rules.clemency && n >= 4 {
        let mut best: Option<(u32, u8)> = None;
        for mask in 0u8..(1u8 << n) {
            if mask.count_ones() != 4 {
                continue;
            }
            if subset_is_straight(cards, mask, max_gap) {
                let score = straight_tiebreak_score(cards, mask, rules);
                if best.map_or(true, |(bs, _)| score > bs) {
                    best = Some((score, mask));
                }
            }
        }
        if let Some((_, m)) = best {
            return Some(m);
        }
    }
    None
}

/// Exact `HandRecognizer.RecognizeHand` matching `rules.txt`.
/// `cards.len()` must be in `1..=5`.
pub fn recognize_hand(cards: &[Card], rules: RuleFlags) -> RecognizedHand {
    let n = cards.len();
    debug_assert!((1..=5).contains(&n));

    // Count rank frequencies for non-Chaos cards (rank 1..=13).
    let mut rank_counts = [0u8; 14];
    let mut rank_masks = [0u8; 14];
    let mut chaos_mask = 0u8;
    for (i, &c) in cards.iter().enumerate() {
        if c.is_chaos() {
            chaos_mask |= 1 << i;
        } else {
            let r = c.rank as usize;
            rank_counts[r] += 1;
            rank_masks[r] |= 1 << i;
        }
    }

    // 1. Straight Flush
    let (primary_hand, primary_mask) = if let Some(m) = find_straight_flush(cards, rules) {
        (HandType::StraightFlush, m)
    } else if let Some(r4) = (1..=13).find(|&r| rank_counts[r] >= 4) {
        // 2. Four of a Kind (if 5 of a kind somehow exists, pick first 4 bits)
        let mut m = rank_masks[r4];
        while m.count_ones() > 4 {
            // clear highest bit
            let highest = 1u8 << (7 - m.leading_zeros());
            m &= !highest;
        }
        (HandType::FourOfAKind, m)
    } else if let Some((r3, r2)) = {
        let r3 = (1..=13).find(|&r| rank_counts[r] == 3);
        let r2 = (1..=13).find(|&r| rank_counts[r] == 2);
        r3.zip(r2)
    } {
        // 3. Full House
        (HandType::FullHouse, rank_masks[r3] | rank_masks[r2])
    } else if let Some(m) = find_flush_mask(cards, if rules.clemency { 4 } else { 5 }, rules) {
        // 4. Flush
        (HandType::Flush, m)
    } else if let Some(m) = find_straight(cards, rules) {
        // 5. Straight
        (HandType::Straight, m)
    } else if let Some(r3) = (1..=13).find(|&r| rank_counts[r] == 3) {
        // 6. Three of a Kind
        (HandType::ThreeOfAKind, rank_masks[r3])
    } else {
        // Check pairs (2 distinct ranks with count == 2)
        let mut p1 = 0usize;
        let mut p2 = 0usize;
        for r in 1..=13 {
            if rank_counts[r] == 2 {
                if p1 == 0 {
                    p1 = r;
                } else {
                    p2 = r;
                }
            }
        }
        if p1 != 0 && p2 != 0 {
            // 7. Two Pair
            (HandType::TwoPair, rank_masks[p1] | rank_masks[p2])
        } else if p1 != 0 {
            // 8. One Pair
            (HandType::OnePair, rank_masks[p1])
        } else {
            // 9. High Card: Ace (1) beats K (13)..2; Chaos returns -1.
            let mut best_idx: Option<usize> = None;
            let mut best_weight = 0u8;
            for (i, &c) in cards.iter().enumerate() {
                if c.is_chaos() {
                    continue;
                }
                let w = c.sort_rank_weight();
                if w > best_weight {
                    best_weight = w;
                    best_idx = Some(i);
                }
            }
            let pm = match best_idx {
                Some(idx) => 1u8 << idx,
                None => 0u8,
            };
            (HandType::HighCard, pm)
        }
    };

    let all_mask = (1u8 << n) - 1;
    let scoring_mask = if rules.radiatio {
        all_mask
    } else {
        primary_mask | chaos_mask
    };

    RecognizedHand {
        primary_hand,
        contained_mask: primary_hand.contained_mask(),
        primary_mask,
        scoring_mask,
        scoring_count: scoring_mask.count_ones() as u8,
    }
}
