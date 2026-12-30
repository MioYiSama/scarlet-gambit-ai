use serde::{Deserialize, Serialize};

/// 4 Suits matching Lua `EBalatroPorkerSuit` and ascending sort order.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Suit {
    Rose = 1,      // Hearts
    Feather = 2,   // Clubs
    Snowflake = 3, // Diamonds
    Moon = 4,      // Spades
}

impl Suit {
    pub const ALL: [Suit; 4] = [Suit::Rose, Suit::Feather, Suit::Snowflake, Suit::Moon];

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Suit::Rose,
            2 => Suit::Feather,
            3 => Suit::Snowflake,
            _ => Suit::Moon,
        }
    }

    #[inline]
    pub fn idx(self) -> usize {
        (self as u8 - 1) as usize
    }

    /// Alliance (#20) groups: Rose+Moon (group 0), Snowflake+Feather (group 1).
    #[inline]
    pub fn alliance_group(self) -> u8 {
        match self {
            Suit::Rose | Suit::Moon => 0,
            Suit::Snowflake | Suit::Feather => 1,
        }
    }
}

/// 8 Card Insignias (`BuffType`). Max 1 per card.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Insignia {
    None = 0,
    Seize = 1,           // BonusCard (+30 chips)
    Bellow = 2,          // MultCard (+4 mult)
    Morph = 3,           // WildCard (any suit)
    Sacrifice = 4,       // GlassCard (x2 mult, 25% shatter)
    Lurk = 5,            // SteelCard (x1.5 mult in hand)
    Bind = 6,            // GoldCard (+3 info at round end in hand)
    OpportuneChance = 7, // LuckyCard (20% +20 mult, 7% +20 info)
    Chaos = 8,           // StoneCard (no rank/suit, flat +50 chips, skips retriggers & per-card jokers)
}

impl Insignia {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Insignia::Seize,
            2 => Insignia::Bellow,
            3 => Insignia::Morph,
            4 => Insignia::Sacrifice,
            5 => Insignia::Lurk,
            6 => Insignia::Bind,
            7 => Insignia::OpportuneChance,
            8 => Insignia::Chaos,
            _ => Insignia::None,
        }
    }

    #[inline]
    pub fn is_some(self) -> bool {
        self != Insignia::None
    }
}

/// Card & Informant Editions. (`Fervour` applies to Informants only.)
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Edition {
    None = 0,
    Fear = 1,    // Foil (+50 chips)
    Cunning = 2, // Holographic (+10 mult)
    Delight = 3, // Polychrome (x1.5 mult)
    Fervour = 4, // Negative (+1 informant slot)
}

impl Edition {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Edition::Fear,
            2 => Edition::Cunning,
            3 => Edition::Delight,
            4 => Edition::Fervour,
            _ => Edition::None,
        }
    }

    #[inline]
    pub fn buy_price_delta(self) -> i32 {
        match self {
            Edition::None => 0,
            Edition::Fear => 2,
            Edition::Cunning => 3,
            Edition::Delight => 5,
            Edition::Fervour => 5,
        }
    }
}

/// Playing card. Rank: 1=A, 2..=10, 11=J, 12=Q, 13=K.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Card {
    pub id: u16,
    pub suit: Suit,
    pub rank: u8,
    pub insignia: Insignia,
    pub edition: Edition,
    pub is_broken: bool,
}

impl Card {
    #[inline]
    pub fn new(id: u16, suit: Suit, rank: u8) -> Self {
        Self {
            id,
            suit,
            rank,
            insignia: Insignia::None,
            edition: Edition::None,
            is_broken: false,
        }
    }

    #[inline]
    pub fn is_chaos(self) -> bool {
        self.insignia == Insignia::Chaos
    }

    #[inline]
    pub fn is_morph(self) -> bool {
        self.insignia == Insignia::Morph
    }

    #[inline]
    pub fn base_chips(self) -> i32 {
        if self.is_chaos() {
            50
        } else {
            let r = match self.rank {
                1 => 11,
                11 | 12 | 13 => 10,
                v => v as i32,
            };
            if self.insignia == Insignia::Seize {
                r + 30
            } else {
                r
            }
        }
    }

    #[inline]
    pub fn is_odd(self) -> bool {
        matches!(self.rank, 1 | 3 | 5 | 7 | 9)
    }

    #[inline]
    pub fn is_even(self) -> bool {
        matches!(self.rank, 2 | 4 | 6 | 8 | 10)
    }

    #[inline]
    pub fn is_native_face(self) -> bool {
        matches!(self.rank, 11 | 12 | 13)
    }

    #[inline]
    pub fn sort_rank_weight(self) -> u8 {
        if self.rank == 1 {
            14
        } else {
            self.rank
        }
    }
}

/// 9 Active Poker Hands in descending priority order (0 = StraightFlush .. 8 = HighCard).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HandType {
    StraightFlush = 0, // ID 4
    FourOfAKind = 1,   // ID 5
    FullHouse = 2,     // ID 6
    Flush = 3,         // ID 7
    Straight = 4,      // ID 8
    ThreeOfAKind = 5,  // ID 9
    TwoPair = 6,       // ID 10
    OnePair = 7,       // ID 11
    HighCard = 8,      // ID 12
}

impl HandType {
    pub const COUNT: usize = 9;
    pub const ALL: [HandType; 9] = [
        HandType::StraightFlush,
        HandType::FourOfAKind,
        HandType::FullHouse,
        HandType::Flush,
        HandType::Straight,
        HandType::ThreeOfAKind,
        HandType::TwoPair,
        HandType::OnePair,
        HandType::HighCard,
    ];

    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn from_idx(idx: usize) -> Self {
        Self::ALL[idx.min(8)]
    }

    /// Exact verified hand inclusion bitmask (rules.txt).
    /// Note: FourOfAKind does NOT include TwoPair!
    #[inline]
    pub fn contained_mask(self) -> u16 {
        match self {
            HandType::StraightFlush => {
                (1 << HandType::StraightFlush as u8)
                    | (1 << HandType::Flush as u8)
                    | (1 << HandType::Straight as u8)
            }
            HandType::FourOfAKind => {
                (1 << HandType::FourOfAKind as u8)
                    | (1 << HandType::ThreeOfAKind as u8)
                    | (1 << HandType::OnePair as u8)
            }
            HandType::FullHouse => {
                (1 << HandType::FullHouse as u8)
                    | (1 << HandType::ThreeOfAKind as u8)
                    | (1 << HandType::TwoPair as u8)
                    | (1 << HandType::OnePair as u8)
            }
            HandType::Flush => 1 << HandType::Flush as u8,
            HandType::Straight => 1 << HandType::Straight as u8,
            HandType::ThreeOfAKind => {
                (1 << HandType::ThreeOfAKind as u8) | (1 << HandType::OnePair as u8)
            }
            HandType::TwoPair => {
                (1 << HandType::TwoPair as u8) | (1 << HandType::OnePair as u8)
            }
            HandType::OnePair => 1 << HandType::OnePair as u8,
            HandType::HighCard => 1 << HandType::HighCard as u8,
        }
    }

    #[inline]
    pub fn mask_contains(mask: u16, ht: HandType) -> bool {
        (mask & (1 << ht as u8)) != 0
    }
}

/// Rarity Q1..Q4
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Rarity {
    Q1 = 1,
    Q2 = 2,
    Q3 = 3,
    Q4 = 4,
}

/// 6 Characters (Dungeons / PlayerEffects).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Character {
    RedRose = 0, // +10 starting Insider Info (14 total)
    Alf = 1,     // MaxJokerSlots +1 (6), HandsPerRound -1 (3)
    Lorin = 2,   // Removes J,Q,K (40-card deck)
    Bentham = 3, // +1 info per remaining play AND discard; Interest disabled
    Argos = 4,   // HandLimit +2 (10), MaxJokerSlots -1 (4)
    Gratia = 5,  // 26 Moon + 26 Feather (no Rose/Snowflake)
}

impl Character {
    pub const COUNT: usize = 6;
    pub const ALL: [Character; 6] = [
        Character::RedRose,
        Character::Alf,
        Character::Lorin,
        Character::Bentham,
        Character::Argos,
        Character::Gratia,
    ];

    #[inline]
    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 6]
    }

    pub fn name(self) -> &'static str {
        match self {
            Character::RedRose => "RedRose",
            Character::Alf => "Alf",
            Character::Lorin => "Lorin",
            Character::Bentham => "Bentham",
            Character::Argos => "Argos",
            Character::Gratia => "Gratia",
        }
    }
}

/// 8 Canonical Difficulty Tiers (1..=8).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Tier {
    T1 = 1,
    T2 = 2,
    T3 = 3,
    T4 = 4,
    T5 = 5,
    T6 = 6,
    T7 = 7,
    T8 = 8,
}

impl Tier {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Tier::T1,
            2 => Tier::T2,
            3 => Tier::T3,
            4 => Tier::T4,
            5 => Tier::T5,
            6 => Tier::T6,
            7 => Tier::T7,
            _ => Tier::T8,
        }
    }
}

/// Owned Informant instance with full persistent runtime state (including #38 clean fix).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Informant {
    pub id: u8, // 1..=72
    pub edition: Edition,
    pub is_fate: bool,
    // Persistent scaling & round counters (stored compactly without heap allocs):
    pub chips: i32,            // #22 Betrayal, #28 Rhythm, #61 Cajoling, #65 Thief
    pub mult: i32,             // #54 Twin Crown, #62 Complete Set, #71 High Stability
    pub mult_mul: f64,         // #23 Austerity, #47 Devouring, #55 Double Dealer, #66 Spy, #68 Speculator
    pub counter: i32,          // #16 Wax used, #38 CardsAdded, #50 round insignia count, #52 TwoPair count, #58 refreshes since buy
    pub round_flag: bool,      // #55 AddMoney flag (reset on round start!)
    pub round_aux: i16,        // #53 LastHandType (-1 none or 0..8), #55 hands_played_this_round, #50 pending_recover
}

impl Informant {
    pub fn new(id: u8, edition: Edition, is_fate: bool) -> Self {
        Self {
            id,
            edition,
            is_fate,
            chips: 0,
            mult: 0,
            mult_mul: 1.0,
            counter: 0,
            round_flag: false,
            round_aux: if id == 53 { -1 } else { 0 },
        }
    }

    #[inline]
    pub fn buy_price(&self) -> i32 {
        crate::tables::informant_def(self.id).base_buy + self.edition.buy_price_delta()
    }

    #[inline]
    pub fn sell_price(&self) -> i32 {
        self.buy_price() / 2
    }

    /// Effective `mult_mul` for display / observation features.
    #[inline]
    pub fn effective_mult_mul(&self) -> f64 {
        match self.id {
            16 => 1.0 + ((self.counter / 3) as f64) * 0.1,
            38 => 1.0 + (self.counter as f64) * 0.2,
            58 => 1.0 + (self.counter as f64) * 0.1,
            23 | 47 | 55 | 66 | 68 => self.mult_mul,
            _ => 1.0,
        }
    }

    #[inline]
    pub fn effective_chips(&self) -> i32 {
        match self.id {
            58 => self.counter * 20,
            22 | 28 | 61 | 65 => self.chips,
            _ => 0,
        }
    }
}

/// Shop item types (clean rules: 72 Informants, 9 Lager Shandies, 17 shop Wax Seals).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShopItem {
    Empty,
    Informant {
        id: u8, // 1..=72
        edition: Edition,
        is_fate: bool,
    },
    Lager {
        hand: HandType,
    },
    WaxSeal {
        id: u8, // 1..=18 excluding 16
    },
}

impl ShopItem {
    pub fn buy_price(self) -> i32 {
        match self {
            ShopItem::Empty => 0,
            ShopItem::Informant { id, edition, .. } => {
                crate::tables::informant_def(id).base_buy + edition.buy_price_delta()
            }
            ShopItem::Lager { .. } => 3,
            ShopItem::WaxSeal { id } => crate::tables::wax_seal_def(id).buy,
        }
    }

    pub fn is_empty(self) -> bool {
        matches!(self, ShopItem::Empty)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Playing,
    Shop,
    Won,
    Lost,
}

/// High-level action space for the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    /// Play subset of hand indices specified by bitmask (bits 0..hand.len(), 1..=5 bits set).
    Play(u16),
    /// Discard subset of hand indices specified by bitmask (1..=5 bits set).
    Discard(u16),
    /// Use consumable at `slot` (0 or 1) targeting `target_mask` (0..=3 bits set).
    UseWaxSeal { slot: u8, target_mask: u16 },
    /// Sell owned Informant at index `idx`.
    SellInformant(u8),
    /// Sell held Wax Seal at `slot` (0 or 1).
    SellWaxSeal(u8),
    /// Reorder Informants (explicit permutation rarely needed since exact solver runs automatically, kept for completeness & tests).
    SwapInformants(u8, u8),
    /// Buy shop slot `0..4`.
    BuyShop(u8),
    /// Manual shop refresh.
    RefreshShop,
    /// Leave shop and start next round.
    LeaveShop,
}
