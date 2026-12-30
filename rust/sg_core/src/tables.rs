use crate::types::{Edition, HandType, Rarity, Tier};

#[derive(Clone, Copy, Debug)]
pub struct HandBaseDef {
    pub hand: HandType,
    pub base_chips: i32,
    pub base_mult: i32,
    pub growth_chips: i32,
    pub growth_mult: i32,
    pub lager_rarity: Rarity,
}

pub const HAND_DEFS: [HandBaseDef; 9] = [
    HandBaseDef { hand: HandType::StraightFlush, base_chips: 100, base_mult: 10, growth_chips: 40, growth_mult: 5, lager_rarity: Rarity::Q4 },
    HandBaseDef { hand: HandType::FourOfAKind,   base_chips: 80,  base_mult: 8,  growth_chips: 40, growth_mult: 4, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::FullHouse,     base_chips: 60,  base_mult: 6,  growth_chips: 25, growth_mult: 3, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::Flush,         base_chips: 50,  base_mult: 6,  growth_chips: 15, growth_mult: 3, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::Straight,      base_chips: 40,  base_mult: 4,  growth_chips: 30, growth_mult: 3, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::ThreeOfAKind,  base_chips: 40,  base_mult: 3,  growth_chips: 20, growth_mult: 2, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::TwoPair,       base_chips: 40,  base_mult: 2,  growth_chips: 20, growth_mult: 2, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::OnePair,       base_chips: 30,  base_mult: 2,  growth_chips: 15, growth_mult: 2, lager_rarity: Rarity::Q3 },
    HandBaseDef { hand: HandType::HighCard,      base_chips: 10,  base_mult: 1,  growth_chips: 10, growth_mult: 2, lager_rarity: Rarity::Q3 },
];

#[inline]
pub fn hand_base_values(hand: HandType, level: u16) -> (i32, i32) {
    let d = HAND_DEFS[hand.idx()];
    let lv_delta = (level.saturating_sub(1)) as i32;
    (d.base_chips + d.growth_chips * lv_delta, d.base_mult + d.growth_mult * lv_delta)
}

#[derive(Clone, Copy, Debug)]
pub struct InformantDef {
    pub id: u8,
    pub name: &'static str,
    pub rarity: Rarity,
    pub base_buy: i32,
}

/// All 72 Informants indexed by `id - 1`.
pub const INFORMANT_DEFS: [InformantDef; 72] = [
    InformantDef { id: 1,  name: "Frost Crown",          rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 2,  name: "Bloodrose Crown",      rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 3,  name: "Crescent Crown",       rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 4,  name: "Windswept Crown",      rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 5,  name: "Pair Crown",           rarity: Rarity::Q1, base_buy: 3 },
    InformantDef { id: 6,  name: "Trio Crown",           rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 7,  name: "Mirror Crown",         rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 8,  name: "Flow Crown",           rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 9,  name: "Family Crown",         rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 10, name: "Gemini Crown",         rarity: Rarity::Q1, base_buy: 3 },
    InformantDef { id: 11, name: "Triple Crown",         rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 12, name: "Synergy Crown",        rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 13, name: "Consecutive Crown",    rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 14, name: "Lineage Crown",        rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 15, name: "Radiatio",             rarity: Rarity::Q1, base_buy: 3 },
    InformantDef { id: 16, name: "Wax Collector",        rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 17, name: "Silverium Insight",    rarity: Rarity::Q1, base_buy: 6 },
    InformantDef { id: 18, name: "Clemency",             rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 19, name: "Family Ties",          rarity: Rarity::Q3, base_buy: 8 },
    InformantDef { id: 20, name: "Alliance",             rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 21, name: "The Deal",             rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 22, name: "Betrayal",             rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 23, name: "Austerity",            rarity: Rarity::Q4, base_buy: 8 },
    InformantDef { id: 24, name: "Frugality",            rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 25, name: "Commoner's Chronicle", rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 26, name: "Odd Supremacy",        rarity: Rarity::Q2, base_buy: 8 },
    InformantDef { id: 27, name: "Even Supremacy",       rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 28, name: "Rhythm Crown",         rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 29, name: "Leap of Faith",        rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 30, name: "Straight and Narrow",  rarity: Rarity::Q3, base_buy: 8 },
    InformantDef { id: 31, name: "Ensemble",             rarity: Rarity::Q3, base_buy: 5 },
    InformantDef { id: 32, name: "Elite Privilege",      rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 33, name: "Grand Debut",          rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 34, name: "Encore",               rarity: Rarity::Q3, base_buy: 6 },
    InformantDef { id: 35, name: "Coronation",           rarity: Rarity::Q4, base_buy: 8 },
    InformantDef { id: 36, name: "Cornered Crown",       rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 37, name: "Chaos Crown",          rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 38, name: "The Benevolent",       rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 39, name: "Chaos Summoner",       rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 40, name: "Acquaintances",        rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 41, name: "Fortune Crown",        rarity: Rarity::Q2, base_buy: 5 },
    InformantDef { id: 42, name: "Final Throes",         rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 43, name: "Professional Quaffer", rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 44, name: "The Lurker",           rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 45, name: "Convergence Crown",    rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 46, name: "Wonder Crown",         rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 47, name: "Devouring Crown",      rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 48, name: "The Privileged",       rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 49, name: "The Fastidious",       rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 50, name: "Ouroboros Crown",      rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 51, name: "Goodwill Crown",       rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 52, name: "Favoured Crown",       rarity: Rarity::Q2, base_buy: 7 },
    InformantDef { id: 53, name: "Streak Crown",         rarity: Rarity::Q2, base_buy: 4 },
    InformantDef { id: 54, name: "Twin Crown",           rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 55, name: "Double Dealer",        rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 56, name: "Solitary Crown",       rarity: Rarity::Q3, base_buy: 8 },
    InformantDef { id: 57, name: "Horned Crown",         rarity: Rarity::Q3, base_buy: 8 },
    InformantDef { id: 58, name: "Refreshing Approach",  rarity: Rarity::Q4, base_buy: 8 },
    InformantDef { id: 59, name: "Higher Education",     rarity: Rarity::Q2, base_buy: 5 },
    InformantDef { id: 60, name: "Diversity Set",        rarity: Rarity::Q1, base_buy: 3 },
    InformantDef { id: 61, name: "Cajoling",             rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 62, name: "Complete Set",         rarity: Rarity::Q1, base_buy: 5 },
    InformantDef { id: 63, name: "Duality Crown",        rarity: Rarity::Q1, base_buy: 4 },
    InformantDef { id: 64, name: "Sacrificial Crown",    rarity: Rarity::Q1, base_buy: 3 },
    InformantDef { id: 65, name: "Thief",                rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 66, name: "Spy",                  rarity: Rarity::Q4, base_buy: 8 },
    InformantDef { id: 67, name: "Assassin",             rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 68, name: "Speculator",           rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 69, name: "Collector",            rarity: Rarity::Q3, base_buy: 8 },
    InformantDef { id: 70, name: "Miser",                rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 71, name: "High Stability",       rarity: Rarity::Q2, base_buy: 6 },
    InformantDef { id: 72, name: "Heir Crown",           rarity: Rarity::Q1, base_buy: 5 },
];

#[inline]
pub fn informant_def(id: u8) -> InformantDef {
    debug_assert!((1..=72).contains(&id));
    INFORMANT_DEFS[(id - 1) as usize]
}

/// Non-monotonic mixed-pool weight for Informants by rarity (`Q1=128, Q2=57, Q3=71, Q4=89`).
#[inline]
pub fn informant_shop_weight(id: u8) -> u32 {
    match informant_def(id).rarity {
        Rarity::Q1 => 128,
        Rarity::Q2 => 57,
        Rarity::Q3 => 71,
        Rarity::Q4 => 89,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WaxSealDef {
    pub id: u8,
    pub name: &'static str,
    pub min_targets: u8,
    pub max_targets: u8,
    pub buy: i32,
    pub sell: i32,
    pub mixed_weight: u32,     // weight in mixed pools 10001/10601/10701/10801
    pub dedicated_weight: u32, // weight in dedicated slot-4 pool 103
}

/// 18 Wax Seal definitions (index `id - 1`); #16 Fission has 0 shop weight (excluded from clean rules).
pub const WAX_SEAL_DEFS: [WaxSealDef; 18] = [
    WaxSealDef { id: 1,  name: "Empowerment",       min_targets: 1, max_targets: 2, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 2,  name: "Ascension",         min_targets: 1, max_targets: 2, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 3,  name: "Alchemy",           min_targets: 1, max_targets: 1, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 4,  name: "Data Leak",         min_targets: 0, max_targets: 0, buy: 4, sell: 3, mixed_weight: 72,  dedicated_weight: 500 },
    WaxSealDef { id: 5,  name: "Frost Over",        min_targets: 1, max_targets: 3, buy: 2, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 6,  name: "Spout Wings",       min_targets: 1, max_targets: 3, buy: 2, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 7,  name: "Verdant Growth",    min_targets: 1, max_targets: 3, buy: 2, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 8,  name: "Moonlight Fervour", min_targets: 1, max_targets: 3, buy: 2, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 9,  name: "Transformation",    min_targets: 1, max_targets: 1, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 10, name: "Disappearance",     min_targets: 1, max_targets: 1, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 11, name: "Offering",          min_targets: 1, max_targets: 1, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 12, name: "Chains",            min_targets: 1, max_targets: 1, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 13, name: "Deterrence",        min_targets: 1, max_targets: 1, buy: 5, sell: 2, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 14, name: "Affectation",       min_targets: 1, max_targets: 1, buy: 6, sell: 3, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 15, name: "Ingratiation",      min_targets: 1, max_targets: 1, buy: 7, sell: 3, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 16, name: "Fission",           min_targets: 1, max_targets: 1, buy: 5, sell: 2, mixed_weight: 0,   dedicated_weight: 0   },
    WaxSealDef { id: 17, name: "Opportunity",       min_targets: 1, max_targets: 1, buy: 3, sell: 1, mixed_weight: 83,  dedicated_weight: 580 },
    WaxSealDef { id: 18, name: "Decay",             min_targets: 1, max_targets: 2, buy: 3, sell: 1, mixed_weight: 114, dedicated_weight: 800 },
];

pub const SHOP_WAX_SEAL_IDS: [u8; 17] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18];

#[inline]
pub fn wax_seal_def(id: u8) -> WaxSealDef {
    debug_assert!((1..=18).contains(&id));
    WAX_SEAL_DEFS[(id - 1) as usize]
}

/// Edition weights `[8130, 800, 560, 300, 210]` sum = 10000.
pub const EDITION_WEIGHTS: [(Edition, u32); 5] = [
    (Edition::None, 8130),
    (Edition::Fear, 800),
    (Edition::Cunning, 560),
    (Edition::Delight, 300),
    (Edition::Fervour, 210),
];

pub const LAGER_MIXED_WEIGHT: u32 = 159;

#[derive(Clone, Copy, Debug)]
pub struct TierDef {
    pub tier: Tier,
    pub total_rounds: u8,
    pub regular_clear_round: u8,
    pub hell_start_round: u8, // 0 if none
    pub round_reward: i32,
    pub blue_notes: bool,     // Discards -1
    pub fate_bps: u32,        // out of 10000: 0, 1000, 2000, 3000
    pub goals: &'static [i64],
}

const GOALS_T1: [i64; 6] = [120, 225, 300, 1000, 1500, 2000];
const GOALS_T2: [i64; 8] = [150, 225, 300, 1000, 1500, 2000, 3000, 4500];
const GOALS_T3: [i64; 10] = [150, 225, 300, 1000, 1500, 2000, 3000, 4500, 6000, 7000];
const GOALS_T4: [i64; 20] = [
    150, 225, 300, 1000, 1500, 2000, 3000, 4500, 6000, 7000, 10500, 14000,
    16000, 24000, 32000, 35000, 52500, 70000, 75000, 112500,
];
const GOALS_T5: [i64; 20] = [
    150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000,
    20000, 30000, 40000, 43000, 64500, 86000, 95000, 142500,
];
const GOALS_T6: [i64; 22] = [
    150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000,
    20000, 30000, 40000, 43000, 64500, 86000, 95000, 142500, 190000, 210000,
];
const GOALS_T7: [i64; 24] = [
    150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000, 20000, 30000,
    40000, 43000, 64500, 86000, 95000, 142500, 190000, 210000, 315000, 420000,
];
const GOALS_T8: [i64; 24] = [
    150, 225, 300, 1500, 2250, 3000, 4000, 6000, 8000, 10000, 15000, 20000, 25000, 37500,
    50000, 60000, 90000, 120000, 110000, 165000, 220000, 230000, 345000, 460000,
];

pub const TIER_DEFS: [TierDef; 8] = [
    TierDef { tier: Tier::T1, total_rounds: 6,  regular_clear_round: 6,  hell_start_round: 0,  round_reward: 4, blue_notes: false, fate_bps: 0,    goals: &GOALS_T1 },
    TierDef { tier: Tier::T2, total_rounds: 8,  regular_clear_round: 8,  hell_start_round: 0,  round_reward: 4, blue_notes: false, fate_bps: 0,    goals: &GOALS_T2 },
    TierDef { tier: Tier::T3, total_rounds: 10, regular_clear_round: 10, hell_start_round: 0,  round_reward: 4, blue_notes: false, fate_bps: 0,    goals: &GOALS_T3 },
    TierDef { tier: Tier::T4, total_rounds: 20, regular_clear_round: 12, hell_start_round: 13, round_reward: 3, blue_notes: false, fate_bps: 0,    goals: &GOALS_T4 },
    TierDef { tier: Tier::T5, total_rounds: 20, regular_clear_round: 12, hell_start_round: 13, round_reward: 3, blue_notes: false, fate_bps: 0,    goals: &GOALS_T5 },
    TierDef { tier: Tier::T6, total_rounds: 22, regular_clear_round: 12, hell_start_round: 13, round_reward: 3, blue_notes: false, fate_bps: 1000, goals: &GOALS_T6 },
    TierDef { tier: Tier::T7, total_rounds: 24, regular_clear_round: 14, hell_start_round: 15, round_reward: 3, blue_notes: true,  fate_bps: 2000, goals: &GOALS_T7 },
    TierDef { tier: Tier::T8, total_rounds: 24, regular_clear_round: 14, hell_start_round: 15, round_reward: 3, blue_notes: true,  fate_bps: 3000, goals: &GOALS_T8 },
];

#[inline]
pub fn tier_def(tier: Tier) -> TierDef {
    TIER_DEFS[(tier as u8 - 1) as usize]
}
