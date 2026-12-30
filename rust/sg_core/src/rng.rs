use serde::{Deserialize, Serialize};

/// Exact Lua `lc_B_LCGRandom`: (1103515245 * seed + 12345) % 2147483647
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LcgRandom {
    pub seed: u64,
}

impl LcgRandom {
    pub const MOD: u64 = 2_147_483_647;
    pub const MUL: u64 = 1_103_515_245;
    pub const INC: u64 = 12_345;

    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            seed: seed % Self::MOD,
        }
    }

    /// Round shuffle seed: `(BaseSeed * 2654435761 + CurrentRound) % 2147483647`
    #[inline]
    pub fn for_round(base_seed: u64, current_round: u32) -> Self {
        let s = base_seed
            .wrapping_mul(2_654_435_761)
            .wrapping_add(current_round as u64)
            % Self::MOD;
        Self { seed: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.seed = (self.seed.wrapping_mul(Self::MUL).wrapping_add(Self::INC)) % Self::MOD;
        self.seed
    }

    /// Returns an integer in `1..=max` (Lua `randomInt(max)` convention).
    #[inline]
    pub fn random_int_1_to(&mut self, max: u32) -> u32 {
        debug_assert!(max > 0);
        ((self.next_u64() % (max as u64)) as u32) + 1
    }

    /// Returns an integer in `0..max`.
    #[inline]
    pub fn next_usize(&mut self, max: usize) -> usize {
        debug_assert!(max > 0);
        (self.next_u64() as usize) % max
    }

    /// Fisher-Yates shuffle matching deterministic round deck shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Fast SplitMix64 PRNG for MCTS determinization & parallel VecEnv sampling (strictly separate from game LCG).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, max: usize) -> usize {
        debug_assert!(max > 0);
        (self.next_u64() as usize) % max
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}
