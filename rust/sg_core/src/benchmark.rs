use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::heuristic::play_full_game_heuristic;
use crate::search::{play_full_game_search, SearchConfig};
use crate::types::{Character, Phase, Tier};

pub const BENCH_SEEDS_PER_CHAR: usize = 100;
pub const BENCH_SEED_BASE: u64 = 10_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunResult {
    pub character: u8,
    pub seed: u64,
    pub won_r14: bool,
    pub won_r24: bool,
    pub rounds_reached: u8,
    pub max_hand_score: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CharacterBenchSummary {
    pub character: String,
    pub games: usize,
    pub r14_clear_rate: f64,
    pub r24_clear_rate: f64,
    pub avg_rounds: f64,
    pub clear_max_hand_median: i64,
    pub clear_max_hand_p90: i64,
    pub clear_max_hand_max: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub label: String,
    pub total_games: usize,
    pub r14_clear_rate: f64,
    pub r24_clear_rate: f64,
    pub avg_rounds: f64,
    pub clear_max_hand_median: i64,
    pub clear_max_hand_p90: i64,
    pub clear_max_hand_max: i64,
    pub per_character: Vec<CharacterBenchSummary>,
}

pub fn summarize_results(label: &str, results: &[RunResult]) -> BenchmarkReport {
    let calc_stats = |slice: &[&RunResult]| -> (f64, f64, f64, i64, i64, i64) {
        let n = slice.len().max(1) as f64;
        let r14 = slice.iter().filter(|r| r.won_r14).count() as f64 / n;
        let r24 = slice.iter().filter(|r| r.won_r24).count() as f64 / n;
        let avg_r = slice.iter().map(|r| r.rounds_reached as f64).sum::<f64>() / n;
        let mut cleared_scores: Vec<i64> = slice
            .iter()
            .filter(|r| r.won_r24)
            .map(|r| r.max_hand_score)
            .collect();
        cleared_scores.sort_unstable();
        let (med, p90, mx) = if cleared_scores.is_empty() {
            (0, 0, 0)
        } else {
            let len = cleared_scores.len();
            let med = cleared_scores[len / 2];
            let p90 = cleared_scores[((len * 9) / 10).min(len - 1)];
            let mx = cleared_scores[len - 1];
            (med, p90, mx)
        };
        (r14, r24, avg_r, med, p90, mx)
    };

    let mut per_character = Vec::with_capacity(Character::COUNT);
    for &ch in &Character::ALL {
        let sub: Vec<&RunResult> = results.iter().filter(|r| r.character == ch as u8).collect();
        let (r14, r24, avg_r, med, p90, mx) = calc_stats(&sub);
        per_character.push(CharacterBenchSummary {
            character: ch.name().to_string(),
            games: sub.len(),
            r14_clear_rate: r14,
            r24_clear_rate: r24,
            avg_rounds: avg_r,
            clear_max_hand_median: med,
            clear_max_hand_p90: p90,
            clear_max_hand_max: mx,
        });
    }

    let all_refs: Vec<&RunResult> = results.iter().collect();
    let (r14, r24, avg_r, med, p90, mx) = calc_stats(&all_refs);
    BenchmarkReport {
        label: label.to_string(),
        total_games: results.len(),
        r14_clear_rate: r14,
        r24_clear_rate: r24,
        avg_rounds: avg_r,
        clear_max_hand_median: med,
        clear_max_hand_p90: p90,
        clear_max_hand_max: mx,
        per_character,
    }
}

/// Run the canonical 600-game Tier VIII benchmark (6 characters × 100 fixed seeds) in parallel using Rayon!
pub fn run_heuristic_benchmark_600(use_local_search: bool, seeds_per_char: usize) -> BenchmarkReport {
    let mut jobs: Vec<(Character, u64)> = Vec::with_capacity(Character::COUNT * seeds_per_char);
    for &ch in &Character::ALL {
        for s in 0..seeds_per_char {
            jobs.push((ch, BENCH_SEED_BASE + s as u64));
        }
    }

    let results: Vec<RunResult> = jobs
        .par_iter()
        .map(|&(ch, seed)| {
            let st = play_full_game_heuristic(ch, Tier::T8, seed, use_local_search);
            RunResult {
                character: ch as u8,
                seed,
                won_r14: st.reached_regular_clear,
                won_r24: st.phase == Phase::Won,
                rounds_reached: st.current_round,
                max_hand_score: st.max_hand_score,
            }
        })
        .collect();

    let label = if use_local_search {
        "Day1_Heuristic_LocalSearch"
    } else {
        "Day1_Heuristic_Fast"
    };
    summarize_results(label, &results)
}

/// Run the canonical 600-game Tier VIII benchmark using Rust SO-ISMCTS + Value-Guided Shop Tree Search!
pub fn run_search_benchmark_600(
    label: &str,
    cfg: SearchConfig,
    seeds_per_char: usize,
) -> BenchmarkReport {
    let mut jobs: Vec<(Character, u64)> = Vec::with_capacity(Character::COUNT * seeds_per_char);
    for &ch in &Character::ALL {
        for s in 0..seeds_per_char {
            jobs.push((ch, BENCH_SEED_BASE + s as u64));
        }
    }

    let results: Vec<RunResult> = jobs
        .par_iter()
        .map(|&(ch, seed)| {
            let st = play_full_game_search(ch, Tier::T8, seed, cfg);
            RunResult {
                character: ch as u8,
                seed,
                won_r14: st.reached_regular_clear,
                won_r24: st.phase == Phase::Won,
                rounds_reached: st.current_round,
                max_hand_score: st.max_hand_score,
            }
        })
        .collect();

    summarize_results(label, &results)
}
