pub mod benchmark;
pub mod hand;
pub mod heuristic;
pub mod highscore;
pub mod obs;
pub mod rng;
pub mod scoring;
pub mod search;
pub mod seed_cracker;
pub mod solver;
pub mod state;
pub mod tables;
pub mod types;
pub mod vec_env;

#[cfg(test)]
mod tests;

pub fn core_version() -> &'static str {
    "0.1.0"
}
