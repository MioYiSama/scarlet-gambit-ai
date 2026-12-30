use rayon::prelude::*;

use crate::obs::{
    encode_obs, EncodedObs, F_CAND, F_DECK, F_GLOBAL, F_HAND, F_JOKER, F_LEVEL, F_SHOP, F_WAX,
    MAX_CANDS, MAX_HAND, MAX_JOKERS, NUM_HAND_TYPES, NUM_PLAY_TYPES, NUM_SHOP_ACTIONS,
    NUM_SHOP_SLOTS, NUM_WAX_SLOTS,
};
use crate::rng::FastRng;
use crate::solver::{apply_canonical_joker_order, apply_optimal_joker_order_for_play};
use crate::state::GameState;
use crate::types::{Action, Character, Phase, Tier};

/// Decoded action coming back from Python dual-policy heads for one env slot.
#[derive(Clone, Copy, Debug)]
pub struct PolicyAction {
    /// For Shop phase: discrete action `0..20`. For Playing phase: `play_type` `0..16`.
    pub primary: u8,
    /// For Play (`primary==0`): Pareto candidate index `0..num_cands`.
    /// For Discard (`primary==1`) or card-targeting WaxSeal (`primary==2|3`): card bitmask `u16`.
    pub sub_arg: u16,
}

/// Completed episode stats reported back to Python for logging & curriculum updates.
#[derive(Clone, Copy, Debug)]
pub struct EpisodeOutcome {
    pub env_idx: usize,
    pub character: u8,
    pub tier: u8,
    pub won_r14: bool,
    pub won_r24: bool,
    pub rounds_reached: u8,
    pub max_hand_score: i64,
    pub from_failure_restart: bool,
}

/// Packed contiguous flat batch of observations for fast zero-overhead transfer to PyTorch.
pub struct BatchObsBuffers {
    pub num_envs: usize,
    pub is_shop: Vec<u8>,
    pub hand_feats: Vec<f32>,
    pub hand_mask: Vec<u8>,
    pub joker_ids: Vec<u8>,
    pub joker_feats: Vec<f32>,
    pub shop_item_ids: Vec<u8>,
    pub shop_feats: Vec<f32>,
    pub wax_ids: Vec<u8>,
    pub wax_feats: Vec<f32>,
    pub level_feats: Vec<f32>,
    pub deck_feats: Vec<f32>,
    pub global_feats: Vec<f32>,
    pub cand_feats: Vec<f32>,
    pub cand_card_bits: Vec<f32>,
    pub cand_valid: Vec<u8>,
    pub play_type_mask: Vec<u8>,
    pub shop_action_mask: Vec<u8>,
    pub wax_target_bounds: Vec<u8>,
}

impl BatchObsBuffers {
    pub fn from_obs_slice(obs_list: &[EncodedObs]) -> Self {
        let b = obs_list.len();
        let mut out = Self {
            num_envs: b,
            is_shop: Vec::with_capacity(b),
            hand_feats: Vec::with_capacity(b * MAX_HAND * F_HAND),
            hand_mask: Vec::with_capacity(b * MAX_HAND),
            joker_ids: Vec::with_capacity(b * MAX_JOKERS),
            joker_feats: Vec::with_capacity(b * MAX_JOKERS * F_JOKER),
            shop_item_ids: Vec::with_capacity(b * NUM_SHOP_SLOTS),
            shop_feats: Vec::with_capacity(b * NUM_SHOP_SLOTS * F_SHOP),
            wax_ids: Vec::with_capacity(b * NUM_WAX_SLOTS),
            wax_feats: Vec::with_capacity(b * NUM_WAX_SLOTS * F_WAX),
            level_feats: Vec::with_capacity(b * NUM_HAND_TYPES * F_LEVEL),
            deck_feats: Vec::with_capacity(b * F_DECK),
            global_feats: Vec::with_capacity(b * F_GLOBAL),
            cand_feats: Vec::with_capacity(b * MAX_CANDS * F_CAND),
            cand_card_bits: Vec::with_capacity(b * MAX_CANDS * MAX_HAND),
            cand_valid: Vec::with_capacity(b * MAX_CANDS),
            play_type_mask: Vec::with_capacity(b * NUM_PLAY_TYPES),
            shop_action_mask: Vec::with_capacity(b * NUM_SHOP_ACTIONS),
            wax_target_bounds: Vec::with_capacity(b * 4),
        };
        for o in obs_list {
            out.is_shop.push(o.is_shop);
            out.hand_feats.extend_from_slice(&o.hand_feats);
            out.hand_mask.extend_from_slice(&o.hand_mask);
            out.joker_ids.extend_from_slice(&o.joker_ids);
            out.joker_feats.extend_from_slice(&o.joker_feats);
            out.shop_item_ids.extend_from_slice(&o.shop_item_ids);
            out.shop_feats.extend_from_slice(&o.shop_feats);
            out.wax_ids.extend_from_slice(&o.wax_ids);
            out.wax_feats.extend_from_slice(&o.wax_feats);
            out.level_feats.extend_from_slice(&o.level_feats);
            out.deck_feats.extend_from_slice(&o.deck_feats);
            out.global_feats.extend_from_slice(&o.global_feats);
            out.cand_feats.extend_from_slice(&o.cand_feats);
            out.cand_card_bits.extend_from_slice(&o.cand_card_bits);
            out.cand_valid.extend_from_slice(&o.cand_valid);
            out.play_type_mask.extend_from_slice(&o.play_type_mask);
            out.shop_action_mask.extend_from_slice(&o.shop_action_mask);
            out.wax_target_bounds.extend_from_slice(&o.wax_target_bounds);
        }
        out
    }
}

/// 24-thread Rayon Vectorized Scarlet Gambit Environment with:
/// - 6-character joint training (or focused character weights)
/// - Difficulty curriculum (min_tier..=max_tier, goal_scale)
/// - Failure-Driven Restarts (stores R10-R24 shop snapshots right before deaths and replays them with probability `failure_restart_prob`)
pub struct VecEnv {
    pub envs: Vec<GameState>,
    pub obs_cache: Vec<EncodedObs>,
    pub last_shop_snapshot: Vec<Option<GameState>>,
    pub from_failure_restart: Vec<bool>,
    pub env_rngs: Vec<FastRng>,

    // Curriculum & Sampling config
    pub min_tier: u8,
    pub max_tier: u8,
    pub goal_scale: f64,
    pub char_weights: [f64; 6],
    pub failure_restart_prob: f64,

    // Failure-Driven Restart replay buffer (ring buffer of hard R10-R24 pre-death shop snapshots)
    pub failure_buffer: Vec<GameState>,
    pub failure_buf_cap: usize,
    pub failure_buf_cursor: usize,

    pub next_seed: u64,
    pub eval_mode: bool,
    /// 0 = Lexicographic clear-first (default); 1 = Pure MaxHandScore only (zero clear/survival reward).
    pub reward_mode: u8,
}

impl VecEnv {
    pub fn new(num_envs: usize, base_seed: u64, min_tier: u8, max_tier: u8, goal_scale: f64) -> Self {
        let mut ve = Self {
            envs: Vec::with_capacity(num_envs),
            obs_cache: Vec::with_capacity(num_envs),
            last_shop_snapshot: vec![None; num_envs],
            from_failure_restart: vec![false; num_envs],
            env_rngs: (0..num_envs)
                .map(|i| FastRng::new(base_seed.wrapping_add((i as u64 + 1) * 0x9E37_79B9)))
                .collect(),
            min_tier: min_tier.clamp(1, 8),
            max_tier: max_tier.clamp(1, 8),
            goal_scale,
            char_weights: [1.0; 6],
            failure_restart_prob: 0.0,
            failure_buffer: Vec::with_capacity(512),
            failure_buf_cap: 512,
            failure_buf_cursor: 0,
            next_seed: base_seed.wrapping_add(100_000),
            eval_mode: false,
            reward_mode: 0,
        };
        for i in 0..num_envs {
            let st = ve.spawn_fresh_state(i);
            let (obs, _) = encode_obs(&st);
            ve.envs.push(st);
            ve.obs_cache.push(obs);
        }
        ve
    }

    pub fn set_reward_mode(&mut self, mode: u8) {
        self.reward_mode = mode;
    }

    pub fn set_curriculum(
        &mut self,
        min_tier: u8,
        max_tier: u8,
        goal_scale: f64,
        failure_restart_prob: f64,
        char_weights: [f64; 6],
    ) {
        self.min_tier = min_tier.clamp(1, 8);
        self.max_tier = max_tier.clamp(self.min_tier, 8);
        self.goal_scale = goal_scale.clamp(0.4, 1.5);
        self.failure_restart_prob = failure_restart_prob.clamp(0.0, 0.5);
        self.char_weights = char_weights;
    }

    /// Reset all envs to exact deterministic `(character, tier, seed)` pairs for parallel evaluation!
    pub fn reset_exact(&mut self, specs: &[(u8, u8, u64)]) {
        self.eval_mode = true;
        assert_eq!(specs.len(), self.envs.len());
        self.envs = specs
            .par_iter()
            .map(|&(ch, tr, seed)| {
                let mut st = GameState::new(Character::from_idx(ch as usize), Tier::from_u8(tr), seed);
                apply_canonical_joker_order(&mut st);
                st
            })
            .collect();
        self.obs_cache = self.envs.par_iter().map(|s| encode_obs(s).0).collect();
        for i in 0..self.envs.len() {
            self.last_shop_snapshot[i] = None;
            self.from_failure_restart[i] = false;
        }
    }

    fn sample_character(&mut self, env_idx: usize) -> Character {
        let sum: f64 = self.char_weights.iter().sum();
        if sum <= 0.0 {
            return Character::from_idx(env_idx % 6);
        }
        let mut r = self.env_rngs[env_idx].next_f64() * sum;
        for i in 0..6 {
            r -= self.char_weights[i];
            if r <= 0.0 {
                return Character::from_idx(i);
            }
        }
        Character::Gratia
    }

    fn spawn_fresh_state(&mut self, env_idx: usize) -> GameState {
        let ch = self.sample_character(env_idx);
        let span = (self.max_tier - self.min_tier) as usize + 1;
        let tier_u8 = self.min_tier + (self.env_rngs[env_idx].next_usize(span) as u8);
        let seed = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        let mut st = GameState::new_with_goal_scale(ch, Tier::from_u8(tier_u8), seed, self.goal_scale);
        apply_canonical_joker_order(&mut st);
        st
    }

    pub fn get_obs_batch(&self) -> BatchObsBuffers {
        BatchObsBuffers::from_obs_slice(&self.obs_cache)
    }

    /// Encode an engine `Action` into a `PolicyAction` (used for heuristic warm-start & Stage 2 search distillation).
    pub fn encode_action(state: &GameState, obs: &EncodedObs, act: Action) -> PolicyAction {
        if state.phase == Phase::Shop {
            let p = match act {
                Action::BuyShop(s) => s.min(3),
                Action::SellInformant(i) => 4 + i.min(9),
                Action::SellWaxSeal(s) => 14 + s.min(1),
                Action::UseWaxSeal { slot, .. } => 16 + slot.min(1),
                Action::RefreshShop => 18,
                _ => 19,
            };
            PolicyAction { primary: p, sub_arg: 0 }
        } else {
            match act {
                Action::Play(mask) => {
                    let ci = (0..(obs.num_cands as usize))
                        .find(|&i| obs.cand_masks[i] == mask)
                        .unwrap_or(0);
                    PolicyAction {
                        primary: 0,
                        sub_arg: ci as u16,
                    }
                }
                Action::Discard(mask) => PolicyAction {
                    primary: 1,
                    sub_arg: mask,
                },
                Action::UseWaxSeal { slot, target_mask } => PolicyAction {
                    primary: 2 + slot.min(1),
                    sub_arg: target_mask,
                },
                Action::SellInformant(i) => PolicyAction {
                    primary: 4 + i.min(9),
                    sub_arg: 0,
                },
                Action::SellWaxSeal(s) => PolicyAction {
                    primary: 14 + s.min(1),
                    sub_arg: 0,
                },
                _ => PolicyAction { primary: 0, sub_arg: 0 },
            }
        }
    }

    /// Compute Exponential High-Score Teacher actions for all environments in parallel!
    /// Used for breaking the PerJoker local optimum via BC warm-start & exploration.
    pub fn highscore_actions_batch(&mut self) -> Vec<PolicyAction> {
        self.envs
            .par_iter()
            .zip(self.obs_cache.par_iter())
            .zip(self.env_rngs.par_iter_mut())
            .map(|((st, obs), rng)| {
                let act = match st.phase {
                    Phase::Playing => crate::highscore::highscore_play_action(st, rng),
                    Phase::Shop => crate::highscore::highscore_shop_action(st, rng),
                    _ => Action::LeaveShop,
                };
                Self::encode_action(st, obs, act)
            })
            .collect()
    }

    /// Compute heuristic actions for all environments in parallel (used for fast warm-start / sanity test).
    pub fn heuristic_actions_batch(&mut self, use_local_search: bool) -> Vec<PolicyAction> {
        self.envs
            .par_iter()
            .zip(self.obs_cache.par_iter())
            .zip(self.env_rngs.par_iter_mut())
            .map(|((st, obs), rng)| {
                let act = match st.phase {
                    Phase::Playing => crate::heuristic::heuristic_play_action(st, rng, use_local_search),
                    Phase::Shop => crate::heuristic::heuristic_shop_action(st, rng, use_local_search),
                    _ => Action::LeaveShop,
                };
                Self::encode_action(st, obs, act)
            })
            .collect()
    }

    /// Compute SO-ISMCTS + Value-Guided Shop Tree Search actions for all environments in parallel!
    /// Used for Stage 2 Search-Guided Expert Iteration / Distillation.
    pub fn search_actions_batch(&mut self, cfg: crate::search::SearchConfig) -> Vec<PolicyAction> {
        self.envs
            .par_iter()
            .zip(self.obs_cache.par_iter())
            .zip(self.env_rngs.par_iter_mut())
            .map(|((st, obs), rng)| {
                let act = match st.phase {
                    Phase::Playing => {
                        crate::search::search_in_round_so_ismcts(st, cfg, None, rng).best_action
                    }
                    Phase::Shop => {
                        crate::search::search_shop_tree(st, cfg, None, None, rng).best_action
                    }
                    _ => Action::LeaveShop,
                };
                Self::encode_action(st, obs, act)
            })
            .collect()
    }

    /// Extract deterministic `LeaveShop` leaf observations for all currently-in-Shop envs
    /// so Python can evaluate all leaves in a single batched GPU Critic pass!
    pub fn get_shop_leaves_batch(&self, max_leaves: usize) -> (Vec<usize>, Vec<EncodedObs>) {
        let mut counts = Vec::with_capacity(self.envs.len());
        let mut all_obs = Vec::new();
        for st in &self.envs {
            if st.phase == Phase::Shop {
                let leaves = crate::search::get_shop_leaves_for_critic(st, max_leaves);
                counts.push(leaves.len());
                for (_, lst) in leaves {
                    all_obs.push(encode_obs(&lst).0);
                }
            } else {
                counts.push(0);
            }
        }
        (counts, all_obs)
    }

    /// Compute Neural-Guided SO-ISMCTS + Value-Guided Shop Tree Search actions in parallel!
    /// Accepts per-env root `v_r24`, top Play candidate priors, top pointer Discard masks,
    /// shop policy priors, and full lexicographic neural critic values `(v_r24, v_rounds, v_return, v_log_max)` for shop leaves!
    pub fn neural_search_actions_batch(
        &mut self,
        cfg: crate::search::SearchConfig,
        root_v_r24: &[f64],
        play_cand_priors: &[Vec<(u16, f64)>],
        extra_discards: &[Vec<(u16, f64)>],
        shop_policy_priors: &[Vec<f64>],
        shop_leaf_vals: &[Vec<crate::search::NeuralLeafValue>],
    ) -> Vec<PolicyAction> {
        self.envs
            .par_iter()
            .zip(self.obs_cache.par_iter())
            .zip(self.env_rngs.par_iter_mut())
            .enumerate()
            .map(|(i, ((st, obs), rng))| {
                let act = match st.phase {
                    Phase::Playing => {
                        let mut hints = crate::search::NeuralHints {
                            v_r24: root_v_r24.get(i).copied(),
                            action_priors: Vec::new(),
                            extra_discard_masks: extra_discards.get(i).cloned().unwrap_or_default(),
                        };
                        if let Some(cpriors) = play_cand_priors.get(i) {
                            for &(ci, prob) in cpriors {
                                let idx = ci as usize;
                                if idx < obs.num_cands as usize {
                                    let mask = obs.cand_masks[idx];
                                    if mask != 0 {
                                        hints.action_priors.push((Action::Play(mask), prob));
                                    }
                                }
                            }
                        }
                        if let Some(dp) = extra_discards.get(i) {
                            for &(dm, prob) in dp {
                                if dm != 0 {
                                    hints.action_priors.push((Action::Discard(dm), prob));
                                }
                            }
                        }
                        crate::search::search_in_round_so_ismcts(st, cfg, Some(&hints), rng)
                            .best_action
                    }
                    Phase::Shop => {
                        let lv_opt = shop_leaf_vals
                            .get(i)
                            .map(|v| v.as_slice())
                            .filter(|s| !s.is_empty());
                        let mut sp_arr = [0.0f64; 20];
                        let sp_opt = shop_policy_priors.get(i).and_then(|v| {
                            if v.len() == 20 {
                                sp_arr.copy_from_slice(v);
                                Some(&sp_arr)
                            } else {
                                None
                            }
                        });
                        crate::search::search_shop_tree(st, cfg, lv_opt, sp_opt, rng).best_action
                    }
                    _ => Action::LeaveShop,
                };
                Self::encode_action(st, obs, act)
            })
            .collect()
    }

    /// Decode PolicyAction into an engine `Action` using cached `obs_cache[env_idx]`.
    fn decode_action(state: &GameState, obs: &EncodedObs, act: PolicyAction) -> Action {
        if state.phase == Phase::Shop {
            match act.primary {
                0..=3 => Action::BuyShop(act.primary),
                4..=13 => Action::SellInformant(act.primary - 4),
                14..=15 => Action::SellWaxSeal(act.primary - 14),
                16..=17 => Action::UseWaxSeal {
                    slot: act.primary - 16,
                    target_mask: 0,
                },
                18 => Action::RefreshShop,
                _ => Action::LeaveShop,
            }
        } else {
            match act.primary {
                0 => {
                    let ci = (act.sub_arg as usize).min((obs.num_cands as usize).saturating_sub(1));
                    let mask = obs.cand_masks[ci];
                    if mask == 0 {
                        Action::Play(1)
                    } else {
                        Action::Play(mask)
                    }
                }
                1 => {
                    let m = act.sub_arg;
                    if m == 0 {
                        Action::Play(obs.cand_masks[0].max(1))
                    } else {
                        Action::Discard(m)
                    }
                }
                2 | 3 => Action::UseWaxSeal {
                    slot: act.primary - 2,
                    target_mask: act.sub_arg,
                },
                4..=13 => Action::SellInformant(act.primary - 4),
                14..=15 => Action::SellWaxSeal(act.primary - 14),
                _ => Action::Play(obs.cand_masks[0].max(1)),
            }
        }
    }

    /// Step all environments in parallel via Rayon!
    /// Returns `(rewards, dones, outcomes)`.
    pub fn step_batch(&mut self, actions: &[PolicyAction]) -> (Vec<f32>, Vec<u8>, Vec<EpisodeOutcome>) {
        let n = self.envs.len();
        assert_eq!(actions.len(), n);
        let reward_mode = self.reward_mode;

        // Step every env in parallel!
        let step_results: Vec<(f32, bool, Option<GameState>, Option<EpisodeOutcome>)> = self
            .envs
            .par_iter_mut()
            .zip(self.obs_cache.par_iter())
            .zip(self.last_shop_snapshot.par_iter_mut())
            .zip(self.from_failure_restart.par_iter())
            .enumerate()
            .map(|(i, (((st, obs), snap), &from_fail))| {
                if matches!(st.phase, Phase::Won | Phase::Lost) {
                    return (0.0, false, None, None);
                }
                let prev_phase = st.phase;
                let prev_round = st.current_round;
                let prev_max_hand = st.max_hand_score;
                let prev_reached_r14 = st.reached_regular_clear;

                // Snapshot right when leaving shop on R3..R24 for Failure-Driven Restarts!
                let decoded = Self::decode_action(st, obs, actions[i]);
                if matches!(decoded, Action::LeaveShop) && prev_phase == Phase::Shop && prev_round >= 3 {
                    *snap = Some(st.clone());
                }

                if let Action::Play(mask) = decoded {
                    apply_optimal_joker_order_for_play(st, mask);
                } else {
                    apply_canonical_joker_order(st);
                }

                let mut info = st.step(decoded);
                if !info.valid {
                    // Safe fallback so training never stalls on an invalid edge action
                    let fallback = if st.phase == Phase::Shop {
                        Action::LeaveShop
                    } else {
                        Action::Play(obs.cand_masks[0].max(1))
                    };
                    info = st.step(fallback);
                }
                apply_canonical_joker_order(st);

                let mut reward = 0.0f32;
                if reward_mode == 1 {
                    // PURE MaxHandScore objective: ZERO round-clear, R14, R24, target-progress, or loss rewards!
                    // Telescoping potential sum_t r_t = ln(1 + final_max_hand_score).
                    if st.max_hand_score > prev_max_hand {
                        let d_log = ((st.max_hand_score.max(0) as f64).ln_1p()
                            - (prev_max_hand.max(0) as f64).ln_1p()) as f32;
                        reward += d_log;
                    }
                } else if reward_mode == 2 {
                    // CONVEX Exponential High-Score objective (ZERO clear/survival reward!):
                    // Potential f(M) = ln(1+M) + 0.08 * max(0, ln(1+M) - 12)^2
                    // Strongly accelerates marginal gradient above 10M -> 100M -> 1B -> 1T+!
                    if st.max_hand_score > prev_max_hand {
                        let phi = |x: i64| -> f64 {
                            let l = (x.max(0) as f64).ln_1p();
                            let exc = (l - 12.0).max(0.0);
                            l + 0.08 * exc * exc
                        };
                        reward += (phi(st.max_hand_score) - phi(prev_max_hand)) as f32;
                    }
                } else {
                    // Strictly lexicographic dense + terminal reward shaping:
                    // Priority 1: Clear every round (especially R14 & R24!).
                    // Priority 2: Only when clearing a round (and especially R24 clear!), add small log(MaxHandScore) bonus!
                    if info.round_won {
                        // Progressive round-clear reward (higher weight on R10..R24!)
                        let r = prev_round as f32;
                        reward += 0.35 + 0.045 * r;
                        if !prev_reached_r14 && st.reached_regular_clear {
                            reward += 2.5; // Regular clear (R14) milestone!
                        }
                        // Tiny secondary MaxHandScore signal on safe clear
                        if st.max_hand_score > prev_max_hand {
                            let d_log = ((st.max_hand_score as f64).ln_1p()
                                - (prev_max_hand as f64).ln_1p()) as f32;
                            reward += 0.02 * d_log;
                        }
                    } else if matches!(decoded, Action::Play(_)) && !info.game_over {
                        // Mild progress shaping toward round target
                        if let Some(po) = info.play_outcome {
                            let frac = ((po.score as f64) / (st.target_score.max(1) as f64)).clamp(0.0, 1.0) as f32;
                            reward += 0.06 * frac;
                        }
                    }
                }

                if info.game_over {
                    let outcome = EpisodeOutcome {
                        env_idx: i,
                        character: st.character as u8,
                        tier: st.tier as u8,
                        won_r14: st.reached_regular_clear,
                        won_r24: info.won_run,
                        rounds_reached: st.current_round,
                        max_hand_score: st.max_hand_score,
                        from_failure_restart: from_fail,
                    };
                    let failed_snap = if !info.won_run && st.current_round >= 4 {
                        snap.take()
                    } else {
                        None
                    };
                    if reward_mode == 0 {
                        if info.won_run {
                            // HUGE primary clear reward + lexicographic MaxHandScore bonus ONLY on full clear!
                            let score_bonus = (((st.max_hand_score.max(1) as f64).ln_1p() - 12.0).max(0.0) as f32) * 0.15;
                            reward += 10.0 + score_bonus;
                        } else {
                            reward -= 1.5;
                        }
                    }
                    (reward, true, failed_snap, Some(outcome))
                } else {
                    (reward, false, None, None)
                }
            })
            .collect();

        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut outcomes = Vec::new();
        let mut to_reset = Vec::new();

        for (i, (r, done, failed_snap, outcome)) in step_results.into_iter().enumerate() {
            rewards.push(r);
            dones.push(if done { 1 } else { 0 });
            if let Some(fs) = failed_snap {
                if !self.eval_mode {
                    if self.failure_buffer.len() < self.failure_buf_cap {
                        self.failure_buffer.push(fs);
                    } else {
                        self.failure_buffer[self.failure_buf_cursor] = fs;
                        self.failure_buf_cursor = (self.failure_buf_cursor + 1) % self.failure_buf_cap;
                    }
                }
            }
            if let Some(o) = outcome {
                outcomes.push(o);
            }
            if done && !self.eval_mode {
                to_reset.push(i);
            }
        }

        // Auto-reset finished training environments (with Failure-Driven Restarts!)
        for i in to_reset {
            self.last_shop_snapshot[i] = None;
            let use_failure = !self.failure_buffer.is_empty()
                && self.env_rngs[i].next_f64() < self.failure_restart_prob;
            if use_failure {
                let idx = self.env_rngs[i].next_usize(self.failure_buffer.len());
                let mut snap = self.failure_buffer[idx].clone();
                // Determinize deck/rng so each failure restart explores fresh draws!
                snap = snap.determinize_for_mcts(&mut self.env_rngs[i]);
                apply_canonical_joker_order(&mut snap);
                self.envs[i] = snap;
                self.from_failure_restart[i] = true;
            } else {
                self.envs[i] = self.spawn_fresh_state(i);
                self.from_failure_restart[i] = false;
            }
        }

        // Re-encode observations in parallel!
        self.obs_cache = self
            .envs
            .par_iter()
            .map(|st| {
                if matches!(st.phase, Phase::Playing | Phase::Shop) {
                    encode_obs(st).0
                } else {
                    EncodedObs::default()
                }
            })
            .collect();

        (rewards, dones, outcomes)
    }
}
