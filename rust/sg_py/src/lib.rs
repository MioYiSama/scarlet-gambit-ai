use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use sg_core::obs::{encode_obs, EncodedObs};
use sg_core::rng::{FastRng, LcgRandom};
use sg_core::scoring::evaluate_play_analytical;
use sg_core::search::{
    get_shop_leaves_for_critic, search_in_round_so_ismcts, search_shop_tree, NeuralHints,
    NeuralLeafValue, SearchConfig,
};
use sg_core::seed_cracker::{
    crack_seed_multi as core_crack_seed_multi, default_hand_size,
    predict_rounds as core_predict_rounds, RankOrder, RngMode, ShuffleDir, ShuffleProfile,
};
use sg_core::solver::{
    apply_canonical_joker_order, apply_optimal_joker_order_for_play, canonical_joker_order,
};
use sg_core::state::GameState;
use sg_core::types::{
    Action, Card, Character, Edition, HandType, Informant, Insignia, Phase, ShopItem, Suit, Tier,
};
use sg_core::vec_env::{BatchObsBuffers, PolicyAction, VecEnv};

fn f32_slice_to_pybytes<'py>(py: Python<'py>, data: &[f32]) -> Bound<'py, PyBytes> {
    let byte_len = std::mem::size_of_val(data);
    let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
    PyBytes::new(py, raw)
}

fn batch_obs_to_pydict<'py>(py: Python<'py>, buf: &BatchObsBuffers) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("num_envs", buf.num_envs)?;
    d.set_item("is_shop", PyBytes::new(py, &buf.is_shop))?;
    d.set_item("hand_feats", f32_slice_to_pybytes(py, &buf.hand_feats))?;
    d.set_item("hand_mask", PyBytes::new(py, &buf.hand_mask))?;
    d.set_item("joker_ids", PyBytes::new(py, &buf.joker_ids))?;
    d.set_item("joker_feats", f32_slice_to_pybytes(py, &buf.joker_feats))?;
    d.set_item("shop_item_ids", PyBytes::new(py, &buf.shop_item_ids))?;
    d.set_item("shop_feats", f32_slice_to_pybytes(py, &buf.shop_feats))?;
    d.set_item("wax_ids", PyBytes::new(py, &buf.wax_ids))?;
    d.set_item("wax_feats", f32_slice_to_pybytes(py, &buf.wax_feats))?;
    d.set_item("level_feats", f32_slice_to_pybytes(py, &buf.level_feats))?;
    d.set_item("deck_feats", f32_slice_to_pybytes(py, &buf.deck_feats))?;
    d.set_item("global_feats", f32_slice_to_pybytes(py, &buf.global_feats))?;
    d.set_item("cand_feats", f32_slice_to_pybytes(py, &buf.cand_feats))?;
    d.set_item("cand_card_bits", f32_slice_to_pybytes(py, &buf.cand_card_bits))?;
    d.set_item("cand_valid", PyBytes::new(py, &buf.cand_valid))?;
    d.set_item("play_type_mask", PyBytes::new(py, &buf.play_type_mask))?;
    d.set_item("shop_action_mask", PyBytes::new(py, &buf.shop_action_mask))?;
    d.set_item("wax_target_bounds", PyBytes::new(py, &buf.wax_target_bounds))?;
    Ok(d)
}

#[pyclass]
struct PyVecEnv {
    inner: VecEnv,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_seed = 42, min_tier = 1, max_tier = 8, goal_scale = 1.0))]
    fn new(
        num_envs: usize,
        base_seed: u64,
        min_tier: u8,
        max_tier: u8,
        goal_scale: f64,
    ) -> Self {
        Self {
            inner: VecEnv::new(num_envs, base_seed, min_tier, max_tier, goal_scale),
        }
    }

    #[pyo3(signature = (min_tier, max_tier, goal_scale = 1.0, failure_restart_prob = 0.0, char_weights = None))]
    fn set_curriculum(
        &mut self,
        min_tier: u8,
        max_tier: u8,
        goal_scale: f64,
        failure_restart_prob: f64,
        char_weights: Option<[f64; 6]>,
    ) {
        self.inner.set_curriculum(
            min_tier,
            max_tier,
            goal_scale,
            failure_restart_prob,
            char_weights.unwrap_or([1.0; 6]),
        );
    }

    fn set_reward_mode(&mut self, mode: u8) {
        self.inner.set_reward_mode(mode);
    }

    fn reset_exact(&mut self, specs: Vec<(u8, u8, u64)>) {
        self.inner.reset_exact(&specs);
    }

    fn get_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let buf = self.inner.get_obs_batch();
        batch_obs_to_pydict(py, &buf)
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        primaries: Vec<u8>,
        sub_args: Vec<u16>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyList>)> {
        let actions: Vec<PolicyAction> = primaries
            .into_iter()
            .zip(sub_args)
            .map(|(primary, sub_arg)| PolicyAction { primary, sub_arg })
            .collect();
        let (rewards, dones, outcomes) = py.allow_threads(|| self.inner.step_batch(&actions));

        let py_outcomes = PyList::empty(py);
        for o in outcomes {
            let d = PyDict::new(py);
            d.set_item("env_idx", o.env_idx)?;
            d.set_item("character", o.character)?;
            d.set_item("tier", o.tier)?;
            d.set_item("won_r14", o.won_r14)?;
            d.set_item("won_r24", o.won_r24)?;
            d.set_item("rounds_reached", o.rounds_reached)?;
            d.set_item("max_hand_score", o.max_hand_score)?;
            d.set_item("from_failure_restart", o.from_failure_restart)?;
            py_outcomes.append(d)?;
        }

        Ok((
            f32_slice_to_pybytes(py, &rewards),
            PyBytes::new(py, &dones),
            py_outcomes,
        ))
    }

    fn highscore_actions(&mut self, py: Python<'_>) -> (Vec<u8>, Vec<u16>) {
        let acts = py.allow_threads(|| self.inner.highscore_actions_batch());
        let mut p = Vec::with_capacity(acts.len());
        let mut s = Vec::with_capacity(acts.len());
        for a in acts {
            p.push(a.primary);
            s.push(a.sub_arg);
        }
        (p, s)
    }

    #[pyo3(signature = (use_local_search = false))]
    fn heuristic_actions(&mut self, py: Python<'_>, use_local_search: bool) -> (Vec<u8>, Vec<u16>) {
        let acts = py.allow_threads(|| self.inner.heuristic_actions_batch(use_local_search));
        let mut p = Vec::with_capacity(acts.len());
        let mut s = Vec::with_capacity(acts.len());
        for a in acts {
            p.push(a.primary);
            s.push(a.sub_arg);
        }
        (p, s)
    }

    #[pyo3(signature = (play_sims = 48, shop_rollouts = 4, shop_refresh_samples = 6, shop_max_leaves = 16, time_budget_ms = 0))]
    fn search_actions(
        &mut self,
        py: Python<'_>,
        play_sims: usize,
        shop_rollouts: usize,
        shop_refresh_samples: usize,
        shop_max_leaves: usize,
        time_budget_ms: u64,
    ) -> (Vec<u8>, Vec<u16>) {
        let cfg = SearchConfig {
            time_budget_ms,
            play_sims,
            shop_rollouts_per_leaf: shop_rollouts,
            shop_refresh_samples,
            shop_max_leaves,
            c_puct: 1.4,
            max_hand_v_thresh: 0.98,
        };
        let acts = py.allow_threads(|| self.inner.search_actions_batch(cfg));
        let mut p = Vec::with_capacity(acts.len());
        let mut s = Vec::with_capacity(acts.len());
        for a in acts {
            p.push(a.primary);
            s.push(a.sub_arg);
        }
        (p, s)
    }

    #[pyo3(signature = (max_leaves = 24))]
    fn get_shop_leaves_obs<'py>(
        &self,
        py: Python<'py>,
        max_leaves: usize,
    ) -> PyResult<(Vec<usize>, Option<Bound<'py, PyDict>>)> {
        let (counts, obs_list) = py.allow_threads(|| self.inner.get_shop_leaves_batch(max_leaves));
        if obs_list.is_empty() {
            return Ok((counts, None));
        }
        let buf = BatchObsBuffers::from_obs_slice(&obs_list);
        Ok((counts, Some(batch_obs_to_pydict(py, &buf)?)))
    }

    #[pyo3(signature = (root_v_r24, play_cand_priors, extra_discards, shop_policy_priors, shop_leaf_vals, play_sims = 256, shop_rollouts = 8, shop_refresh_samples = 12, shop_max_leaves = 24, time_budget_ms = 1200))]
    #[allow(clippy::too_many_arguments)]
    fn neural_search_actions(
        &mut self,
        py: Python<'_>,
        root_v_r24: Vec<f64>,
        play_cand_priors: Vec<Vec<(u16, f64)>>,
        extra_discards: Vec<Vec<(u16, f64)>>,
        shop_policy_priors: Vec<Vec<f64>>,
        shop_leaf_vals: Vec<Vec<(f64, f64, f64, f64)>>,
        play_sims: usize,
        shop_rollouts: usize,
        shop_refresh_samples: usize,
        shop_max_leaves: usize,
        time_budget_ms: u64,
    ) -> (Vec<u8>, Vec<u16>) {
        let cfg = SearchConfig {
            time_budget_ms,
            play_sims,
            shop_rollouts_per_leaf: shop_rollouts,
            shop_refresh_samples,
            shop_max_leaves,
            c_puct: 1.5,
            max_hand_v_thresh: 0.98,
        };
        let converted_leaves: Vec<Vec<sg_core::search::NeuralLeafValue>> = shop_leaf_vals
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(v_r24, v_rounds, v_return, v_log_max)| sg_core::search::NeuralLeafValue {
                        v_r24,
                        v_rounds,
                        v_return,
                        v_log_max,
                    })
                    .collect()
            })
            .collect();
        let acts = py.allow_threads(|| {
            self.inner.neural_search_actions_batch(
                cfg,
                &root_v_r24,
                &play_cand_priors,
                &extra_discards,
                &shop_policy_priors,
                &converted_leaves,
            )
        });
        let mut p = Vec::with_capacity(acts.len());
        let mut s = Vec::with_capacity(acts.len());
        for a in acts {
            p.push(a.primary);
            s.push(a.sub_arg);
        }
        (p, s)
    }

    fn failure_buffer_len(&self) -> usize {
        self.inner.failure_buffer.len()
    }
}

#[pyfunction]
fn core_version() -> &'static str {
    sg_core::core_version()
}

#[pyfunction]
#[pyo3(signature = (use_local_search = true, seeds_per_char = 100))]
fn run_heuristic_benchmark(
    py: Python<'_>,
    use_local_search: bool,
    seeds_per_char: usize,
) -> PyResult<String> {
    let report = py.allow_threads(|| {
        sg_core::benchmark::run_heuristic_benchmark_600(use_local_search, seeds_per_char)
    });
    serde_json::to_string_pretty(&report)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (label = "Rust_SOISMCTS_ShopTree", play_sims = 64, shop_rollouts = 4, shop_refresh_samples = 6, shop_max_leaves = 16, time_budget_ms = 0, seeds_per_char = 100))]
fn run_search_benchmark(
    py: Python<'_>,
    label: &str,
    play_sims: usize,
    shop_rollouts: usize,
    shop_refresh_samples: usize,
    shop_max_leaves: usize,
    time_budget_ms: u64,
    seeds_per_char: usize,
) -> PyResult<String> {
    let cfg = SearchConfig {
        time_budget_ms,
        play_sims,
        shop_rollouts_per_leaf: shop_rollouts,
        shop_refresh_samples,
        shop_max_leaves,
        c_puct: 1.4,
        max_hand_v_thresh: 0.98,
    };
    let report = py.allow_threads(|| {
        sg_core::benchmark::run_search_benchmark_600(label, cfg, seeds_per_char)
    });
    serde_json::to_string_pretty(&report)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
}

fn parse_cards_from_json(arr: Option<&serde_json::Value>, next_id: &mut u16) -> Vec<Card> {
    let mut out = Vec::new();
    if let Some(items) = arr.and_then(|v| v.as_array()) {
        for item in items {
            let suit = Suit::from_u8(item.get("suit").and_then(|v| v.as_u64()).unwrap_or(1) as u8);
            let rank = item.get("rank").and_then(|v| v.as_u64()).unwrap_or(1) as u8;
            let ins = Insignia::from_u8(
                item.get("insignia").and_then(|v| v.as_u64()).unwrap_or(0) as u8,
            );
            let ed = Edition::from_u8(
                item.get("edition").and_then(|v| v.as_u64()).unwrap_or(0) as u8,
            );
            let id = *next_id;
            *next_id = next_id.wrapping_add(1);
            out.push(Card {
                id,
                suit,
                rank: rank.clamp(1, 13),
                insignia: ins,
                edition: ed,
                is_broken: false,
            });
        }
    }
    out
}

fn action_to_pydict<'py>(
    py: Python<'py>,
    state: &GameState,
    act: Action,
    visits: u32,
    mean_q: f64,
    win_prob: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("visits", visits)?;
    d.set_item("mean_q", mean_q)?;
    d.set_item("win_prob", win_prob)?;
    match act {
        Action::Play(mask) => {
            d.set_item("kind", "play")?;
            d.set_item("arg", mask)?;
            d.set_item("aux", 0u16)?;
            let mut st_eval = state.clone();
            apply_optimal_joker_order_for_play(&mut st_eval, mask);
            let zs = st_eval.zone_stats();
            let ev = evaluate_play_analytical(
                &st_eval.hand_cards,
                mask,
                &st_eval.jokers,
                &st_eval.hand_levels,
                st_eval.hands_remaining,
                st_eval.discards_remaining,
                zs,
            );
            d.set_item("hand_type", ev.primary_hand.idx())?;
            d.set_item("expected_score", ev.expected_score)?;
            d.set_item("min_score", ev.min_score)?;
            d.set_item("max_score", ev.max_score)?;
            d.set_item("is_lethal", st_eval.total_score + ev.min_score >= st_eval.target_score)?;
            d.set_item(
                "exp_lethal",
                (st_eval.total_score as f64) + ev.expected_score >= (st_eval.target_score as f64),
            )?;
            d.set_item("break_prob", ev.expected_breaks)?;
            d.set_item("money_gain", ev.expected_money)?;
            d.set_item("perm_growth", ev.permanent_growth)?;
        }
        Action::Discard(mask) => {
            d.set_item("kind", "discard")?;
            d.set_item("arg", mask)?;
            d.set_item("aux", 0u16)?;
        }
        Action::UseWaxSeal { slot, target_mask } => {
            d.set_item("kind", "use_wax")?;
            d.set_item("arg", slot as u16)?;
            d.set_item("aux", target_mask)?;
        }
        Action::SellInformant(idx) => {
            d.set_item("kind", "sell_joker")?;
            d.set_item("arg", idx as u16)?;
            d.set_item("aux", 0u16)?;
        }
        Action::SellWaxSeal(slot) => {
            d.set_item("kind", "sell_wax")?;
            d.set_item("arg", slot as u16)?;
            d.set_item("aux", 0u16)?;
        }
        Action::BuyShop(slot) => {
            d.set_item("kind", "buy_shop")?;
            d.set_item("arg", slot as u16)?;
            d.set_item("aux", 0u16)?;
        }
        Action::RefreshShop => {
            d.set_item("kind", "refresh_shop")?;
            d.set_item("arg", 0u16)?;
            d.set_item("aux", 0u16)?;
        }
        Action::LeaveShop => {
            d.set_item("kind", "leave_shop")?;
            d.set_item("arg", 0u16)?;
            d.set_item("aux", 0u16)?;
        }
        Action::SwapInformants(a, b) => {
            d.set_item("kind", "swap_jokers")?;
            d.set_item("arg", a as u16)?;
            d.set_item("aux", b as u16)?;
        }
    }
    Ok(d)
}

#[pyclass]
struct PyLiveSession {
    state: GameState,
    raw_joker_ids: Vec<u8>,
    obs: EncodedObs,
    rng: FastRng,
}

#[pymethods]
impl PyLiveSession {
    #[new]
    #[pyo3(signature = (seed = 2026))]
    fn new(seed: u64) -> Self {
        let mut st = GameState::new(Character::RedRose, Tier::T8, seed);
        apply_canonical_joker_order(&mut st);
        let (obs, _) = encode_obs(&st);
        Self {
            state: st,
            raw_joker_ids: Vec::new(),
            obs,
            rng: FastRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xCAFE_BABE),
        }
    }

    fn set_state_json(&mut self, state_json: &str) -> PyResult<()> {
        let v: serde_json::Value = serde_json::from_str(state_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

        let character = Character::from_idx(
            v.get("character").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
        );
        let tier = Tier::from_u8(v.get("tier").and_then(|x| x.as_u64()).unwrap_or(8) as u8);
        let phase_str = v.get("phase").and_then(|x| x.as_str()).unwrap_or("playing");
        let phase = match phase_str {
            "shop" => Phase::Shop,
            "won" => Phase::Won,
            "lost" => Phase::Lost,
            _ => Phase::Playing,
        };
        let current_round = v
            .get("current_round")
            .and_then(|x| x.as_u64())
            .unwrap_or(1)
            .clamp(1, 24) as u8;
        let td = sg_core::tables::tier_def(tier);
        let default_goal = td.goals[(current_round.saturating_sub(1) as usize).min(td.goals.len() - 1)];
        let target_score = v
            .get("target_score")
            .and_then(|x| x.as_i64())
            .unwrap_or(default_goal)
            .max(1);
        let total_score = v.get("total_score").and_then(|x| x.as_i64()).unwrap_or(0).max(0);
        let max_hand_score = v
            .get("max_hand_score")
            .and_then(|x| x.as_i64())
            .unwrap_or(0)
            .max(0);
        let money = v.get("money").and_then(|x| x.as_i64()).unwrap_or(4).max(0) as i32;
        let hands_remaining = v
            .get("hands_remaining")
            .and_then(|x| x.as_i64())
            .unwrap_or(4)
            .max(0) as i32;
        let discards_remaining = v
            .get("discards_remaining")
            .and_then(|x| x.as_i64())
            .unwrap_or(3)
            .max(0) as i32;

        let mut hand_levels = [1u16; 9];
        if let Some(arr) = v.get("hand_levels").and_then(|x| x.as_array()) {
            for (i, item) in arr.iter().take(9).enumerate() {
                hand_levels[i] = item.as_u64().unwrap_or(1).clamp(1, 99) as u16;
            }
        }

        let mut next_id = 1u16;
        let hand_cards = parse_cards_from_json(v.get("hand_cards"), &mut next_id);
        let deck_cards = parse_cards_from_json(v.get("deck_cards"), &mut next_id);
        let played_cards = parse_cards_from_json(v.get("played_cards"), &mut next_id);
        let discard_pile = parse_cards_from_json(v.get("discard_pile"), &mut next_id);

        let mut jokers = Vec::new();
        let mut raw_joker_ids = Vec::new();
        if let Some(arr) = v.get("jokers").and_then(|x| x.as_array()) {
            for item in arr {
                let id = item.get("id").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                if !(1..=72).contains(&id) {
                    continue;
                }
                let edition = Edition::from_u8(
                    item.get("edition").and_then(|x| x.as_u64()).unwrap_or(0) as u8,
                );
                let is_fate = item.get("is_fate").and_then(|x| x.as_bool()).unwrap_or(false);
                let mut jk = Informant::new(id, edition, is_fate);
                if let Some(c) = item.get("chips").and_then(|x| x.as_i64()) {
                    jk.chips = c as i32;
                }
                if let Some(m) = item.get("mult").and_then(|x| x.as_i64()) {
                    jk.mult = m as i32;
                }
                if let Some(mm) = item.get("mult_mul").and_then(|x| x.as_f64()) {
                    jk.mult_mul = mm.max(1.0);
                }
                if let Some(cnt) = item.get("counter").and_then(|x| x.as_i64()) {
                    jk.counter = cnt as i32;
                }
                raw_joker_ids.push(id);
                jokers.push(jk);
            }
        }

        let mut consumables = Vec::new();
        if let Some(arr) = v.get("consumables").and_then(|x| x.as_array()) {
            for item in arr.iter().take(2) {
                let id = item.as_u64().unwrap_or(0) as u8;
                if (1..=18).contains(&id) {
                    consumables.push(id);
                }
            }
        }

        let mut shop_slots = [ShopItem::Empty; 4];
        if let Some(arr) = v.get("shop_slots").and_then(|x| x.as_array()) {
            for (i, item) in arr.iter().take(4).enumerate() {
                let kind = item.get("kind").and_then(|x| x.as_str()).unwrap_or("empty");
                shop_slots[i] = match kind {
                    "informant" | "joker" => {
                        let id = item.get("id").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                        if (1..=72).contains(&id) {
                            ShopItem::Informant {
                                id,
                                edition: Edition::from_u8(
                                    item.get("edition").and_then(|x| x.as_u64()).unwrap_or(0) as u8,
                                ),
                                is_fate: item
                                    .get("is_fate")
                                    .and_then(|x| x.as_bool())
                                    .unwrap_or(false),
                            }
                        } else {
                            ShopItem::Empty
                        }
                    }
                    "lager" => {
                        let hand_idx =
                            item.get("hand").and_then(|x| x.as_u64()).unwrap_or(7) as usize;
                        ShopItem::Lager {
                            hand: HandType::from_idx(hand_idx),
                        }
                    }
                    "wax" | "wax_seal" => {
                        let id = item.get("id").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                        if (1..=18).contains(&id) && id != 16 {
                            ShopItem::WaxSeal { id }
                        } else {
                            ShopItem::Empty
                        }
                    }
                    _ => ShopItem::Empty,
                };
            }
        }

        let refresh_cost = v
            .get("refresh_cost")
            .and_then(|x| x.as_i64())
            .unwrap_or(4)
            .max(1) as i32;
        let shop_refresh_count = v
            .get("shop_refresh_count")
            .and_then(|x| x.as_i64())
            .unwrap_or(0)
            .max(0) as i32;
        let total_lagers_drunk = v
            .get("total_lagers_drunk")
            .and_then(|x| x.as_i64())
            .unwrap_or(0)
            .max(0) as i32;

        let mut st = GameState {
            character,
            tier,
            base_seed: 2026,
            rng: LcgRandom::new(self.rng.next_u64()),
            next_card_id: next_id,
            phase,
            current_round,
            target_score,
            total_score,
            max_hand_score,
            reached_regular_clear: current_round > td.regular_clear_round,
            money,
            hands_remaining,
            discards_remaining,
            hand_levels,
            total_lagers_drunk,
            total_cards_played: played_cards.len() as i32,
            total_cards_discarded: discard_pile.len() as i32,
            deck_cards,
            hand_cards,
            played_cards,
            discard_pile,
            destruct_cards: Vec::new(),
            jokers,
            consumables,
            shop_slots,
            refresh_cost,
            shop_refresh_count,
            shop_actions_this_visit: 0,
            goal_scale: 1.0,
        };
        apply_canonical_joker_order(&mut st);
        let (obs, _) = encode_obs(&st);
        self.state = st;
        self.raw_joker_ids = raw_joker_ids;
        self.obs = obs;
        Ok(())
    }

    fn get_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let buf = BatchObsBuffers::from_obs_slice(std::slice::from_ref(&self.obs));
        batch_obs_to_pydict(py, &buf)
    }

    #[pyo3(signature = (max_leaves = 24))]
    fn get_shop_leaves_obs<'py>(
        &self,
        py: Python<'py>,
        max_leaves: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.state.phase != Phase::Shop {
            return Ok(None);
        }
        let leaves = get_shop_leaves_for_critic(&self.state, max_leaves);
        if leaves.is_empty() {
            return Ok(None);
        }
        let obs_list: Vec<EncodedObs> = leaves.iter().map(|(_, st)| encode_obs(st).0).collect();
        let buf = BatchObsBuffers::from_obs_slice(&obs_list);
        Ok(Some(batch_obs_to_pydict(py, &buf)?))
    }

    #[pyo3(signature = (root_v_r24, play_cand_priors, extra_discards, shop_policy_priors, shop_leaf_vals, play_sims = 256, shop_rollouts = 8, shop_refresh_samples = 12, shop_max_leaves = 24, time_budget_ms = 600, wax_priors = None))]
    #[allow(clippy::too_many_arguments)]
    fn search_advice<'py>(
        &mut self,
        py: Python<'py>,
        root_v_r24: f64,
        play_cand_priors: Vec<(u16, f64)>,
        extra_discards: Vec<(u16, f64)>,
        shop_policy_priors: Vec<f64>,
        shop_leaf_vals: Vec<(f64, f64, f64, f64)>,
        play_sims: usize,
        shop_rollouts: usize,
        shop_refresh_samples: usize,
        shop_max_leaves: usize,
        time_budget_ms: u64,
        wax_priors: Option<Vec<(u8, u16, f64)>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = SearchConfig {
            time_budget_ms,
            play_sims,
            shop_rollouts_per_leaf: shop_rollouts,
            shop_refresh_samples,
            shop_max_leaves,
            c_puct: 1.5,
            max_hand_v_thresh: 0.98,
        };

        let st_clone = self.state.clone();
        let obs_clone = self.obs.clone();
        let mut rng_local = FastRng::new(self.rng.next_u64());

        let res = py.allow_threads(|| {
            if st_clone.phase == Phase::Shop {
                let leaves_conv: Vec<NeuralLeafValue> = shop_leaf_vals
                    .iter()
                    .map(|&(v_r24, v_rounds, v_return, v_log_max)| NeuralLeafValue {
                        v_r24,
                        v_rounds,
                        v_return,
                        v_log_max,
                    })
                    .collect();
                let leaf_slice = if leaves_conv.is_empty() {
                    None
                } else {
                    Some(leaves_conv.as_slice())
                };
                let sp_arr: Option<[f64; 20]> = if shop_policy_priors.len() >= 20 {
                    let mut a = [0.0; 20];
                    a.copy_from_slice(&shop_policy_priors[..20]);
                    Some(a)
                } else {
                    None
                };
                search_shop_tree(&st_clone, cfg, leaf_slice, sp_arr.as_ref(), &mut rng_local)
            } else {
                let mut priors = Vec::new();
                for &(ci, prob) in &play_cand_priors {
                    if (ci as usize) < (obs_clone.num_cands as usize) {
                        priors.push((Action::Play(obs_clone.cand_masks[ci as usize]), prob));
                    }
                }
                // CRITICAL: Also forward neural discard priors into `action_priors`!
                for &(dm, prob) in &extra_discards {
                    if dm != 0 {
                        priors.push((Action::Discard(dm), prob));
                    }
                }
                // Forward neural wax seal priors if supplied
                if let Some(wp) = &wax_priors {
                    for &(slot, target_mask, prob) in wp {
                        if prob > 1e-4 {
                            priors.push((Action::UseWaxSeal { slot, target_mask }, prob));
                        }
                    }
                }
                let hints = NeuralHints {
                    v_r24: Some(root_v_r24),
                    action_priors: priors,
                    extra_discard_masks: extra_discards,
                };
                search_in_round_so_ismcts(&st_clone, cfg, Some(&hints), &mut rng_local)
            }
        });

        let out = PyDict::new(py);
        out.set_item("win_prob_est", res.win_prob_est)?;
        out.set_item("value_est", res.value_est)?;
        out.set_item("sims_done", res.sims_done)?;

        // Optimal joker order for the recommended play (or canonical order in shop)
        let opt_jokers = match res.best_action {
            Action::Play(mask) => {
                let mut st_tmp = self.state.clone();
                apply_optimal_joker_order_for_play(&mut st_tmp, mask);
                st_tmp.jokers
            }
            _ => canonical_joker_order(&self.state.jokers),
        };
        let opt_ids: Vec<u8> = opt_jokers.iter().map(|j| j.id).collect();
        let needs_reorder = self.raw_joker_ids.len() > 1 && opt_ids != self.raw_joker_ids;
        out.set_item("optimal_joker_ids", opt_ids)?;
        out.set_item("needs_reorder", needs_reorder)?;

        let best_entry = res
            .action_visits
            .iter()
            .find(|(a, _, _, _)| *a == res.best_action)
            .copied();
        let best_visits = best_entry.map_or(0, |x| x.1);
        let best_q = best_entry.map_or(res.value_est, |x| x.2);
        let best_wp = best_entry.map_or(res.win_prob_est, |x| x.3);
        out.set_item(
            "best_action",
            action_to_pydict(py, &self.state, res.best_action, best_visits, best_q, best_wp)?,
        )?;

        // ALWAYS place `res.best_action` FIRST in `top_actions` so WebUI selection #1 strictly matches `best_action`!
        let mut sorted_acts = res.action_visits;
        if self.state.phase == Phase::Shop {
            sorted_acts.sort_by(|a, b| {
                let a_best = a.0 == res.best_action;
                let b_best = b.0 == res.best_action;
                b_best
                    .cmp(&a_best)
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
            });
        } else {
            let lcb_rank = |vis: u32, wp: f64| -> f64 {
                if vis == 0 {
                    return 0.0;
                }
                let n = vis as f64;
                let p = wp.clamp(0.0, 1.0);
                let denom = 1.0 + 1.0 / n;
                let center = p + 0.5 / n;
                let half = ((p * (1.0 - p) + 0.25 / n) / n).sqrt();
                (center - half) / denom
            };
            sorted_acts.sort_by(|a, b| {
                let a_best = a.0 == res.best_action;
                let b_best = b.0 == res.best_action;
                let la = lcb_rank(a.1, a.3);
                let lb = lcb_rank(b.1, b.3);
                b_best
                    .cmp(&a_best)
                    .then_with(|| lb.partial_cmp(&la).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
            });
        }
        let top_list = PyList::empty(py);
        for (act, vis, q, wp) in sorted_acts.into_iter().take(5) {
            top_list.append(action_to_pydict(py, &self.state, act, vis, q, wp)?)?;
        }
        out.set_item("top_actions", top_list)?;
        Ok(out)
    }

    /// Execute one action on a copy of the current live state using the exact 9-phase Rust engine
    /// and return updated scaling joker stats, hand levels, consumables, and destroyed cards.
    fn simulate_action_effects<'py>(
        &mut self,
        py: Python<'py>,
        kind: &str,
        arg: u16,
        aux: u16,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut st = self.state.clone();
        let act = match kind {
            "play" => {
                apply_optimal_joker_order_for_play(&mut st, arg);
                Action::Play(arg)
            }
            "discard" => Action::Discard(arg),
            "use_wax" => Action::UseWaxSeal {
                slot: arg as u8,
                target_mask: aux,
            },
            "buy_shop" => Action::BuyShop(arg as u8),
            "sell_joker" => Action::SellInformant(arg as u8),
            "sell_wax" => Action::SellWaxSeal(arg as u8),
            "refresh_shop" => Action::RefreshShop,
            "leave_shop" => Action::LeaveShop,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown action kind: {kind}"
                )));
            }
        };

        let prev_destruct_len = st.destruct_cards.len();
        let info = st.step(act);

        let d = PyDict::new(py);
        d.set_item("valid", info.valid)?;
        d.set_item("round_won", info.round_won)?;
        d.set_item("total_lagers_drunk", st.total_lagers_drunk)?;
        d.set_item("shop_refresh_count", st.shop_refresh_count)?;
        d.set_item("hand_levels", st.hand_levels.to_vec())?;
        d.set_item("consumables", st.consumables.clone())?;

        let jokers_list = PyList::empty(py);
        for j in &st.jokers {
            let jd = PyDict::new(py);
            jd.set_item("id", j.id)?;
            jd.set_item("edition", j.edition as u8)?;
            jd.set_item("is_fate", j.is_fate)?;
            jd.set_item("chips", j.chips)?;
            jd.set_item("mult", j.mult)?;
            jd.set_item("mult_mul", j.mult_mul)?;
            jd.set_item("counter", j.counter)?;
            jokers_list.append(jd)?;
        }
        d.set_item("jokers", jokers_list)?;

        let dest_list = PyList::empty(py);
        for c in st.destruct_cards.iter().skip(prev_destruct_len) {
            let cd = PyDict::new(py);
            cd.set_item("suit", c.suit as u8)?;
            cd.set_item("rank", c.rank)?;
            dest_list.append(cd)?;
        }
        d.set_item("destroyed_cards", dest_list)?;

        let hand_list = PyList::empty(py);
        for c in &st.hand_cards {
            let cd = PyDict::new(py);
            cd.set_item("suit", c.suit as u8)?;
            cd.set_item("rank", c.rank)?;
            cd.set_item("insignia", c.insignia as u8)?;
            cd.set_item("edition", c.edition as u8)?;
            hand_list.append(cd)?;
        }
        d.set_item("hand_cards", hand_list)?;
        Ok(d)
    }
}

fn build_shuffle_profile(
    preset: &str,
    suit_order: Option<[u8; 4]>,
    rank_order: Option<&str>,
    suit_outer: Option<bool>,
    rng_mode: Option<&str>,
    shuffle_dir: Option<&str>,
    draw_from_back: Option<bool>,
    shuffle_count: Option<usize>,
    round_num: u32,
) -> PyResult<(ShuffleProfile, Vec<usize>)> {
    let (mut prof, mut counts) = match preset {
        "live" | "live-3x" => (ShuffleProfile::live_lua(3), vec![3]),
        "live-auto" => (ShuffleProfile::live_lua(3), vec![1, 2, 3]),
        "live-2x" => (ShuffleProfile::live_lua(2), vec![2]),
        "live-1x" => (ShuffleProfile::live_lua(1), vec![1]),
        "sim" | "canonical" => (ShuffleProfile::canonical(), vec![1]),
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown preset: {preset} (expected live, live-auto, live-2x, live-1x, or sim)"
            )));
        }
    };
    if let Some(so) = suit_order {
        let mut seen = [false; 5];
        for (i, &v) in so.iter().enumerate() {
            if !(1..=4).contains(&v) || seen[v as usize] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "suit_order must be a permutation of [1, 2, 3, 4]",
                ));
            }
            seen[v as usize] = true;
            prof.suit_order[i] = Suit::from_u8(v);
        }
    }
    if let Some(ro) = rank_order {
        prof.rank_order = match ro {
            "asc" | "1to13" => RankOrder::Asc1To13,
            "desc" | "13to1" => RankOrder::Desc13To1,
            "2toa" | "2to14" => RankOrder::Asc2ToAce,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown rank_order: {ro} (expected asc, desc, or 2toa)"
                )));
            }
        };
    }
    if let Some(so_flag) = suit_outer {
        prof.suit_outer = so_flag;
    }
    if let Some(rm) = rng_mode {
        prof.rng_mode = match rm {
            "mod" => RngMode::Mod,
            "float" | "float_mod" => RngMode::FloatMod,
            "mod2p31" | "2p31" => RngMode::Mod2p31,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown rng_mode: {rm} (expected mod, float, or mod2p31)"
                )));
            }
        };
    }
    if let Some(sd) = shuffle_dir {
        prof.shuffle_dir = match sd {
            "back" | "backward" => ShuffleDir::Backward,
            "forward" | "fwd" => ShuffleDir::Forward,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown shuffle_dir: {sd} (expected back or forward)"
                )));
            }
        };
    }
    if let Some(dfb) = draw_from_back {
        prof.draw_from_back = dfb;
    }
    if let Some(sc) = shuffle_count {
        let sc = sc.max(1);
        prof.shuffle_count = sc;
        counts = vec![sc];
    }
    prof.round_num = round_num;
    Ok((prof, counts))
}

#[pyfunction]
#[pyo3(signature = (
    known_hand,
    character = 0,
    hand_size = None,
    extra_draws = None,
    round_num = 1,
    max_results = 20,
    predict_extra_rounds = 3,
    preset = "live",
    suit_order = None,
    rank_order = None,
    suit_outer = None,
    rng_mode = None,
    shuffle_dir = None,
    draw_from_back = None,
    shuffle_count = None
))]
#[allow(clippy::too_many_arguments)]
fn crack_seed<'py>(
    py: Python<'py>,
    known_hand: Vec<(u8, u8)>,
    character: u8,
    hand_size: Option<usize>,
    extra_draws: Option<Vec<Vec<(u8, u8)>>>,
    round_num: u32,
    max_results: usize,
    predict_extra_rounds: usize,
    preset: &str,
    suit_order: Option<[u8; 4]>,
    rank_order: Option<&str>,
    suit_outer: Option<bool>,
    rng_mode: Option<&str>,
    shuffle_dir: Option<&str>,
    draw_from_back: Option<bool>,
    shuffle_count: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let ch = Character::from_idx(character.min(5) as usize);
    let hs = hand_size.unwrap_or_else(|| default_hand_size(ch));
    let extras = extra_draws.unwrap_or_default();
    let (prof, counts) = build_shuffle_profile(
        preset,
        suit_order,
        rank_order,
        suit_outer,
        rng_mode,
        shuffle_dir,
        draw_from_back,
        shuffle_count,
        round_num,
    )?;

    let res = py
        .allow_threads(|| {
            core_crack_seed_multi(
                ch,
                hs,
                &known_hand,
                &extras,
                &prof,
                &counts,
                max_results,
                predict_extra_rounds,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("elapsed_ms", res.elapsed_ms)?;
    out.set_item("searched_space", res.searched_space)?;
    out.set_item("truncated", res.truncated)?;
    out.set_item("hand_size", res.hand_size)?;
    out.set_item("known_cards", res.known_cards)?;
    out.set_item("extra_draw_batches", res.extra_draw_batches)?;
    out.set_item("shuffle_counts", res.shuffle_counts)?;

    let mlist = PyList::empty(py);
    for m in res.matches {
        let md = PyDict::new(py);
        md.set_item("base_seed", m.base_seed)?;
        md.set_item("alt_u32_seed", m.alt_u32_seed)?;
        md.set_item("round_seed", m.round_seed)?;
        md.set_item("shuffle_count", m.shuffle_count)?;
        md.set_item("draw_order", m.draw_order)?;
        md.set_item("full_round_order", m.full_round_order)?;
        let nr = PyList::empty(py);
        for rp in m.next_rounds {
            let rd = PyDict::new(py);
            rd.set_item("round_num", rp.round_num)?;
            rd.set_item("opening_hand", rp.opening_hand)?;
            rd.set_item("draw_order", rp.draw_order)?;
            nr.append(rd)?;
        }
        md.set_item("next_rounds", nr)?;
        mlist.append(md)?;
    }
    out.set_item("matches", mlist)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    base_seed,
    character = 0,
    start_round = 1,
    num_rounds = 3,
    preset = "live",
    suit_order = None,
    rank_order = None,
    suit_outer = None,
    rng_mode = None,
    shuffle_dir = None,
    draw_from_back = None,
    shuffle_count = None
))]
#[allow(clippy::too_many_arguments)]
fn predict_seed_rounds<'py>(
    py: Python<'py>,
    base_seed: u64,
    character: u8,
    start_round: u32,
    num_rounds: usize,
    preset: &str,
    suit_order: Option<[u8; 4]>,
    rank_order: Option<&str>,
    suit_outer: Option<bool>,
    rng_mode: Option<&str>,
    shuffle_dir: Option<&str>,
    draw_from_back: Option<bool>,
    shuffle_count: Option<usize>,
) -> PyResult<Bound<'py, PyList>> {
    let ch = Character::from_idx(character.min(5) as usize);
    let (prof, _) = build_shuffle_profile(
        preset,
        suit_order,
        rank_order,
        suit_outer,
        rng_mode,
        shuffle_dir,
        draw_from_back,
        shuffle_count,
        start_round,
    )?;
    let preds = core_predict_rounds(base_seed, ch, &prof, start_round, num_rounds);
    let out = PyList::empty(py);
    for rp in preds {
        let rd = PyDict::new(py);
        rd.set_item("round_num", rp.round_num)?;
        rd.set_item("opening_hand", rp.opening_hand)?;
        rd.set_item("draw_order", rp.draw_order)?;
        out.append(rd)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (games_per_char = 10000, base_seed = 10000))]
fn run_highscore_teacher_bench<'py>(
    py: Python<'py>,
    games_per_char: usize,
    base_seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let results = py.allow_threads(|| {
        sg_core::highscore::run_highscore_teacher_parallel(games_per_char, base_seed)
    });

    let total = results.len().max(1);
    let r14_cnt = results.iter().filter(|r| r.r14).count();
    let r24_cnt = results.iter().filter(|r| r.r24).count();
    let avg_rnd = results.iter().map(|r| r.rnd as f64).sum::<f64>() / total as f64;

    let mut b_1m = 0usize;
    let mut b_10m = 0usize;
    let mut b_100m = 0usize;
    let mut b_1b = 0usize;
    let mut b_10b = 0usize;
    let mut b_100b = 0usize;
    let mut b_1t = 0usize;
    for r in &results {
        if r.max_hand >= 1_000_000 { b_1m += 1; }
        if r.max_hand >= 10_000_000 { b_10m += 1; }
        if r.max_hand >= 100_000_000 { b_100m += 1; }
        if r.max_hand >= 1_000_000_000 { b_1b += 1; }
        if r.max_hand >= 10_000_000_000 { b_10b += 1; }
        if r.max_hand >= 100_000_000_000 { b_100b += 1; }
        if r.max_hand >= 1_000_000_000_000 { b_1t += 1; }
    }

    let mut idxs: Vec<usize> = (0..results.len()).collect();
    idxs.sort_by(|&a, &b| results[b].max_hand.cmp(&results[a].max_hand));

    let out = PyDict::new(py);
    out.set_item("total_games", results.len())?;
    out.set_item("r14_clear_rate", r14_cnt as f64 / total as f64)?;
    out.set_item("r24_clear_rate", r24_cnt as f64 / total as f64)?;
    out.set_item("avg_rounds", avg_rnd)?;
    out.set_item("global_max_hand", idxs.first().map_or(0, |&i| results[i].max_hand))?;

    let buckets = PyDict::new(py);
    buckets.set_item(">=1M", b_1m)?;
    buckets.set_item(">=10M", b_10m)?;
    buckets.set_item(">=100M", b_100m)?;
    buckets.set_item(">=1B", b_1b)?;
    buckets.set_item(">=10B", b_10b)?;
    buckets.set_item(">=100B", b_100b)?;
    buckets.set_item(">=1T", b_1t)?;
    out.set_item("buckets", buckets)?;

    let per_char = PyList::empty(py);
    for ch in 0..6 {
        let sub: Vec<&_> = results.iter().filter(|r| r.ch == ch).collect();
        let n = sub.len().max(1);
        let d = PyDict::new(py);
        d.set_item("char", ch)?;
        d.set_item("games", sub.len())?;
        d.set_item("r14", sub.iter().filter(|r| r.r14).count() as f64 / n as f64)?;
        d.set_item("r24", sub.iter().filter(|r| r.r24).count() as f64 / n as f64)?;
        d.set_item("max_hand", sub.iter().map(|r| r.max_hand).max().unwrap_or(0))?;
        d.set_item("ge_100m", sub.iter().filter(|r| r.max_hand >= 100_000_000).count())?;
        d.set_item("ge_1b", sub.iter().filter(|r| r.max_hand >= 1_000_000_000).count())?;
        per_char.append(d)?;
    }
    out.set_item("per_character", per_char)?;

    let top = PyList::empty(py);
    for &i in idxs.iter().take(15) {
        let r = &results[i];
        let d = PyDict::new(py);
        d.set_item("char", r.ch)?;
        d.set_item("seed", r.seed)?;
        d.set_item("r24", r.r24)?;
        d.set_item("rnd", r.rnd)?;
        d.set_item("max_hand", r.max_hand)?;
        d.set_item("joker_ids", r.joker_ids.clone())?;
        d.set_item("sac_cnt", r.sac_cnt)?;
        d.set_item("del_cnt", r.del_cnt)?;
        d.set_item("lurk_cnt", r.lurk_cnt)?;
        d.set_item("deck_sz", r.deck_sz)?;
        top.append(d)?;
    }
    out.set_item("top15", top)?;
    Ok(out)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(run_heuristic_benchmark, m)?)?;
    m.add_function(wrap_pyfunction!(run_search_benchmark, m)?)?;
    m.add_function(wrap_pyfunction!(run_highscore_teacher_bench, m)?)?;
    m.add_function(wrap_pyfunction!(crack_seed, m)?)?;
    m.add_function(wrap_pyfunction!(predict_seed_rounds, m)?)?;
    m.add_class::<PyVecEnv>()?;
    m.add_class::<PyLiveSession>()?;
    Ok(())
}
