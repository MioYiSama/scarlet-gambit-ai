"""Stateful cross-frame event tracker bridging raw frame observations to exact GameState.

Supports:
- Fair deck card counting + permanent card destruction tracking (e.g. #18 Decay / Sacrifice).
- Full scaling-informant state tracking (via both Rust exact action replay on Accept AND passive visual diffing).
- Manual override & live editing from the WebUI (add/remove/reorder/adjust scaling jokers, hand levels, etc.).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from scarlet_gambit_ai.live.catalog import (
    CHARACTERS,
    HANDS,
    INFORMANT_BY_ID,
    TIER_GOALS,
    WAX_SEAL_BY_ID,
    format_card_short,
    infer_tier,
)
from scarlet_gambit_ai.live.vision import (
    DetectedCard,
    DetectedShopSlot,
    FrameObservation,
    SceneType,
)


@dataclass
class TrackedJoker:
    id: int
    edition: int = 0
    is_fate: bool = False
    chips: int = 0
    mult: int = 0
    mult_mul: float = 1.0
    counter: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "edition": self.edition,
            "is_fate": self.is_fate,
            "chips": self.chips,
            "mult": self.mult,
            "mult_mul": round(float(self.mult_mul), 3),
            "counter": self.counter,
        }

    def scaling_summary(self) -> str:
        """Human-readable live scaling summary for the WebUI."""
        if self.id == 16:
            return f"已用火漆 {self.counter} (×{1.0 + (self.counter // 3) * 0.1:.1f})"
        if self.id == 38:
            return f"新增牌 {self.counter} (×{1.0 + self.counter * 0.2:.1f})"
        if self.id == 58:
            return f"刷新 {self.counter} (+{self.counter * 20}传闻 ×{1.0 + self.counter * 0.1:.1f})"
        if self.id == 52:
            return f"双发计数 {self.counter}/4"
        if self.id in (22, 28, 61, 65):
            return f"+{self.chips} 传闻"
        if self.id in (54, 62, 71):
            return f"+{self.mult} 可信度"
        if self.id in (23, 47, 55, 66, 68):
            return f"×{self.mult_mul:.2f} 可信度"
        return ""


@dataclass
class TrackedState:
    character: int = 0
    tier: int = 8
    phase: str = "playing"
    current_round: int = 1
    regular_rounds: int = 14
    target_score: int = 150
    total_score: int = 0
    max_hand_score: int = 0
    money: int = 4
    hands_remaining: int = 4
    discards_remaining: int = 3
    hand_levels: list[int] = field(default_factory=lambda: [1] * 9)
    total_lagers_drunk: int = 0
    hand_cards: list[DetectedCard] = field(default_factory=list)
    deck_cards: list[tuple[int, int, int, int]] = field(default_factory=list)
    jokers: list[TrackedJoker] = field(default_factory=list)
    consumables: list[int] = field(default_factory=list)
    shop_slots: list[DetectedShopSlot] = field(default_factory=list)
    refresh_cost: int = 4
    shop_refresh_count: int = 0
    destroyed_count: int = 0
    event_log: list[str] = field(default_factory=list)

    def to_engine_dict(self) -> dict[str, Any]:
        shop_json: list[dict[str, Any]] = []
        for i in range(4):
            if i < len(self.shop_slots):
                s = self.shop_slots[i]
                if s.kind == "informant":
                    shop_json.append(
                        {"kind": "informant", "id": s.item_id, "edition": s.edition, "is_fate": s.is_fate}
                    )
                elif s.kind == "lager":
                    shop_json.append({"kind": "lager", "hand": s.item_id})
                elif s.kind == "wax":
                    shop_json.append({"kind": "wax", "id": s.item_id})
                else:
                    shop_json.append({"kind": "empty"})
            else:
                shop_json.append({"kind": "empty"})

        return {
            "character": self.character,
            "tier": self.tier,
            "phase": self.phase,
            "current_round": self.current_round,
            "target_score": self.target_score,
            "total_score": self.total_score,
            "max_hand_score": self.max_hand_score,
            "money": self.money,
            "hands_remaining": self.hands_remaining,
            "discards_remaining": self.discards_remaining,
            "hand_levels": list(self.hand_levels),
            "total_lagers_drunk": self.total_lagers_drunk,
            "hand_cards": [
                {"suit": c.suit, "rank": c.rank, "insignia": c.insignia, "edition": c.edition}
                for c in self.hand_cards
            ],
            "deck_cards": [
                {"suit": su, "rank": rk, "insignia": ins, "edition": ed}
                for su, rk, ins, ed in self.deck_cards
            ],
            "jokers": [j.to_dict() for j in self.jokers],
            "consumables": list(self.consumables),
            "shop_slots": shop_json,
            "refresh_cost": self.refresh_cost,
            "shop_refresh_count": self.shop_refresh_count,
        }


def _default_full_deck(char_idx: int) -> list[tuple[int, int, int, int]]:
    if char_idx == 2:  # Lorin: 40 cards (1..10)
        return [(su, rk, 0, 0) for su in (1, 2, 3, 4) for rk in range(1, 11)]
    if char_idx == 5:  # Gratia: 26 Moon + 26 Feather
        return [(su, rk, 0, 0) for su in (4, 4, 2, 2) for rk in range(1, 14)]
    return [(su, rk, 0, 0) for su in (1, 2, 3, 4) for rk in range(1, 14)]


class LiveStateTracker:
    """Maintains consistent cross-frame game state, deck card counter, card destruction tracking,
    and full scaling-informant progression."""

    def __init__(
        self,
        char_override: int | None = None,
        tier_override: int | None = None,
        stability_frames: int = 2,
    ) -> None:
        self.char_override = char_override
        self.tier_override = tier_override
        self.stability_frames = max(1, stability_frames)

        self.state = TrackedState(
            character=char_override if char_override is not None else 0,
            tier=tier_override if tier_override is not None else 8,
        )
        self._full_deck: list[tuple[int, int, int, int]] = _default_full_deck(self.state.character)
        self._card_mods: dict[tuple[int, int], tuple[int, int]] = {}
        self._round_seen_cards: Counter[tuple[int, int]] = Counter()
        self._prev_hand_counter: Counter[tuple[int, int]] = Counter()
        self._prev_deck_rem_ui: int | None = None
        self._prev_deck_total_ui: int | None = None
        self._prev_hands_rem: int | None = None
        self._prev_discards_rem: int | None = None
        self._prev_wax_count: int = 0
        self._prev_shop_slots: list[DetectedShopSlot] = []
        self._prev_refresh_cost: int | None = None
        self._in_shop_visit: bool = False
        self._char_locked: bool = char_override is not None
        self._last_round_seen: int = 0
        self._last_score_seen: int = 0
        self._accepted_action_pending_sync: bool = False

        self._candidate_key: tuple[Any, ...] | None = None
        self._candidate_streak: int = 0
        self._last_emitted_key: tuple[Any, ...] | None = None

    def reset_run(self, character: int | None = None, tier: int | None = None) -> None:
        ch = character if character is not None else self.state.character
        tr = tier if tier is not None else self.state.tier
        self.state = TrackedState(character=ch, tier=tr)
        self._full_deck = _default_full_deck(ch)
        self._card_mods.clear()
        self._char_locked = character is not None
        self.tier_override = tier
        self._round_seen_cards.clear()
        self._prev_hand_counter.clear()
        self._prev_deck_total_ui = None
        self._prev_hands_rem = None
        self._prev_discards_rem = None
        self._prev_wax_count = 0
        self._prev_shop_slots = []
        self._prev_refresh_cost = None
        self._in_shop_visit = False
        self._last_round_seen = 0
        self._last_score_seen = 0
        self._candidate_key = None
        self._candidate_streak = 0
        self._last_emitted_key = None
        self.state.deck_cards = list(self._full_deck)
        self.state.event_log.append("已重置整局追踪状态")

    def _reset_round_deck(self) -> None:
        self._round_seen_cards.clear()
        self._prev_hand_counter.clear()
        self.state.deck_cards = list(self._full_deck)

    def _permanently_remove_from_deck(self, cards_to_remove: list[tuple[int, int]]) -> None:
        removed_names: list[str] = []
        for su, rk in cards_to_remove:
            for idx, (dsu, drk, _, _) in enumerate(self._full_deck):
                if dsu == su and drk == rk:
                    self._full_deck.pop(idx)
                    self.state.destroyed_count += 1
                    removed_names.append(format_card_short(su, rk))
                    break
        if removed_names:
            self.state.event_log.append(f"永久摧毁牌库牌: {' '.join(removed_names)} (牌库现 {len(self._full_deck)} 张)")

    def _sync_deck_with_hand(
        self,
        hand_cards: list[DetectedCard],
        deck_rem_ui: int | None,
        deck_tot_ui: int | None,
        hands_changed: bool,
        discards_changed: bool,
    ) -> None:
        cur = Counter((c.suit, c.rank) for c in hand_cards)
        prev = self._prev_hand_counter

        # Detect permanent card destruction (e.g. #18 Decay removes 1-2 cards from hand WITHOUT changing hands/discards,
        # OR deck_total_ui dropped compared to len(_full_deck))
        if deck_tot_ui is not None and 10 <= deck_tot_ui < len(self._full_deck):
            drop = len(self._full_deck) - deck_tot_ui
            if drop <= 4:
                vanished: list[tuple[int, int]] = []
                for k, cnt in prev.items():
                    diff = cnt - cur.get(k, 0)
                    for _ in range(max(0, diff)):
                        vanished.append(k)
                if vanished and not hands_changed and not discards_changed:
                    # Exact cards destroyed from hand via #18 Decay!
                    self._permanently_remove_from_deck(vanished[:drop])
                    if not self._accepted_action_pending_sync:
                        self._apply_destruction_joker_growth(vanished[:drop])
                else:
                    # Trim deck size to match observed deck_tot_ui
                    while len(self._full_deck) > deck_tot_ui:
                        self._full_deck.pop()
                        self.state.destroyed_count += 1
                    self.state.event_log.append(f"同步牌库总数 -> {deck_tot_ui} 张")
        elif deck_tot_ui is not None and deck_tot_ui > len(self._full_deck) and deck_tot_ui <= 70:
            # Cards added to deck (e.g. #39 Chaos Summoner)
            added = deck_tot_ui - len(self._full_deck)
            for _ in range(added):
                self._full_deck.append((1, 2, 8, 0))  # Chaos card
            if not self._accepted_action_pending_sync:
                for jk in self.state.jokers:
                    if jk.id == 38:
                        jk.counter += added
            self.state.event_log.append(f"检测到牌库新增 {added} 张牌 (总数 {deck_tot_ui})")

        # Passive scaling detection when player discarded face cards without clicking Accept
        if discards_changed and not self._accepted_action_pending_sync:
            discarded: list[tuple[int, int]] = []
            for k, cnt in prev.items():
                diff = cnt - cur.get(k, 0)
                for _ in range(max(0, diff)):
                    discarded.append(k)
            if discarded:
                has_ensemble = any(j.id == 31 for j in self.state.jokers)
                faces = sum(1 for _, rk in discarded if has_ensemble or rk in (11, 12, 13))
                for jk in self.state.jokers:
                    if jk.id == 22 and faces > 0:
                        jk.chips += 5 * faces
                        self.state.event_log.append(f"背叛者成长: +{5 * faces} 传闻 (现 +{jk.chips})")

        # Record newly drawn cards from deck
        for k, cnt in cur.items():
            prev_c = prev.get(k, 0)
            if cnt > prev_c:
                self._round_seen_cards[k] += cnt - prev_c
        self._prev_hand_counter = cur

        rem_pool = Counter((su, rk) for su, rk, _, _ in self._full_deck)
        for k, cnt in self._round_seen_cards.items():
            rem_pool[k] = max(0, rem_pool[k] - cnt)

        deck_list: list[tuple[int, int, int, int]] = []
        for (su, rk), cnt in sorted(rem_pool.items()):
            mod_ins, mod_ed = self._card_mods.get((su, rk), (0, 0))
            for _ in range(cnt):
                deck_list.append((su, rk, mod_ins, mod_ed))

        if deck_rem_ui is not None and 0 <= deck_rem_ui < len(deck_list):
            deck_list = deck_list[:deck_rem_ui]
        self.state.deck_cards = deck_list

    def _apply_destruction_joker_growth(self, destroyed: list[tuple[int, int]]) -> None:
        has_ensemble = any(j.id == 31 for j in self.state.jokers)
        for jk in self.state.jokers:
            if jk.id == 65:  # Thief: +20 chips per destroyed card
                jk.chips += 20 * len(destroyed)
                self.state.event_log.append(f"窃贼成长: +{20 * len(destroyed)} 传闻 (现 +{jk.chips})")
            elif jk.id == 66:  # Spy: +0.3x per face destroyed
                faces = sum(1 for _, rk in destroyed if has_ensemble or rk in (11, 12, 13))
                if faces > 0:
                    jk.mult_mul = round(jk.mult_mul + 0.3 * faces, 3)
                    self.state.event_log.append(f"间谍成长: +{0.3 * faces:.1f}× (现 ×{jk.mult_mul:.2f})")

    def apply_simulated_effects(self, effects: dict[str, Any], action_desc: str = "") -> None:
        """Apply exact Rust-simulated post-action state (scaling jokers, hand levels, destroyed cards)
        when the player clicks 'Accept' in the WebUI."""
        if not effects.get("valid", False):
            return
        new_jokers: list[TrackedJoker] = []
        for jd in effects.get("jokers", []):
            new_jokers.append(
                TrackedJoker(
                    id=int(jd["id"]),
                    edition=int(jd["edition"]),
                    is_fate=bool(jd["is_fate"]),
                    chips=int(jd["chips"]),
                    mult=int(jd["mult"]),
                    mult_mul=float(jd["mult_mul"]),
                    counter=int(jd["counter"]),
                )
            )
        self.state.jokers = new_jokers
        if "hand_levels" in effects and len(effects["hand_levels"]) == 9:
            self.state.hand_levels = [int(x) for x in effects["hand_levels"]]
        if "total_lagers_drunk" in effects:
            self.state.total_lagers_drunk = int(effects["total_lagers_drunk"])
        if "shop_refresh_count" in effects:
            self.state.shop_refresh_count = int(effects["shop_refresh_count"])
        if "consumables" in effects:
            self.state.consumables = [int(x) for x in effects["consumables"]]
        destroyed = [(int(c["suit"]), int(c["rank"])) for c in effects.get("destroyed_cards", [])]
        if destroyed:
            self._permanently_remove_from_deck(destroyed)
        for c in effects.get("hand_cards", []):
            ins = int(c.get("insignia", 0))
            ed = int(c.get("edition", 0))
            if ins > 0 or ed > 0:
                self._card_mods[(int(c["suit"]), int(c["rank"]))] = (ins, ed)
        self._accepted_action_pending_sync = True
        if action_desc:
            self.state.event_log.append(f"已采纳并同步成长状态: {action_desc}")

    def _infer_character(self, obs: FrameObservation) -> None:
        if self._char_locked:
            return
        if obs.hand_limit_ui == 10 and (obs.joker_limit_ui is None or obs.joker_limit_ui <= 4):
            self.state.character = 4  # Argos
            self._char_locked = True
        elif obs.joker_limit_ui == 6 and len(self.state.jokers) == 0:
            self.state.character = 1  # Alf
            self._char_locked = True
        elif obs.deck_total_ui == 40:
            self.state.character = 2  # Lorin
            self._char_locked = True
        elif obs.character_hint is not None:
            self.state.character = obs.character_hint
            self._char_locked = True

        if self._char_locked:
            self._full_deck = _default_full_deck(self.state.character)
            self.state.event_log.append(f"锁定角色: {CHARACTERS[self.state.character].zh_name}")

    def _make_decision_key(self, obs: FrameObservation, force: bool = False) -> tuple[Any, ...] | None:
        if obs.scene == SceneType.PLAYING:
            if not obs.hand_cards:
                return None
            # In automatic mode, filter obvious mid-animation frames where almost no cards are detected,
            # but allow slight OCR mismatch (especially right after destroying 2 cards with #18 Decay!)
            if (
                not force
                and obs.hand_count_ui is not None
                and obs.hand_count_ui > 0
                and abs(len(obs.hand_cards) - obs.hand_count_ui) > 2
            ):
                return None
            if not force and obs.hands_remaining is not None and obs.hands_remaining <= 0:
                return None
            hand_sig = tuple(sorted((c.suit, c.rank, c.insignia, c.edition) for c in obs.hand_cards))
            return (
                "playing",
                obs.round_num or self.state.current_round,
                obs.total_score if obs.total_score is not None else self.state.total_score,
                obs.hands_remaining if obs.hands_remaining is not None else self.state.hands_remaining,
                obs.discards_remaining if obs.discards_remaining is not None else self.state.discards_remaining,
                hand_sig,
                tuple(obs.held_wax_ids),
            )
        if obs.scene == SceneType.SHOP:
            if not obs.shop_slots:
                return None
            shop_sig = tuple((s.kind, s.item_id, s.edition, s.is_fate) for s in obs.shop_slots)
            return (
                "shop",
                self.state.current_round,
                obs.money if obs.money is not None else self.state.money,
                obs.refresh_cost if obs.refresh_cost is not None else self.state.refresh_cost,
                shop_sig,
                tuple(obs.held_wax_ids),
            )
        return None

    def update(self, obs: FrameObservation, force: bool = False) -> tuple[bool, TrackedState]:
        """Ingest one parsed frame. When `force=True` (manual 'Analyze Frame' click), bypasses
        stability streak and deduplication so the user always gets fresh advice immediately."""
        self.state.event_log.clear()

        if obs.scene not in (SceneType.PLAYING, SceneType.SHOP):
            if obs.scene == SceneType.ROUND_WIN:
                if not self._accepted_action_pending_sync:
                    for jk in self.state.jokers:
                        if jk.id == 23 and self.state.discards_remaining >= 3:
                            jk.mult_mul = round(jk.mult_mul + 0.3, 3)
                            self.state.event_log.append(f"苦修成长 -> ×{jk.mult_mul:.2f}")
                self._in_shop_visit = False
            self._candidate_key = None
            self._candidate_streak = 0
            return False, self.state

        key = self._make_decision_key(obs, force=force)
        if key is None:
            self._candidate_key = None
            self._candidate_streak = 0
            return False, self.state

        if not force:
            if key == self._candidate_key:
                self._candidate_streak += 1
            else:
                self._candidate_key = key
                self._candidate_streak = 1
            if self._candidate_streak < self.stability_frames:
                return False, self.state

        # Update persistent state from observation
        if obs.scene == SceneType.PLAYING:
            self._in_shop_visit = False
            self._prev_shop_slots = []
            self._infer_character(obs)

            prev_round = self._last_round_seen
            hands_changed = (
                self._prev_hands_rem is not None
                and obs.hands_remaining is not None
                and obs.hands_remaining < self._prev_hands_rem
            )
            discards_changed = (
                self._prev_discards_rem is not None
                and obs.discards_remaining is not None
                and obs.discards_remaining < self._prev_discards_rem
            )

            # Passive Wax Seal usage counter (#16 Wax Collector)
            if (
                obs.wax_count_ui is not None
                and obs.wax_count_ui < self._prev_wax_count
                and not self._accepted_action_pending_sync
            ):
                used_n = self._prev_wax_count - obs.wax_count_ui
                for jk in self.state.jokers:
                    if jk.id == 16:
                        jk.counter += used_n
                        self.state.event_log.append(f"火漆收藏家计数 -> {jk.counter}")

            if obs.round_num is not None:
                self.state.current_round = obs.round_num
            if obs.regular_rounds is not None:
                self.state.regular_rounds = obs.regular_rounds
            if obs.target_score is not None:
                r_idx = max(0, self.state.current_round - 1)
                valid_goals = {
                    goals[r_idx] for goals in TIER_GOALS.values() if r_idx < len(goals)
                }
                if obs.target_score in valid_goals:
                    self.state.target_score = obs.target_score
                else:
                    tier_goals = TIER_GOALS.get(self.state.tier, TIER_GOALS[8])
                    self.state.target_score = tier_goals[min(r_idx, len(tier_goals) - 1)]
            if obs.total_score is not None:
                delta_score = obs.total_score - self._last_score_seen
                if delta_score > self.state.max_hand_score and self.state.current_round == prev_round:
                    self.state.max_hand_score = delta_score
                self._last_score_seen = obs.total_score
                self.state.total_score = obs.total_score
            if obs.money is not None:
                self.state.money = obs.money
            if obs.hands_remaining is not None:
                self.state.hands_remaining = obs.hands_remaining
                self._prev_hands_rem = obs.hands_remaining
            if obs.discards_remaining is not None:
                self.state.discards_remaining = obs.discards_remaining
                self._prev_discards_rem = obs.discards_remaining
            if obs.wax_count_ui is not None:
                self._prev_wax_count = obs.wax_count_ui

            if self.tier_override is None:
                self.state.tier = infer_tier(
                    round_num=self.state.current_round,
                    target_score=self.state.target_score,
                    regular_rounds=obs.regular_rounds,
                    char_idx=self.state.character,
                    discards_max_hint=(
                        obs.discards_remaining
                        if (obs.total_score == 0 and obs.hands_remaining == CHARACTERS[self.state.character].base_hands)
                        else None
                    ),
                    fallback=self.state.tier,
                )

            # Reset deck counter ONLY on an actual new round (round changed, OR deck was reshuffled back up)
            deck_reshuffled = (
                obs.total_score == 0
                and obs.deck_remaining_ui is not None
                and self._prev_deck_rem_ui is not None
                and obs.deck_remaining_ui > self._prev_deck_rem_ui
            )
            if self.state.current_round != prev_round or deck_reshuffled:
                self._reset_round_deck()
                self._last_round_seen = self.state.current_round
                self._last_score_seen = obs.total_score or 0

            self.state.phase = "playing"
            merged_hand: list[DetectedCard] = []
            for c in obs.hand_cards:
                mod_ins, mod_ed = self._card_mods.get((c.suit, c.rank), (0, 0))
                eff_ins = c.insignia if c.insignia > 0 else mod_ins
                eff_ed = c.edition if c.edition > 0 else mod_ed
                if eff_ins > 0 or eff_ed > 0:
                    self._card_mods[(c.suit, c.rank)] = (eff_ins, eff_ed)
                merged_hand.append(
                    DetectedCard(
                        suit=c.suit,
                        rank=c.rank,
                        x=c.x,
                        y=c.y,
                        w=c.w,
                        h=c.h,
                        selected=c.selected,
                        insignia=eff_ins,
                        edition=eff_ed,
                        confidence=c.confidence,
                    )
                )
            self.state.hand_cards = merged_hand
            self.state.consumables = list(obs.held_wax_ids)
            self._sync_deck_with_hand(
                obs.hand_cards,
                obs.deck_remaining_ui,
                obs.deck_total_ui,
                hands_changed=hands_changed,
                discards_changed=discards_changed,
            )
            self._prev_deck_rem_ui = obs.deck_remaining_ui
            self._prev_deck_total_ui = obs.deck_total_ui
            if hands_changed or discards_changed:
                self._accepted_action_pending_sync = False

        elif obs.scene == SceneType.SHOP:
            self.state.phase = "shop"
            if not self._in_shop_visit:
                self._in_shop_visit = True
                self._reset_round_deck()
                self._prev_shop_slots = []
                self._prev_refresh_cost = obs.refresh_cost

            if self._prev_shop_slots and len(obs.shop_slots) == 4:
                ref_inc = (
                    obs.refresh_cost is not None
                    and self._prev_refresh_cost is not None
                    and obs.refresh_cost > self._prev_refresh_cost
                )
                if ref_inc:
                    if not self._accepted_action_pending_sync:
                        self.state.shop_refresh_count += 1
                        for jk in self.state.jokers:
                            if jk.id == 58:
                                jk.counter += 1
                    self._accepted_action_pending_sync = False
                    self.state.event_log.append(f"检测到刷新商店 (累计 {self.state.shop_refresh_count} 次)")
                else:
                    for i in range(4):
                        old_s = self._prev_shop_slots[i]
                        new_s = obs.shop_slots[i]
                        if old_s.kind != "empty" and new_s.kind == "empty":
                            if not self._accepted_action_pending_sync:
                                if old_s.kind == "lager" and 0 <= old_s.item_id < 9:
                                    self.state.hand_levels[old_s.item_id] += 1
                                    self.state.total_lagers_drunk += 1
                                    hm = HANDS[old_s.item_id]
                                    self.state.event_log.append(
                                        f"已购入 {hm.lager_zh} -> {hm.zh_name} Lv.{self.state.hand_levels[old_s.item_id]}"
                                    )
                                elif old_s.kind == "informant" and old_s.item_id in INFORMANT_BY_ID:
                                    if all(j.id != old_s.item_id for j in self.state.jokers):
                                        self.state.jokers.append(
                                            TrackedJoker(
                                                id=old_s.item_id,
                                                edition=old_s.edition,
                                                is_fate=old_s.is_fate,
                                            )
                                        )
                                        jm = INFORMANT_BY_ID[old_s.item_id]
                                        self.state.event_log.append(f"已购入知情者: #{jm.id} {jm.zh_name}")
                                elif old_s.kind == "wax" and old_s.item_id in WAX_SEAL_BY_ID:
                                    wm = WAX_SEAL_BY_ID[old_s.item_id]
                                    self.state.event_log.append(f"已购入火漆: {wm.zh_name}")
                            self._accepted_action_pending_sync = False

            if obs.money is not None:
                self.state.money = obs.money
            if obs.refresh_cost is not None:
                self.state.refresh_cost = obs.refresh_cost
                self._prev_refresh_cost = obs.refresh_cost
            if obs.wax_count_ui is not None:
                self._prev_wax_count = obs.wax_count_ui
            self.state.shop_slots = list(obs.shop_slots)
            self._prev_shop_slots = list(obs.shop_slots)
            self.state.consumables = list(obs.held_wax_ids)

        if not force and key == self._last_emitted_key:
            return False, self.state
        self._last_emitted_key = key
        return True, self.state
