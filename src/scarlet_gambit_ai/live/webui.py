"""Interactive aiohttp WebUI server with live annotated canvas overlay & human-in-the-loop controls."""

from __future__ import annotations

import asyncio
import contextlib
import io
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from aiohttp import web
from PIL import Image

from scarlet_gambit_ai.live.advisor import (
    SLOT_POS_ZH,
    AdvisorConfig,
    LiveAIAdvisor,
    _describe_action_plain,
    _detect_wsl_ips,
)
from scarlet_gambit_ai.live.catalog import (
    CHARACTERS,
    EDITION_NAMES_ZH,
    HANDS,
    INFORMANT_BY_ID,
    INFORMANTS,
    INSIGNIA_NAMES_ZH,
    SUIT_SYMBOLS,
    WAX_SEAL_BY_ID,
    format_card_short,
)
from scarlet_gambit_ai.live.stream import FrameStream, is_live_url
from scarlet_gambit_ai.live.tracker import LiveStateTracker, TrackedJoker, TrackedState
from scarlet_gambit_ai.live.vision import FrameObservation, SceneType, VisionParser

# Exact 1920x1080 UI bounding boxes for screen overlay drawing
PLAY_BTN_BOX = (1070, 662, 320, 56)
DISCARD_BTN_BOX = (532, 662, 330, 56)
REFRESH_BTN_BOX = (555, 938, 320, 56)
NEXT_ROUND_BTN_BOX = (1045, 938, 320, 56)
SHOP_SLOT_BOXES = (
    (440, 276, 510, 218),  # 0 top-left
    (980, 276, 510, 218),  # 1 top-right
    (440, 500, 510, 218),  # 2 bottom-left
    (980, 500, 510, 218),  # 3 bottom-right
)
SHOP_BUY_BTN_BOXES = (
    (780, 456, 156, 34),
    (1320, 456, 156, 34),
    (780, 680, 156, 34),
    (1320, 680, 156, 34),
)


def _wax_slot_box(slot: int, total_wax: int, is_shop: bool) -> tuple[int, int, int, int]:
    y = 300 if is_shop else 210
    if total_wax <= 1:
        return (1568, y, 82, 118)
    x = 1520 if slot == 0 else 1616
    return (x, y, 82, 118)


def build_overlay_boxes(state: TrackedState, action: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Convert an AI action into pixel-accurate 1920x1080 highlight boxes for Canvas overlay."""
    if action is None:
        return []
    boxes: list[dict[str, Any]] = []
    kind = str(action.get("kind", ""))
    arg = int(action.get("arg", 0))
    aux = int(action.get("aux", 0))

    if kind == "play":
        seq = 1
        for idx, c in enumerate(state.hand_cards):
            if (arg & (1 << idx)) != 0:
                boxes.append(
                    {
                        "x": c.x,
                        "y": c.y,
                        "w": c.w,
                        "h": c.h,
                        "color": "#22c55e",
                        "label": f"出牌 {seq} ({format_card_short(c.suit, c.rank)})",
                        "style": "solid",
                    }
                )
                seq += 1
        bx, by, bw, bh = PLAY_BTN_BOX
        boxes.append(
            {"x": bx, "y": by, "w": bw, "h": bh, "color": "#22c55e", "label": "点击出牌", "style": "dashed"}
        )

    elif kind == "discard":
        seq = 1
        for idx, c in enumerate(state.hand_cards):
            if (arg & (1 << idx)) != 0:
                boxes.append(
                    {
                        "x": c.x,
                        "y": c.y,
                        "w": c.w,
                        "h": c.h,
                        "color": "#f97316",
                        "label": f"弃牌 {seq} ({format_card_short(c.suit, c.rank)})",
                        "style": "solid",
                    }
                )
                seq += 1
        bx, by, bw, bh = DISCARD_BTN_BOX
        boxes.append(
            {"x": bx, "y": by, "w": bw, "h": bh, "color": "#f97316", "label": "点击弃牌", "style": "dashed"}
        )

    elif kind == "use_wax":
        wid = state.consumables[arg] if arg < len(state.consumables) else 0
        wname = WAX_SEAL_BY_ID[wid].zh_name if wid in WAX_SEAL_BY_ID else f"火漆#{wid}"
        wx, wy, ww, wh = _wax_slot_box(arg, len(state.consumables), state.phase == "shop")
        boxes.append(
            {"x": wx, "y": wy, "w": ww, "h": wh, "color": "#c084fc", "label": f"使用: {wname}", "style": "solid"}
        )
        seq = 1
        for idx, c in enumerate(state.hand_cards):
            if (aux & (1 << idx)) != 0:
                boxes.append(
                    {
                        "x": c.x,
                        "y": c.y,
                        "w": c.w,
                        "h": c.h,
                        "color": "#c084fc",
                        "label": f"目标 {seq} ({format_card_short(c.suit, c.rank)})",
                        "style": "dashed",
                    }
                )
                seq += 1

    elif kind == "buy_shop" and 0 <= arg < 4:
        sx, sy, sw, sh = SHOP_SLOT_BOXES[arg]
        title, _ = _describe_action_plain(state, action)
        boxes.append(
            {"x": sx, "y": sy, "w": sw, "h": sh, "color": "#eab308", "label": f"推荐{title}", "style": "solid"}
        )
        bx, by, bw, bh = SHOP_BUY_BTN_BOXES[arg]
        boxes.append(
            {"x": bx, "y": by, "w": bw, "h": bh, "color": "#fde047", "label": "点此购买", "style": "dashed"}
        )

    elif kind == "refresh_shop":
        bx, by, bw, bh = REFRESH_BTN_BOX
        boxes.append(
            {
                "x": bx,
                "y": by,
                "w": bw,
                "h": bh,
                "color": "#38bdf8",
                "label": f"点击更换 (-${state.refresh_cost})",
                "style": "solid",
            }
        )

    elif kind == "leave_shop":
        bx, by, bw, bh = NEXT_ROUND_BTN_BOX
        boxes.append(
            {"x": bx, "y": by, "w": bw, "h": bh, "color": "#22c55e", "label": "进入下一回合", "style": "solid"}
        )

    elif kind == "sell_wax":
        wx, wy, ww, wh = _wax_slot_box(arg, len(state.consumables), state.phase == "shop")
        boxes.append(
            {"x": wx, "y": wy, "w": ww, "h": wh, "color": "#ef4444", "label": "卖出此火漆", "style": "dashed"}
        )

    return boxes


class LiveWebController:
    """Thread-safe controller coordinating FrameStream, VisionParser, LiveStateTracker, and LiveAIAdvisor."""

    def __init__(self, source: str, cfg: AdvisorConfig, auto_analyze: bool = False) -> None:
        self.source = source
        self.cfg = cfg
        self.live_mode = is_live_url(source)
        self.auto_analyze = auto_analyze

        self.vision = VisionParser(assets_dir=cfg.assets_dir)
        self.tracker = LiveStateTracker(
            char_override=cfg.char_override,
            tier_override=cfg.tier_override,
            stability_frames=cfg.stability_frames,
        )
        self.advisor = LiveAIAdvisor(cfg)
        self.stream = FrameStream(source, fps=cfg.fps, realtime_file=cfg.realtime_file)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_jpeg: bytes = b""
        self._latest_obs: FrameObservation | None = None
        self._latest_ts: float = 0.0
        self._latest_frame_seq: int = 0

        self._advice: dict[str, Any] | None = None
        self._advice_frame_seq: int = 0
        self._selected_alt_idx: int = 0
        self._rejected_indices: set[int] = set()
        self._proposal_status: str = "idle"  # idle | pending | accepted | rejected_all | analyzing
        self._analyzing: bool = False
        self._logs: list[str] = []

        wsl_ips = _detect_wsl_ips()
        self.lan_ips = wsl_ips
        self.wsl_ip = wsl_ips[0] if wsl_ips else "127.0.0.1"
        port_hint = "12345"
        if ":" in source.rsplit("/", 1)[-1]:
            maybe_port = source.rsplit(":", 1)[-1].split("?", 1)[0]
            if maybe_port.isdigit():
                port_hint = maybe_port
        self.obs_url = (
            f"srt://{self.wsl_ip}:{port_hint}"
            if source.lower().startswith("srt://")
            else f"udp://{self.wsl_ip}:{port_hint}?pkt_size=1316"
        )
        self._push_log(f"系统就绪，输入源: {source}")

    def _push_log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {msg}")
        if len(self._logs) > 60:
            self._logs = self._logs[-60:]

    def start(self) -> None:
        self.stream.start()
        self._worker_thread = threading.Thread(target=self._loop, daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.stream.close()

    @staticmethod
    def _encode_jpeg(frame: np.ndarray) -> bytes:
        im = Image.fromarray(frame)
        # Scale down slightly to 1280x720 for ultra-fast smooth browser streaming while keeping crisp text
        im = im.resize((1280, 720), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def _loop(self) -> None:
        was_connected = False
        for item in self.stream.events(heartbeat_sec=0.5):
            if self._stop_event.is_set():
                break
            if item is None:
                continue
            frame_idx, ts, frame = item
            if self.live_mode and not was_connected:
                was_connected = True
                with self._lock:
                    self._push_log("✓ 已成功连接 OBS 视频流 (1920×1080)")

            jpeg = self._encode_jpeg(frame)
            obs = self.vision.parse(frame, frame_idx=frame_idx, timestamp_sec=ts)

            should_run_auto = False
            with self._lock:
                self._latest_frame = frame
                self._latest_jpeg = jpeg
                self._latest_obs = obs
                self._latest_ts = ts
                self._latest_frame_seq = frame_idx

                # Always let tracker observe passive events (shop buys, refreshes, round transitions)
                # unless we are paused waiting for user to accept/reject a pending proposal
                if self.auto_analyze and self._proposal_status != "pending":
                    triggered, _ = self.tracker.update(obs, force=False)
                    for ev in self.tracker.state.event_log:
                        self._push_log(ev)
                    if triggered:
                        should_run_auto = True
                        self._analyzing = True
                        self._proposal_status = "analyzing"

            if should_run_auto:
                self._run_advice_unlocked()

            # For local video playback without --realtime, pace slightly so user can inspect in WebUI
            if not self.live_mode and not self.cfg.realtime_file:
                time.sleep(0.35)

    def _run_advice_unlocked(self) -> None:
        with self._lock:
            st_copy = self.tracker.state
            frame_seq = self._latest_frame_seq
        try:
            adv = self.advisor.advise(st_copy)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._analyzing = False
                self._proposal_status = "idle"
                self._push_log(f"AI 推理异常: {exc}")
            return

        with self._lock:
            self._advice = adv
            self._advice_frame_seq = frame_seq
            self._selected_alt_idx = 0
            self._rejected_indices.clear()
            self._analyzing = False
            self._proposal_status = "pending"
            title, detail = _describe_action_plain(self.tracker.state, adv["best_action"])
            self._push_log(f"AI 建议: {title} ({detail})")

    def trigger_analyze_now(self) -> dict[str, Any]:
        """Manually analyze the latest video frame right now (button: '继续分析画面')."""
        with self._lock:
            if self._analyzing:
                return {"ok": False, "error": "正在分析中，请稍候"}
            obs = self._latest_obs
            if obs is None:
                return {"ok": False, "error": "尚未收到任何视频帧"}
            if obs.scene not in (SceneType.PLAYING, SceneType.SHOP):
                return {"ok": False, "error": f"当前画面为「{obs.scene.value}」，请切换到对局出牌或桌边服务画面后再分析"}
            triggered, _ = self.tracker.update(obs, force=True)
            for ev in self.tracker.state.event_log:
                self._push_log(ev)
            if not triggered:
                return {"ok": False, "error": "当前帧未能识别出有效手牌或商店槽位"}
            self._analyzing = True
            self._proposal_status = "analyzing"

        self._run_advice_unlocked()
        return {"ok": True}

    def accept_current(self) -> dict[str, Any]:
        """Accept currently selected AI proposal and apply exact Rust-simulated scaling effects."""
        with self._lock:
            act = self._current_selected_action()
            if act is None:
                return {"ok": False, "error": "当前没有待采纳的方案"}
            title, _ = _describe_action_plain(self.tracker.state, act)
            st = self.tracker.state

        effects = self.advisor.simulate_effects(st, act)
        with self._lock:
            self.tracker.apply_simulated_effects(effects, action_desc=title)
            for ev in self.tracker.state.event_log:
                self._push_log(ev)
            self._proposal_status = "accepted"
        return {"ok": True, "applied": title}

    def reject_current(self) -> dict[str, Any]:
        """Reject current proposal and automatically switch to next unrejected alternative."""
        with self._lock:
            if self._advice is None:
                return {"ok": False, "error": "当前没有方案可拒绝"}
            top_acts: list[dict[str, Any]] = self._advice.get("top_actions", [])
            self._rejected_indices.add(self._selected_alt_idx)
            # Find next unrejected alternative
            next_idx: int | None = None
            for i in range(len(top_acts)):
                if i not in self._rejected_indices:
                    next_idx = i
                    break
            if next_idx is not None:
                self._selected_alt_idx = next_idx
                self._proposal_status = "pending"
                title, _ = _describe_action_plain(self.tracker.state, top_acts[next_idx])
                self._push_log(f"已拒绝原方案，切换至备选 #{next_idx + 1}: {title}")
                return {"ok": True, "switched_to": next_idx}
            self._proposal_status = "rejected_all"
            self._push_log("已拒绝全部备选方案，请手动操作后点击「继续分析画面」")
            return {"ok": True, "switched_to": None}

    def select_alternative(self, idx: int) -> dict[str, Any]:
        with self._lock:
            if self._advice is None:
                return {"ok": False, "error": "无方案"}
            top_acts = self._advice.get("top_actions", [])
            if 0 <= idx < len(top_acts):
                self._selected_alt_idx = idx
                self._proposal_status = "pending"
                return {"ok": True}
            return {"ok": False, "error": "索引越界"}

    def _current_selected_action(self) -> dict[str, Any] | None:
        if self._advice is None:
            return None
        top_acts: list[dict[str, Any]] = self._advice.get("top_actions", [])
        if top_acts and 0 <= self._selected_alt_idx < len(top_acts):
            return top_acts[self._selected_alt_idx]
        return self._advice.get("best_action")

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def edit_state(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Handle manual WebUI state edits (add/delete/update scaling jokers, hand levels, char/tier, reset)."""
        op = str(payload.get("op", ""))
        with self._lock:
            st = self.tracker.state
            if op == "set_auto":
                self.auto_analyze = bool(payload.get("value", False))
                self._push_log(f"切换模式: {'自动跟屏分析' if self.auto_analyze else '手动触发分析'}")
            elif op == "reset_run":
                ch = payload.get("character")
                tr = payload.get("tier")
                self.tracker.reset_run(
                    character=int(ch) if ch is not None else None,
                    tier=int(tr) if tr is not None else None,
                )
                self._advice = None
                self._proposal_status = "idle"
                self._push_log("已重置整局状态")
            elif op == "set_meta":
                if "character" in payload:
                    st.character = max(0, min(5, int(payload["character"])))
                    self.tracker._char_locked = True
                if "tier" in payload:
                    st.tier = max(1, min(8, int(payload["tier"])))
                    self.tracker.tier_override = st.tier
                self._push_log(f"已设定: {CHARACTERS[st.character].zh_name} / Tier {st.tier}")
            elif op == "add_joker":
                jid = int(payload.get("id", 0))
                if jid in INFORMANT_BY_ID:
                    st.jokers.append(
                        TrackedJoker(
                            id=jid,
                            edition=max(0, min(4, int(payload.get("edition", 0)))),
                            is_fate=bool(payload.get("is_fate", False)),
                            chips=int(payload.get("chips", 0)),
                            mult=int(payload.get("mult", 0)),
                            mult_mul=max(1.0, float(payload.get("mult_mul", 1.0))),
                            counter=max(0, int(payload.get("counter", 0))),
                        )
                    )
                    self._push_log(f"手动添加知情者: #{jid} {INFORMANT_BY_ID[jid].zh_name}")
            elif op == "remove_joker":
                idx = int(payload.get("index", -1))
                if 0 <= idx < len(st.jokers):
                    rm = st.jokers.pop(idx)
                    self._push_log(f"移除知情者: #{rm.id} {INFORMANT_BY_ID[rm.id].zh_name}")
            elif op == "move_joker":
                idx = int(payload.get("index", -1))
                delta = int(payload.get("delta", 0))
                ni = idx + delta
                if 0 <= idx < len(st.jokers) and 0 <= ni < len(st.jokers):
                    st.jokers[idx], st.jokers[ni] = st.jokers[ni], st.jokers[idx]
            elif op == "update_joker":
                idx = int(payload.get("index", -1))
                if 0 <= idx < len(st.jokers):
                    jk = st.jokers[idx]
                    if "chips" in payload:
                        jk.chips = max(0, int(payload["chips"]))
                    if "mult" in payload:
                        jk.mult = max(0, int(payload["mult"]))
                    if "mult_mul" in payload:
                        jk.mult_mul = max(1.0, round(float(payload["mult_mul"]), 3))
                    if "counter" in payload:
                        jk.counter = max(0, int(payload["counter"]))
                    if "edition" in payload:
                        jk.edition = max(0, min(4, int(payload["edition"])))
                    if "is_fate" in payload:
                        jk.is_fate = bool(payload["is_fate"])
            elif op == "set_hand_level":
                hi = int(payload.get("hand_idx", -1))
                lv = max(1, min(99, int(payload.get("level", 1))))
                if 0 <= hi < 9:
                    st.hand_levels[hi] = lv
            else:
                return {"ok": False, "error": f"Unknown op: {op}"}
        return {"ok": True}

    def snapshot_json(self) -> dict[str, Any]:
        net = self.stream.status()
        with self._lock:
            st = self.tracker.state
            obs = self._latest_obs
            adv = self._advice
            cur_act = self._current_selected_action()
            sel_idx = self._selected_alt_idx
            rejected = sorted(self._rejected_indices)
            status = self._proposal_status
            analyzing = self._analyzing
            logs = list(self._logs[-18:])

            # Build readable top alternatives
            alts: list[dict[str, Any]] = []
            if adv is not None:
                for i, act in enumerate(adv.get("top_actions", [])[:5]):
                    t_str, d_str = _describe_action_plain(st, act)
                    alts.append(
                        {
                            "idx": i,
                            "title": t_str,
                            "detail": d_str,
                            "visits": act.get("visits", 0),
                            "mean_q": round(float(act.get("mean_q", 0.0)), 2),
                            "win_prob_pct": round(float(act.get("win_prob", 0.0)) * 100.0, 1),
                            "selected": i == sel_idx,
                            "rejected": i in self._rejected_indices,
                            "is_lethal": bool(act.get("is_lethal", False)),
                        }
                    )

            cur_title, cur_detail = ("", "")
            if cur_act is not None:
                cur_title, cur_detail = _describe_action_plain(st, cur_act)

            # Debug recognition boxes (all detected hand cards / shop slots)
            debug_boxes: list[dict[str, Any]] = []
            if obs is not None:
                for i, c in enumerate(obs.hand_cards):
                    debug_boxes.append(
                        {
                            "x": c.x,
                            "y": c.y,
                            "w": c.w,
                            "h": c.h,
                            "label": f"{i + 1}:{format_card_short(c.suit, c.rank, c.insignia, c.edition)}",
                        }
                    )

            jokers_view = []
            for idx, j in enumerate(st.jokers):
                jm = INFORMANT_BY_ID[j.id]
                jokers_view.append(
                    {
                        "index": idx,
                        "id": j.id,
                        "zh_name": jm.zh_name,
                        "edition": j.edition,
                        "edition_zh": EDITION_NAMES_ZH.get(j.edition, ""),
                        "is_fate": j.is_fate,
                        "chips": j.chips,
                        "mult": j.mult,
                        "mult_mul": round(float(j.mult_mul), 2),
                        "counter": j.counter,
                        "scaling_field": jm.scaling_field,
                        "scaling_label": jm.scaling_label,
                        "scaling_hint": jm.scaling_hint,
                        "scaling_summary": j.scaling_summary(),
                    }
                )

            opt_order_names: list[str] = []
            if adv is not None and adv.get("needs_reorder"):
                opt_order_names = [
                    INFORMANT_BY_ID[jid].zh_name
                    for jid in adv.get("optimal_joker_ids", [])
                    if jid in INFORMANT_BY_ID
                ]

            return {
                "stream": {
                    "source": self.source,
                    "live": self.live_mode,
                    "obs_url": self.obs_url,
                    "wsl_ip": self.wsl_ip,
                    "connected": net.connected,
                    "frames_received": net.frames_received,
                    "measured_fps": round(net.measured_fps, 1),
                    "seconds_since_last_frame": (
                        round(net.seconds_since_last_frame, 1)
                        if net.seconds_since_last_frame is not None
                        else None
                    ),
                    "elapsed_sec": round(net.elapsed_sec, 1),
                    "eof": net.eof,
                    "last_error": net.last_error,
                    "scene": obs.scene.value if obs is not None else "waiting",
                },
                "control": {
                    "auto_analyze": self.auto_analyze,
                    "analyzing": analyzing,
                    "proposal_status": status,
                    "selected_alt_idx": sel_idx,
                    "rejected_indices": rejected,
                },
                "state": {
                    "character": st.character,
                    "character_zh": CHARACTERS[st.character].zh_name,
                    "tier": st.tier,
                    "phase": st.phase,
                    "round": st.current_round,
                    "regular_rounds": st.regular_rounds,
                    "total_score": st.total_score,
                    "target_score": st.target_score,
                    "money": st.money,
                    "hands_remaining": st.hands_remaining,
                    "discards_remaining": st.discards_remaining,
                    "deck_remaining": len(st.deck_cards),
                    "destroyed_count": st.destroyed_count,
                    "refresh_cost": st.refresh_cost,
                    "shop_refresh_count": st.shop_refresh_count,
                    "hand_cards": [
                        {
                            "idx": i + 1,
                            "suit": c.suit,
                            "symbol": SUIT_SYMBOLS.get(c.suit, "?"),
                            "text": format_card_short(c.suit, c.rank, c.insignia, c.edition),
                            "insignia": INSIGNIA_NAMES_ZH.get(c.insignia, ""),
                            "edition": EDITION_NAMES_ZH.get(c.edition, ""),
                        }
                        for i, c in enumerate(st.hand_cards)
                    ],
                    "shop_slots": [
                        {
                            "pos": SLOT_POS_ZH[i],
                            "kind": s.kind,
                            "name": (
                                INFORMANT_BY_ID[s.item_id].zh_name
                                if s.kind == "informant" and s.item_id in INFORMANT_BY_ID
                                else (
                                    HANDS[s.item_id].lager_zh
                                    if s.kind == "lager" and 0 <= s.item_id < 9
                                    else (
                                        WAX_SEAL_BY_ID[s.item_id].zh_name
                                        if s.kind == "wax" and s.item_id in WAX_SEAL_BY_ID
                                        else "空"
                                    )
                                )
                            ),
                            "price": s.price,
                            "is_fate": s.is_fate,
                            "edition_zh": EDITION_NAMES_ZH.get(s.edition, ""),
                        }
                        for i, s in enumerate(st.shop_slots)
                    ],
                    "jokers": jokers_view,
                    "consumables": [
                        WAX_SEAL_BY_ID[w].zh_name for w in st.consumables if w in WAX_SEAL_BY_ID
                    ],
                    "hand_levels": [
                        {"idx": i, "zh_name": HANDS[i].zh_name, "level": st.hand_levels[i]}
                        for i in range(9)
                    ],
                },
                "advice": (
                    None
                    if adv is None
                    else {
                        "title": cur_title,
                        "detail": cur_detail,
                        "win_prob_pct": round(float(adv.get("win_prob_est", 0.0)) * 100.0, 1),
                        "v_return": round(float(adv.get("v_return", 0.0)), 1),
                        "exp_max_score": round(float(adv.get("v_exp_max_score", 0.0))),
                        "sims_done": int(adv.get("sims_done", 0)),
                        "elapsed_ms": round(float(adv.get("elapsed_ms", 0.0))),
                        "model_tag": str(adv.get("model_tag", "")),
                        "needs_reorder": bool(adv.get("needs_reorder", False)),
                        "optimal_order_names": opt_order_names,
                        "alternatives": alts,
                    }
                ),
                "overlay_boxes": build_overlay_boxes(st, cur_act) if status != "rejected_all" else [],
                "debug_boxes": debug_boxes,
                "logs": logs,
            }


def build_catalog_payload() -> dict[str, Any]:
    return {
        "characters": [{"idx": c.idx, "zh": c.zh_name, "en": c.en_name} for c in CHARACTERS],
        "informants": [
            {
                "id": j.id,
                "zh": j.zh_name,
                "en": j.en_name,
                "scaling_field": j.scaling_field,
                "scaling_hint": j.scaling_hint,
            }
            for j in INFORMANTS
        ],
        "editions": [{"id": k, "zh": v or "普通"} for k, v in EDITION_NAMES_ZH.items()],
    }


def create_web_app(controller: LiveWebController) -> web.Application:
    app = web.Application()
    html_path = Path(__file__).with_name("webui_index.html")
    catalog_json = build_catalog_payload()

    async def index(_request: web.Request) -> web.Response:
        return web.Response(
            text=html_path.read_text(encoding="utf-8"),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def api_catalog(_request: web.Request) -> web.Response:
        return web.json_response(catalog_json)

    async def api_state(_request: web.Request) -> web.Response:
        return web.json_response(controller.snapshot_json())

    async def api_frame(_request: web.Request) -> web.Response:
        jpg = controller.get_latest_jpeg()
        if not jpg:
            return web.Response(status=204)
        return web.Response(
            body=jpg,
            content_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    async def api_analyze(_request: web.Request) -> web.Response:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, controller.trigger_analyze_now)
        return web.json_response(res)

    async def api_accept(_request: web.Request) -> web.Response:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, controller.accept_current)
        return web.json_response(res)

    async def api_reject(_request: web.Request) -> web.Response:
        res = controller.reject_current()
        return web.json_response(res)

    async def api_select(request: web.Request) -> web.Response:
        body = await request.json()
        res = controller.select_alternative(int(body.get("idx", 0)))
        return web.json_response(res)

    async def api_edit(request: web.Request) -> web.Response:
        body = await request.json()
        res = controller.edit_state(body)
        return web.json_response(res)

    app.router.add_get("/", index)
    app.router.add_get("/api/catalog", api_catalog)
    app.router.add_get("/api/state", api_state)
    app.router.add_get("/api/frame.jpg", api_frame)
    app.router.add_post("/api/analyze", api_analyze)
    app.router.add_post("/api/accept", api_accept)
    app.router.add_post("/api/reject", api_reject)
    app.router.add_post("/api/select", api_select)
    app.router.add_post("/api/edit", api_edit)
    return app


def run_web_assistant(
    source: str,
    cfg: AdvisorConfig,
    host: str = "0.0.0.0",
    port: int = 8765,
    auto_analyze: bool = False,
) -> None:
    """Launch the live WebUI server (accessible directly at http://localhost:8765 from Windows browser)."""
    controller = LiveWebController(source, cfg, auto_analyze=auto_analyze)
    controller.start()
    app = create_web_app(controller)

    print("=" * 72)
    print("《红藤秘弈》实时 AI 决策 WebUI 已启动！")
    print(f"  本机打开:   http://localhost:{port}")
    if host in ("0.0.0.0", "::"):
        lan_urls = [f"http://{ip}:{port}" for ip in controller.lan_ips] or [f"http://{controller.wsl_ip}:{port}"]
        print(f"  手机/局域网: {'  |  '.join(lan_urls)}")
        print(f"  提示: 请确认手机与电脑在同一 Wi-Fi；若无法打开请检查 Windows 防火墙放行 TCP {port}")
    else:
        print(f"  监听地址:   http://{host}:{port}")
    print(f"  视频输入源: {source}")
    if controller.live_mode:
        print(f"  OBS 推流URL: {controller.obs_url}  (容器: mpegts)")
    print(f"  初始模式: {'自动跟屏' if auto_analyze else '手动点击分析/采纳/拒绝'}")
    print("=" * 72)

    try:
        web.run_app(app, host=host, port=port, print=None)
    finally:
        with contextlib.suppress(Exception):
            controller.stop()
