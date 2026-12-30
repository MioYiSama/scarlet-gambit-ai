"""Real-time Neural-Guided SO-ISMCTS + Shop Tree AI Advisor with Rich console UI."""

from __future__ import annotations

import ipaddress
import json
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.live.catalog import (
    CHAR_NAME_TO_IDX,
    CHARACTERS,
    EDITION_NAMES_ZH,
    HANDS,
    INFORMANT_BY_ID,
    SUIT_STYLES,
    WAX_SEAL_BY_ID,
    format_card_short,
)
from scarlet_gambit_ai.live.stream import FrameStream, is_live_url
from scarlet_gambit_ai.live.tracker import LiveStateTracker, TrackedState
from scarlet_gambit_ai.live.vision import VisionParser
from scarlet_gambit_ai.model import ScarletGambitNet, unpack_obs_dict
from scarlet_gambit_ai.ppo import load_model_from_checkpoint

SLOT_POS_ZH = ("左上①", "右上②", "左下③", "右下④")


@dataclass
class AdvisorConfig:
    ckpt: str = "runs/stage1_ppo/ckpt_stage1_best.ckpt"
    alf_ckpt: str | None = "runs/alf_specialist_v2/ckpt_alf_best.ckpt"
    assets_dir: str = "assets"
    play_sims: int = 256
    shop_rollouts: int = 8
    shop_refresh_samples: int = 12
    shop_max_leaves: int = 24
    budget_ms: int = 500
    fps: float = 2.0
    stability_frames: int = 2
    char_override: int | None = None
    tier_override: int | None = None
    realtime_file: bool = False


def _detect_model_profile(ckpt_path: str) -> tuple[bool, str]:
    """Detect whether a checkpoint is a pure/exponential high-score model (trained on v_return + v_log_max
    rather than v_r24/v_rounds) and return `(is_highscore, display_tag)`."""
    p_low = ckpt_path.lower()
    if "exp_highscore" in p_low:
        return True, "指数万亿猎手"
    if "pure_max" in p_low:
        return True, "纯高分模型"
    if Path(ckpt_path).is_file():
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hp = meta.get("hyper_parameters", {})
        if isinstance(hp, dict) and "aux_lmax_coef" in hp and "aux_v_coef" not in hp:
            return True, "指数高分模型"
    return False, "全角色通用模型"


class LiveAIAdvisor:
    """Combines our Entity Transformer with Rust SO-ISMCTS / Shop Tree."""

    def __init__(self, cfg: AdvisorConfig, console: Console | None = None) -> None:
        self.cfg = cfg
        self.console = console or Console()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.general_is_highscore, self.general_tag = _detect_model_profile(cfg.ckpt)
        self.general_model: ScarletGambitNet = load_model_from_checkpoint(cfg.ckpt, self.device)
        self.general_model.eval()

        self.alf_model: ScarletGambitNet | None = None
        if cfg.alf_ckpt and Path(cfg.alf_ckpt).is_file():
            self.alf_model = load_model_from_checkpoint(cfg.alf_ckpt, self.device)
            self.alf_model.eval()

        self.session = _core.PyLiveSession(2026)

    def _select_model(self, character: int) -> tuple[ScarletGambitNet, str, bool]:
        if character == 1 and self.alf_model is not None:
            return self.alf_model, "Alf专家分支(v2)", False
        return self.general_model, self.general_tag, self.general_is_highscore

    @torch.no_grad()
    def advise(self, state: TrackedState) -> dict[str, Any]:
        t0 = time.perf_counter()
        model, model_tag, is_highscore = self._select_model(state.character)
        engine_json = json.dumps(state.to_engine_dict())
        self.session.set_state_json(engine_json)

        raw = self.session.get_obs()
        obs = unpack_obs_dict(raw, self.device)
        is_shop = obs["is_shop"][0].item() > 0

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=(self.device.type == "cuda"),
        ):
            bb = model.encode(obs)
            vals = model.value_heads(bb.global_ctx)
            v_r14 = float(torch.sigmoid(vals["v_r14_logit"][0]).float().item())
            v_r24 = float(torch.sigmoid(vals["v_r24_logit"][0]).float().item())
            v_return = float(vals["v_return"][0].float().item())
            v_rounds = float(vals["v_rounds"][0].float().item()) * 24.0
            v_log_max = float(vals["v_log_max"][0].float().item())
            play_t_probs = F.softmax(model.play_type_logits(bb, obs), dim=-1).float()[0].cpu().numpy()
            cand_probs = F.softmax(model.play_cand_logits(bb, obs), dim=-1).float()[0].cpu().numpy()
            shop_probs = F.softmax(model.shop_logits(bb, obs), dim=-1).float()[0].cpu().tolist()

        play_cand_priors: list[tuple[int, float]] = []
        extra_discards: list[tuple[int, float]] = []
        wax_priors: list[tuple[int, int, float]] = []
        shop_leaf_vals: list[tuple[float, float, float, float]] = []

        if not is_shop:
            p_play = float(play_t_probs[0])
            p_disc = float(play_t_probs[1])
            cand_valid = obs["cand_valid"][0].cpu().numpy()
            valid_c = np.where(cand_valid > 0)[0]
            if len(valid_c) > 0:
                top_order = valid_c[np.argsort(-cand_probs[valid_c])[:16]]
                play_cand_priors = [(int(ci), float(p_play * cand_probs[ci])) for ci in top_order]
            if obs["play_type_mask"][0, 1].item() > 0:
                beam = model.pointer_head.topk_beam_masks(
                    bb.global_ctx.float(),
                    bb.hand_tokens.float(),
                    obs["hand_mask"] > 0,
                    mode_id=0,
                    min_targets=1,
                    max_targets=5,
                    beam_k=6,
                )
                extra_discards = [(m, float(max(p_disc, 0.01) * pr)) for m, pr in beam]
            for w_slot in range(2):
                p_wax = float(play_t_probs[2 + w_slot])
                if p_wax > 0.01 and obs["play_type_mask"][0, 2 + w_slot].item() > 0:
                    wid = int(obs["wax_ids"][0, w_slot].item())
                    min_t = int(obs["wax_target_bounds"][0, w_slot * 2].item())
                    max_t = int(obs["wax_target_bounds"][0, w_slot * 2 + 1].item())
                    if max_t <= 0:
                        wax_priors.append((w_slot, 0, p_wax))
                    elif 1 <= wid <= 18:
                        w_beam = model.pointer_head.topk_beam_masks(
                            bb.global_ctx.float(),
                            bb.hand_tokens.float(),
                            obs["hand_mask"] > 0,
                            mode_id=wid,
                            min_targets=min_t,
                            max_targets=max_t,
                            beam_k=3,
                        )
                        wax_priors.extend((w_slot, m, float(p_wax * pr)) for m, pr in w_beam)
        else:
            leaves_raw = self.session.get_shop_leaves_obs(self.cfg.shop_max_leaves)
            if leaves_raw is not None:
                l_obs = unpack_obs_dict(leaves_raw, self.device)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=(self.device.type == "cuda"),
                ):
                    l_bb = model.encode(l_obs)
                    l_vals = model.value_heads(l_bb.global_ctx)
                    lr24 = torch.sigmoid(l_vals["v_r24_logit"]).float().cpu().tolist()
                    lrnd = l_vals["v_rounds"].float().cpu().tolist()
                    lret = l_vals["v_return"].float().cpu().tolist()
                    lmax = l_vals["v_log_max"].float().cpu().tolist()
                if is_highscore:
                    # High-score checkpoints train v_return (convex score potential) + v_log_max,
                    # NOT v_r24/v_rounds: lock lr24=1.0 so Shop Tree maximizes v_return + v_log_max!
                    shop_leaf_vals = [(1.0, 0.0, r * 4.0, lm) for r, lm in zip(lret, lmax, strict=True)]
                else:
                    shop_leaf_vals = list(zip(lr24, lrnd, lret, lmax, strict=True))

        # IMPORTANT: On R1-R23, NEVER force `root_v_r24=1.0` for high-score models —
        # keep strict survival priority in-round so we never suicide-holdback with unused discards!
        # (R24 finale automatically unlocks MaxHandScore inside Rust SO-ISMCTS.)
        root_vr24_for_search = 0.0 if is_highscore else v_r24
        res = self.session.search_advice(
            root_vr24_for_search,
            play_cand_priors,
            extra_discards,
            shop_probs,
            shop_leaf_vals,
            self.cfg.play_sims,
            self.cfg.shop_rollouts,
            self.cfg.shop_refresh_samples,
            self.cfg.shop_max_leaves,
            self.cfg.budget_ms,
            wax_priors,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res["v_r14"] = v_r14
        res["v_r24"] = v_r24
        res["v_return"] = v_return
        res["v_rounds"] = v_rounds
        res["v_exp_max_score"] = float(np.expm1(max(0.0, v_log_max)))
        res["model_tag"] = model_tag
        res["elapsed_ms"] = elapsed_ms
        return dict(res)

    def simulate_effects(self, state: TrackedState, action: dict[str, Any]) -> dict[str, Any]:
        """Run exact Rust 9-phase action simulation on `state` to get updated scaling jokers,
        hand levels, consumables, and destroyed cards."""
        engine_json = json.dumps(state.to_engine_dict())
        self.session.set_state_json(engine_json)
        kind = str(action.get("kind", ""))
        arg = int(action.get("arg", 0))
        aux = int(action.get("aux", 0))
        return dict(self.session.simulate_action_effects(kind, arg, aux))


def _format_cards_by_mask(state: TrackedState, mask: int) -> tuple[Text, str]:
    """Return colored Rich Text and 1-based position string for cards selected by `mask`."""
    rich_cards = Text()
    pos_list: list[str] = []
    first = True
    for idx, c in enumerate(state.hand_cards):
        if (mask & (1 << idx)) != 0:
            if not first:
                rich_cards.append(" ")
            first = False
            label = format_card_short(c.suit, c.rank, c.insignia, c.edition)
            rich_cards.append(label, style=SUIT_STYLES.get(c.suit, "bold white"))
            pos_list.append(f"#{idx + 1}")
    return rich_cards, " ".join(pos_list)


def _describe_action_plain(state: TrackedState, act: dict[str, Any]) -> tuple[str, str]:
    """Return `(short_action_title, detail_note)` for any engine action dict."""
    kind = str(act.get("kind", ""))
    arg = int(act.get("arg", 0))
    aux = int(act.get("aux", 0))

    if kind == "play":
        cards_str = " ".join(
            format_card_short(c.suit, c.rank, c.insignia, c.edition)
            for i, c in enumerate(state.hand_cards)
            if (arg & (1 << i)) != 0
        )
        pos_str = ",".join(str(i + 1) for i in range(len(state.hand_cards)) if (arg & (1 << i)) != 0)
        ht_idx = int(act.get("hand_type", 8))
        hm = HANDS[ht_idx]
        lv = state.hand_levels[ht_idx]
        exp_s = float(act.get("expected_score", 0.0))
        min_s = int(act.get("min_score", 0))
        max_s = int(act.get("max_score", 0))
        lethal = bool(act.get("is_lethal", False))
        tag = " [稳杀本轮!]" if lethal else (" [期望斩杀]" if act.get("exp_lethal") else "")
        score_txt = (
            f"{round(exp_s):,} 分"
            if min_s == max_s
            else f"期望 {round(exp_s):,} ({min_s:,}~{max_s:,})"
        )
        return f"出牌 [{pos_str}]: {cards_str}", f"{hm.zh_name}(Lv.{lv}) -> {score_txt}{tag}"

    if kind == "discard":
        cards_str = " ".join(
            format_card_short(c.suit, c.rank, c.insignia, c.edition)
            for i, c in enumerate(state.hand_cards)
            if (arg & (1 << i)) != 0
        )
        pos_str = ",".join(str(i + 1) for i in range(len(state.hand_cards)) if (arg & (1 << i)) != 0)
        return f"弃牌 [{pos_str}]: {cards_str}", "换牌寻找更高组合/保底斩杀"

    if kind == "use_wax":
        wid = state.consumables[arg] if arg < len(state.consumables) else 0
        wname = WAX_SEAL_BY_ID[wid].zh_name if wid in WAX_SEAL_BY_ID else f"火漆#{wid}"
        if aux == 0:
            return f"使用火漆槽{arg + 1}: {wname}", "即时生效"
        cards_str = " ".join(
            format_card_short(c.suit, c.rank, c.insignia, c.edition)
            for i, c in enumerate(state.hand_cards)
            if (aux & (1 << i)) != 0
        )
        return f"使用火漆槽{arg + 1}: {wname} -> {cards_str}", "强化目标手牌"

    if kind == "buy_shop":
        pos = SLOT_POS_ZH[arg] if 0 <= arg < 4 else f"槽{arg + 1}"
        if arg < len(state.shop_slots):
            s = state.shop_slots[arg]
            if s.kind == "informant" and s.item_id in INFORMANT_BY_ID:
                jm = INFORMANT_BY_ID[s.item_id]
                ed = f"[{EDITION_NAMES_ZH[s.edition]}]" if s.edition > 0 else ""
                fate = "[宿命]" if s.is_fate else ""
                return f"购买 {pos}: 知情者 #{jm.id} {jm.zh_name}{ed}{fate} (${s.price})", f"当前线索 ${state.money}"
            if s.kind == "lager" and 0 <= s.item_id < 9:
                hm = HANDS[s.item_id]
                return f"购买 {pos}: {hm.lager_zh} (${s.price})", f"升级 {hm.zh_name} -> Lv.{state.hand_levels[s.item_id] + 1}"
            if s.kind == "wax" and s.item_id in WAX_SEAL_BY_ID:
                wm = WAX_SEAL_BY_ID[s.item_id]
                return f"购买 {pos}: 火漆「{wm.zh_name}」(${s.price})", f"当前线索 ${state.money}"
        return f"购买 {pos}", ""

    if kind == "refresh_shop":
        return f"刷新桌边服务 (-${state.refresh_cost})", f"刷新后剩余 ${state.money - state.refresh_cost}"

    if kind == "leave_shop":
        interest = 0 if state.character == 3 else min(state.money // 5, 5)
        return "离开商店 -> 进入下一回合", f"保留 ${state.money} 线索 (下轮利息 +${interest})"

    if kind == "sell_joker":
        if arg < len(state.jokers):
            jm = INFORMANT_BY_ID[state.jokers[arg].id]
            return f"卖出知情者槽{arg + 1}: {jm.zh_name}", "腾出槽位/补利息"
        return f"卖出知情者槽{arg + 1}", ""

    if kind == "sell_wax":
        wid = state.consumables[arg] if arg < len(state.consumables) else 0
        wname = WAX_SEAL_BY_ID[wid].zh_name if wid in WAX_SEAL_BY_ID else f"火漆#{wid}"
        return f"卖出火漆槽{arg + 1}: {wname}", "变现线索"

    return f"{kind}({arg},{aux})", ""


def render_advice_console(
    console: Console,
    state: TrackedState,
    advice: dict[str, Any],
    timestamp_sec: float,
) -> None:
    """Render a crisp, high-readability Chinese decision panel to the terminal."""
    ch = CHARACTERS[state.character]
    phase_zh = "对局出牌" if state.phase == "playing" else "桌边服务(商店)"
    mm, ss = divmod(int(timestamp_sec), 60)

    # 1. Header summary line
    header = Text()
    header.append(f"[{mm:02d}:{ss:02d}] ", style="dim")
    header.append(f"{ch.zh_name} ", style="bold magenta")
    header.append(f"Tier {state.tier}  ", style="bold cyan")
    header.append(f"R{state.current_round}/{state.regular_rounds}  ", style="bold white")
    if state.phase == "playing":
        header.append(f"比分 {state.total_score:,} / {state.target_score:,}  ", style="bold yellow")
        header.append(f"出牌:{state.hands_remaining}  弃牌:{state.discards_remaining}  ", style="white")
    header.append(f"线索:${state.money}  ", style="bold green")
    header.append(f"牌库:{len(state.deck_cards)}张  ", style="dim")
    header.append(f"| {phase_zh}", style="bold blue")

    body_lines: list[Text] = []
    if state.event_log:
        ev = Text("事件: " + " ; ".join(state.event_log), style="italic cyan")
        body_lines.append(ev)

    # Current hand or shop overview
    if state.phase == "playing":
        hand_line = Text("当前手牌: ", style="bold")
        for idx, c in enumerate(state.hand_cards):
            if idx > 0:
                hand_line.append(" ")
            hand_line.append(f"{idx + 1}:", style="dim")
            hand_line.append(
                format_card_short(c.suit, c.rank, c.insignia, c.edition),
                style=SUIT_STYLES.get(c.suit, "white"),
            )
        body_lines.append(hand_line)
    else:
        shop_line = Text("商店货架: ", style="bold")
        for idx, s in enumerate(state.shop_slots):
            if idx > 0:
                shop_line.append(" | ", style="dim")
            pos = SLOT_POS_ZH[idx]
            if s.kind == "empty":
                shop_line.append(f"{pos} 空", style="dim")
            elif s.kind == "informant" and s.item_id in INFORMANT_BY_ID:
                jm = INFORMANT_BY_ID[s.item_id]
                ed = f"·{EDITION_NAMES_ZH[s.edition]}" if s.edition > 0 else ""
                ft = "·宿命" if s.is_fate else ""
                shop_line.append(f"{pos} {jm.zh_name}{ed}{ft}(${s.price})", style="yellow")
            elif s.kind == "lager" and 0 <= s.item_id < 9:
                shop_line.append(f"{pos} {HANDS[s.item_id].lager_zh}(${s.price})", style="cyan")
            elif s.kind == "wax" and s.item_id in WAX_SEAL_BY_ID:
                shop_line.append(f"{pos} {WAX_SEAL_BY_ID[s.item_id].zh_name}(${s.price})", style="magenta")
        body_lines.append(shop_line)

    # Owned Jokers / Wax / Upgraded hands
    assets_parts: list[str] = []
    if state.jokers:
        jk_str = ", ".join(
            f"{INFORMANT_BY_ID[j.id].zh_name}{'(宿)' if j.is_fate else ''}"
            for j in state.jokers
            if j.id in INFORMANT_BY_ID
        )
        assets_parts.append(f"知情者({len(state.jokers)}): {jk_str}")
    if state.consumables:
        wx_str = ", ".join(
            WAX_SEAL_BY_ID[w].zh_name for w in state.consumables if w in WAX_SEAL_BY_ID
        )
        assets_parts.append(f"火漆: {wx_str}")
    up_hands = [f"{HANDS[i].zh_name}Lv.{lv}" for i, lv in enumerate(state.hand_levels) if lv > 1]
    if up_hands:
        assets_parts.append("牌型升级: " + ", ".join(up_hands))
    if assets_parts:
        body_lines.append(Text("  |  ".join(assets_parts), style="dim"))

    # 2. Primary AI Recommendation
    best = advice["best_action"]
    best_title, best_detail = _describe_action_plain(state, best)
    rec = Text("\n>>> AI 最佳建议: ", style="bold bright_green")
    rec.append(best_title, style="bold bright_yellow")
    if best_detail:
        rec.append(f"   ({best_detail})", style="bold white")
    body_lines.append(rec)

    if advice.get("needs_reorder"):
        opt_names = " -> ".join(
            INFORMANT_BY_ID[jid].zh_name for jid in advice["optimal_joker_ids"] if jid in INFORMANT_BY_ID
        )
        body_lines.append(Text(f"  [!] 建议先调整知情者顺序(左→右): {opt_names}", style="bold bright_red"))

    # 3. Value & search telemetry line
    win_pct = float(advice.get("win_prob_est", 0.0)) * 100.0
    win_label = "本轮胜率" if state.phase == "playing" else "下轮模拟胜率"
    v_line = Text()
    v_line.append(
        f"AI 评估({advice['model_tag']}): "
        f"{win_label} {win_pct:.0f}%  |  "
        f"局势价值 V={advice['v_return']:.1f}  |  "
        f"预测高分 {int(advice['v_exp_max_score']):,}  |  "
        f"搜索 {advice['sims_done']} 次 ({advice['elapsed_ms']:.0f}ms)",
        style="cyan",
    )
    body_lines.append(v_line)

    # Assemble panel + top alternatives table
    panel_body = Text("\n").join(body_lines)
    console.print(Panel(panel_body, title=header, border_style="bright_green" if state.phase == "playing" else "yellow"))

    top_acts: list[dict[str, Any]] = advice.get("top_actions", [])
    if len(top_acts) > 1:
        tbl = Table(show_header=True, header_style="bold dim", box=None, pad_edge=False, expand=False)
        tbl.add_column("#", width=3, style="dim")
        tbl.add_column("备选方案", max_width=34)
        tbl.add_column("说明", max_width=26)
        tbl.add_column("评分", justify="right", width=13, style="dim")
        for rank_i, act in enumerate(top_acts[:4], start=1):
            t_str, d_str = _describe_action_plain(state, act)
            metric = (
                f"v={act['visits']} Q={act['mean_q']:.2f}"
                if state.phase == "playing"
                else f"V={act['mean_q']:.1f}"
            )
            style = "bold green" if rank_i == 1 else "white"
            tbl.add_row(f"#{rank_i}", Text(t_str, style=style), d_str, metric)
        console.print(tbl)


def _detect_wsl_ips() -> list[str]:
    """Detect local non-loopback IPv4 addresses, prioritizing real LAN subnets over TUN/virtual interfaces."""
    candidates: list[str] = []
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=2.0).strip()
        candidates.extend(tok for tok in out.split() if "." in tok)
    except (OSError, subprocess.SubprocessError):
        pass
    if not candidates:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            candidates.append(ip)
        except OSError:
            pass

    tun_net = ipaddress.IPv4Network("198.18.0.0/15")  # Clash/Mihomo fake-ip TUN
    wsl_lo_net = ipaddress.IPv4Network("10.255.255.0/24")  # WSL2 mirrored DNS loopback
    lan_192 = ipaddress.IPv4Network("192.168.0.0/16")
    lan_10 = ipaddress.IPv4Network("10.0.0.0/8")
    lan_172 = ipaddress.IPv4Network("172.16.0.0/12")

    real: list[tuple[int, str]] = []
    fallback: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        if raw in seen:
            continue
        seen.add(raw)
        try:
            addr = ipaddress.IPv4Address(raw)
        except ipaddress.AddressValueError:
            continue
        if addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified:
            continue
        if addr in tun_net or addr in wsl_lo_net:
            fallback.append(raw)
        elif addr in lan_192:
            real.append((0, raw))
        elif addr in lan_10:
            real.append((1, raw))
        elif addr in lan_172:
            real.append((2, raw))
        else:
            real.append((3, raw))

    if real:
        real.sort(key=lambda item: item[0])
        return [ip for _, ip in real]
    return fallback


def run_live_assistant(source: str, cfg: AdvisorConfig) -> int:
    """Main real-time loop: read video/OBS stream -> parse -> track -> advise -> print to console."""
    console = Console()
    live_mode = is_live_url(source)
    wsl_ips = _detect_wsl_ips()
    ip_hint = wsl_ips[0] if wsl_ips else "<WSL_IP>"

    # Show startup info BEFORE loading weights so the user gets immediate feedback
    if live_mode:
        port_hint = "12345"
        if ":" in source.rsplit("/", 1)[-1]:
            maybe_port = source.rsplit(":", 1)[-1].split("?", 1)[0]
            if maybe_port.isdigit():
                port_hint = maybe_port
        obs_url = (
            f"srt://{ip_hint}:{port_hint}"
            if source.lower().startswith("srt://")
            else f"udp://{ip_hint}:{port_hint}?pkt_size=1316"
        )
        banner_extra = (
            f"本机 WSL IP: [bold green]{ip_hint}[/bold green] (若 WSL2 为镜像网络也可用 127.0.0.1)\n"
            f"[dim]OBS 推流配置: 设置 -> 输出(高级) -> 录像 -> 类型选「自定义输出(FFmpeg)」\n"
            f"  输出到URL: [bold white]{obs_url}[/bold white]  |  容器格式: mpegts[/dim]"
        )
    else:
        banner_extra = "[dim]正在解析本地视频并输出每一步 AI 决策建议... (Ctrl+C 随时退出)[/dim]"

    console.print(
        Panel(
            Text.from_markup(
                f"[bold cyan]《红藤秘弈》实时 AI 决策助手已启动[/bold cyan]\n"
                f"输入源: [bold yellow]{source}[/bold yellow] ({'实时推流模式' if live_mode else '本地视频回放模式'})\n"
                f"采样率: {cfg.fps:.1f} FPS | 搜索预算: {cfg.budget_ms} ms/步 | 设备: {'CUDA GPU' if torch.cuda.is_available() else 'CPU'}\n"
                + banner_extra
            ),
            border_style="cyan",
        )
    )

    console.print("[dim]正在加载视觉模板与神经网络模型...[/dim]", end="\r")
    vision = VisionParser(assets_dir=cfg.assets_dir)
    tracker = LiveStateTracker(
        char_override=cfg.char_override,
        tier_override=cfg.tier_override,
        stability_frames=cfg.stability_frames,
    )
    advisor = LiveAIAdvisor(cfg, console=console)
    console.print("[green]✓ 模型与模板加载完成，正在监听视频流...[/green]" + " " * 20)

    advice_count = 0
    was_connected = False
    stall_warned = False
    last_scene: str | None = None
    last_heartbeat_print = 0.0
    last_err_printed = ""

    try:
        with FrameStream(source, fps=cfg.fps, realtime_file=cfg.realtime_file) as stream:
            for item in stream.events(heartbeat_sec=1.0):
                st_net = stream.status()

                # Surface any new FFmpeg error/warning line immediately
                if st_net.last_error and st_net.last_error != last_err_printed:
                    last_err_printed = st_net.last_error
                    console.print(f"[yellow][FFmpeg] {st_net.last_error}[/yellow]")

                if item is None:
                    if st_net.eof:
                        if not was_connected:
                            console.print(
                                f"[bold red]✗ FFmpeg 监听提前退出 (code={st_net.exit_code})，未能收到画面。[/bold red]"
                            )
                        else:
                            console.print(
                                f"[yellow]ℹ 视频流已结束 (共接收 {st_net.frames_received} 帧)。[/yellow]"
                            )
                        break

                    if not was_connected:
                        console.print(
                            f"[yellow]⏳ 等待 OBS 推流连入 {source} ... "
                            f"(已等待 {int(st_net.elapsed_sec)}s | 目标地址 {ip_hint})[/yellow]",
                            end="\r",
                        )
                    elif (
                        st_net.seconds_since_last_frame is not None
                        and st_net.seconds_since_last_frame >= 5.0
                        and not stall_warned
                    ):
                        stall_warned = True
                        console.print(
                            f"\n[bold yellow]⚠ 已 {st_net.seconds_since_last_frame:.0f}s 未收到新帧"
                            f"（OBS 可能已暂停或断连，正在等待恢复...）[/bold yellow]"
                        )
                    continue

                frame_idx, ts, frame = item

                if live_mode and not was_connected:
                    was_connected = True
                    console.print(
                        f"\n[bold bright_green]✓ 已成功连接 OBS 视频流！[/bold bright_green]"
                        f"[green] (首帧到达，耗时 {st_net.elapsed_sec:.1f}s，分辨率 1920×1080)[/green]"
                    )
                elif live_mode and stall_warned:
                    stall_warned = False
                    console.print("[bold green]✓ OBS 视频流已恢复接收。[/bold green]")

                obs = vision.parse(frame, frame_idx=frame_idx, timestamp_sec=ts)

                # Print concise scene transitions & periodic live heartbeats so user always sees what AI sees
                if live_mode:
                    now_m = time.monotonic()
                    scene_changed = obs.scene.value != last_scene
                    if scene_changed or (now_m - last_heartbeat_print >= 8.0):
                        last_scene = obs.scene.value
                        last_heartbeat_print = now_m
                        detail = ""
                        if obs.scene.value == "playing":
                            detail = (
                                f" | R{obs.round_num or '?'} 比分 {obs.total_score}/{obs.target_score} "
                                f"手牌识别 {len(obs.hand_cards)}/{obs.hand_count_ui or '?'}张 "
                                f"出:{obs.hands_remaining} 弃:{obs.discards_remaining}"
                            )
                        elif obs.scene.value == "shop":
                            detail = f" | 线索:${obs.money} 刷新费:${obs.refresh_cost}"
                        console.print(
                            f"[dim][LIVE {st_net.measured_fps:.1f}fps | 帧#{st_net.frames_received}] "
                            f"当前画面: {obs.scene.value}{detail}[/dim]"
                        )

                should_advise, st = tracker.update(obs)
                if should_advise:
                    advice = advisor.advise(st)
                    render_advice_console(console, st, advice, ts)
                    advice_count += 1
    except KeyboardInterrupt:
        console.print("\n[yellow]已停止实时监听。[/yellow]")

    console.print(f"[dim]共输出 {advice_count} 次实时决策建议。[/dim]")
    return advice_count


def parse_char_arg(val: str | None) -> int | None:
    if val is None:
        return None
    low = val.strip().lower()
    if low in CHAR_NAME_TO_IDX:
        return CHAR_NAME_TO_IDX[low]
    if val.strip() in CHAR_NAME_TO_IDX:
        return CHAR_NAME_TO_IDX[val.strip()]
    if low.isdigit() and 0 <= int(low) <= 5:
        return int(low)
    raise ValueError(f"Unknown character: {val}. Valid: RedRose/Alf/Lorin/Bentham/Argos/Gratia")
