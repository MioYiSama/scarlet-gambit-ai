"""Seed reverse-engineer wrapper combining friendly card parsing, VisionParser OCR, and Rust LCG cracking."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.live.catalog import (
    CHARACTERS,
    RANK_STR_TO_ID,
    format_card_short,
)
from scarlet_gambit_ai.live.vision import SceneType, VisionParser

# Flexible suit aliases (symbols, Chinese, English, single-letter poker codes)
_SUIT_PREFIXES: tuple[tuple[str, int], ...] = (
    # Longest prefixes first so 'snowflake' matches before 's', 'rose' before 'r', etc.
    ("snowflake", 3),
    ("diamonds", 3),
    ("diamond", 3),
    ("feather", 2),
    ("hearts", 1),
    ("heart", 1),
    ("clubs", 2),
    ("club", 2),
    ("spades", 4),
    ("spade", 4),
    ("rose", 1),
    ("moon", 4),
    ("蔷薇", 1),
    ("玫瑰", 1),
    ("红桃", 1),
    ("羽毛", 2),
    ("梅花", 2),
    ("草花", 2),
    ("雪花", 3),
    ("方片", 3),
    ("方块", 3),
    ("月牙", 4),
    ("月亮", 4),
    ("黑桃", 4),
    ("♥", 1),
    ("❤", 1),
    ("♡", 1),
    ("♣", 2),
    ("♧", 2),
    ("♦", 3),
    ("♢", 3),
    ("♠", 4),
    ("♤", 4),
    ("r", 1),
    ("h", 1),
    ("f", 2),
    ("c", 2),
    ("d", 3),
    ("s", 4),
    ("m", 4),
)

_RANK_ALIASES: dict[str, int] = {
    **RANK_STR_TO_ID,
    "1": 1,
    "11": 11,
    "12": 12,
    "13": 13,
    "T": 10,
}


def parse_card_token(token: str) -> tuple[int, int]:
    """Parse a single card token like '♥K', '蔷薇10', 'RoseA', 'SA', 'K♠' into (suit_id, rank_id)."""
    raw = token.strip()
    if not raw:
        raise ValueError("Empty card token")

    low = raw.lower()
    # Try suit prefix first
    for pref, suit_id in _SUIT_PREFIXES:
        if low.startswith(pref):
            rest = raw[len(pref) :].strip().upper()
            if rest in _RANK_ALIASES:
                return (suit_id, _RANK_ALIASES[rest])

    # Try suit suffix (e.g. 'K♠', '10d', 'A红桃')
    for pref, suit_id in _SUIT_PREFIXES:
        if low.endswith(pref):
            rest = raw[: len(raw) - len(pref)].strip().upper()
            if rest in _RANK_ALIASES:
                return (suit_id, _RANK_ALIASES[rest])

    raise ValueError(
        f"Cannot parse card '{token}'. Examples: ♥K, ♠A, ♦9, ♣7, 蔷薇K, 羽毛7, 雪花10, 月牙2, HK, SA, D9, C7"
    )


def parse_cards_text(text: str) -> list[tuple[int, int]]:
    """Parse whitespace/comma/semicolon-separated card tokens."""
    tokens = [t for t in re.split(r"[\s,，;；/]+", text.strip()) if t]
    return [parse_card_token(t) for t in tokens]


def parse_suit_order(text: str | None) -> list[int] | None:
    """Parse '1,2,3,4' or '4,1,3,2' into a 4-element permutation list."""
    if not text:
        return None
    parts = [p.strip() for p in re.split(r"[\s,，]+", text.strip()) if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"suit_order must have 4 numbers (1..4), got: {text}")
    vals = [int(p) for p in parts]
    if sorted(vals) != [1, 2, 3, 4]:
        raise ValueError(f"suit_order must be a permutation of 1,2,3,4, got: {vals}")
    return vals


def parse_hand_from_image(
    image_path: str | Path,
    assets_dir: str | Path = "assets",
) -> tuple[list[tuple[int, int]], int | None, int | None]:
    """Use the existing VisionParser to extract hand cards, character hint, and round number from a screenshot."""
    im = Image.open(image_path).convert("RGB")
    if im.size != (1920, 1080):
        im = im.resize((1920, 1080), Image.Resampling.BILINEAR)
    frame = np.asarray(im)
    parser = VisionParser(assets_dir)
    obs = parser.parse(frame, frame_idx=0, timestamp_sec=0.0)
    if obs.scene != SceneType.PLAYING:
        raise ValueError(
            f"Image '{image_path}' was classified as '{obs.scene}', not a PLAYING frame."
        )
    cards = [(c.suit, c.rank) for c in obs.hand_cards]
    if not cards:
        raise ValueError(f"No hand cards detected in '{image_path}'.")
    return cards, obs.character_hint, obs.round_num


def format_cards_line(cards: list[tuple[int, int]], sep: str = " ") -> str:
    return sep.join(format_card_short(s, r) for s, r in cards)


def crack_seed(
    known_hand: list[tuple[int, int]],
    *,
    character: int = 0,
    hand_size: int | None = None,
    extra_draws: list[list[tuple[int, int]]] | None = None,
    round_num: int = 1,
    max_results: int = 20,
    predict_extra_rounds: int = 3,
    preset: str = "live",
    suit_order: list[int] | None = None,
    rank_order: str | None = None,
    suit_outer: bool | None = None,
    rng_mode: str | None = None,
    shuffle_dir: str | None = None,
    draw_from_back: bool | None = None,
    shuffle_count: int | None = None,
) -> dict[str, Any]:
    """Run the parallel Rust seed reverse-engineer (default preset='live' verified on real Lua + video.mp4)."""
    return _core.crack_seed(
        known_hand,
        character=character,
        hand_size=hand_size,
        extra_draws=extra_draws,
        round_num=round_num,
        max_results=max_results,
        predict_extra_rounds=predict_extra_rounds,
        preset=preset,
        suit_order=suit_order,
        rank_order=rank_order,
        suit_outer=suit_outer,
        rng_mode=rng_mode,
        shuffle_dir=shuffle_dir,
        draw_from_back=draw_from_back,
        shuffle_count=shuffle_count,
    )


def predict_seed_rounds(
    base_seed: int,
    *,
    character: int = 0,
    start_round: int = 1,
    num_rounds: int = 5,
    preset: str = "live",
    suit_order: list[int] | None = None,
    rank_order: str | None = None,
    suit_outer: bool | None = None,
    rng_mode: str | None = None,
    shuffle_dir: str | None = None,
    draw_from_back: bool | None = None,
    shuffle_count: int | None = None,
) -> list[dict[str, Any]]:
    """Predict full opening hands and remaining draw queues for a known base seed."""
    return _core.predict_seed_rounds(
        base_seed,
        character=character,
        start_round=start_round,
        num_rounds=num_rounds,
        preset=preset,
        suit_order=suit_order,
        rank_order=rank_order,
        suit_outer=suit_outer,
        rng_mode=rng_mode,
        shuffle_dir=shuffle_dir,
        draw_from_back=draw_from_back,
        shuffle_count=shuffle_count,
    )


def print_crack_result(
    res: dict[str, Any],
    character: int,
    round_num: int,
    known_hand: list[tuple[int, int]],
    preset: str = "live",
    console: Console | None = None,
) -> None:
    """Pretty-print seed cracking results and predicted future cards using Rich."""
    console = console or Console()
    char_name = CHARACTERS[character].zh_name
    matches: list[dict[str, Any]] = res["matches"]
    elapsed_ms = float(res["elapsed_ms"])
    searched = int(res["searched_space"])
    truncated = bool(res["truncated"])
    sc_list = res.get("shuffle_counts", [])

    header = (
        f"角色: [bold]{char_name}[/bold] | 回合: [bold]R{round_num}[/bold] | "
        f"预设: [bold]{preset}[/bold] (洗牌次数={sc_list}) | "
        f"输入起手牌 ({res['known_cards']}/{res['hand_size']}): {format_cards_line(known_hand)}\n"
        f"额外抽牌批次: {res['extra_draw_batches']} | 搜索空间: {searched:,} | "
        f"耗时: [bold cyan]{elapsed_ms:.1f} ms[/bold cyan] | "
        f"命中: [bold green]{len(matches)}[/bold green]{' (已截断)' if truncated else ''}"
    )
    console.print(Panel(header, title="Scarlet Gambit 种子逆推器", border_style="magenta"))

    if not matches:
        console.print(
            "[yellow]未在当前洗牌配置下找到匹配种子。[/yellow]\n"
            "提示：可尝试 `--preset live-auto` 同时扫描 1×/2×/3× 洗牌，"
            "或检查牌面与角色（劳伦40张/尔阁10张手牌）。"
        )
        return

    if len(matches) > 1:
        console.print(
            f"[yellow]共找到 {len(matches)} 个候选种子"
            f"{'（已达上限，可能还有更多）' if truncated else ''}。[/yellow] "
            "补充 1 批出牌/弃牌后的新抽牌 (`--draw \"...\"`) 即可唯一锁定。"
        )

    for idx, m in enumerate(matches, 1):
        seed_label = f"BaseSeed = {m['base_seed']}"
        if m.get("alt_u32_seed") is not None:
            seed_label += f" (等价 uint32: {m['alt_u32_seed']})"
        sc = m.get("shuffle_count", 1)
        tbl = Table(
            title=f"候选 #{idx}: {seed_label}  |  RoundSeed = {m['round_seed']}  |  {sc}× 洗牌",
            show_header=True,
        )
        tbl.add_column("项目", style="bold cyan", width=18)
        tbl.add_column("牌序（按真实抽牌顺序从左到右）")

        draw_order = m["draw_order"]
        if draw_order:
            chunks = [
                f"{i + 1}:{format_card_short(s, r)}" for i, (s, r) in enumerate(draw_order)
            ]
            tbl.add_row(f"R{round_num} 后续抽牌 ({len(draw_order)})", "  ".join(chunks))
        else:
            tbl.add_row(f"R{round_num} 后续抽牌", "牌库已抽空")

        for nr in m.get("next_rounds", []):
            r_num = nr["round_num"]
            opening = format_cards_line(nr["opening_hand"])
            rem = format_cards_line(nr["draw_order"][:12])
            extra_note = f" ...(+{len(nr['draw_order']) - 12})" if len(nr["draw_order"]) > 12 else ""
            tbl.add_row(f"R{r_num} 预测起手*", opening)
            tbl.add_row(f"R{r_num} 前12抽*", f"{rem}{extra_note}")

        console.print(tbl)
    if matches and matches[0].get("next_rounds"):
        console.print(
            "[dim]* R1 剩余牌序为 100% 精确结果；R2+ 起手受上一回合 ReturnCards() 回收顺序影响，需按实际出/弃牌序列重排。[/dim]"
        )


def print_predictions(
    base_seed: int,
    character: int,
    preds: list[dict[str, Any]],
    console: Console | None = None,
) -> None:
    """Pretty-print full predicted rounds for a known BaseSeed."""
    console = console or Console()
    char_name = CHARACTERS[character].zh_name
    tbl = Table(title=f"种子 {base_seed} 牌序预测 ({char_name})", show_header=True)
    tbl.add_column("回合", style="bold cyan", width=8)
    tbl.add_column("起手手牌（排序后）", width=34)
    tbl.add_column("后续牌库抽牌顺序")

    for rp in preds:
        r_num = rp["round_num"]
        opening = format_cards_line(rp["opening_hand"])
        rem = " ".join(f"{i + 1}:{format_card_short(s, r)}" for i, (s, r) in enumerate(rp["draw_order"]))
        tbl.add_row(f"R{r_num}", opening, rem)
    console.print(tbl)
