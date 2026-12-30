"""Fast offline template-matching + game-font digit OCR vision parser for 1920x1080 frames."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
from PIL import Image

from scarlet_gambit_ai.live.catalog import (
    AVATAR_CODE_TO_CHAR,
    INFORMANT_BY_KEY,
    PLANET_KEY_TO_HAND_IDX,
    RANK_STR_TO_ID,
    SUIT_KEY_TO_ID,
    WAX_SEAL_BY_KEY,
)


class SceneType(StrEnum):
    PLAYING = "playing"
    SHOP = "shop"
    ROUND_INTRO = "round_intro"
    ROUND_WIN = "round_win"
    DIFFICULTY_SELECT = "difficulty_select"
    LAGER_ANIM = "lager_anim"
    OTHER = "other"


@dataclass
class DetectedCard:
    suit: int  # 1=Rose, 2=Feather, 3=Snowflake, 4=Moon
    rank: int  # 1=A, 2..10, 11=J, 12=Q, 13=K
    x: int
    y: int
    w: int = 114
    h: int = 172
    selected: bool = False
    insignia: int = 0
    edition: int = 0
    confidence: float = 1.0


@dataclass
class DetectedShopSlot:
    slot_idx: int
    kind: str  # "empty", "informant", "lager", "wax"
    item_id: int = 0  # informant 1..72, lager hand_idx 0..8, wax 1..18
    edition: int = 0
    is_fate: bool = False
    price: int = 0
    confidence: float = 0.0


@dataclass
class FrameObservation:
    scene: SceneType
    frame_idx: int
    timestamp_sec: float
    character_hint: int | None = None
    round_num: int | None = None
    regular_rounds: int | None = None
    total_score: int | None = None
    target_score: int | None = None
    money: int | None = None
    hands_remaining: int | None = None
    discards_remaining: int | None = None
    hand_count_ui: int | None = None
    hand_limit_ui: int | None = None
    deck_remaining_ui: int | None = None
    deck_total_ui: int | None = None
    joker_count_ui: int | None = None
    joker_limit_ui: int | None = None
    wax_count_ui: int | None = None
    refresh_cost: int | None = None
    hand_cards: list[DetectedCard] = field(default_factory=list)
    shop_slots: list[DetectedShopSlot] = field(default_factory=list)
    held_wax_ids: list[int] = field(default_factory=list)
    held_joker_ids_vis: list[int] = field(default_factory=list)


def _norm_vec(arr: np.ndarray) -> np.ndarray:
    v = arr.astype(np.float32).reshape(-1)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / (n + 1e-8)


def _parse_int(s: str) -> int | None:
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _parse_pair(s: str) -> tuple[int | None, int | None]:
    if "/" in s:
        parts = s.split("/", 1)
        return _parse_int(parts[0]), _parse_int(parts[1])
    return None, None


class DigitOCR:
    """Zero-dependency game-font digit OCR (0-9 and '/') calibrated from Scarlet Gambit UI."""

    def __init__(self, npz_path: str | Path | None = None) -> None:
        if npz_path is None:
            npz_path = Path(__file__).with_name("digit_templates.npz")
        data = np.load(npz_path)
        self.chars: list[str] = [str(c) for c in data["chars"]]
        tpls = data["templates"].astype(np.float32)  # (11, 28, 20)
        vecs = tpls.reshape(len(self.chars), -1)
        vecs = vecs - vecs.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        self.tpl_vecs: np.ndarray = vecs / norms

    @staticmethod
    def _extract_blobs(
        roi_rgb: np.ndarray,
        min_h: int = 10,
        min_w: int = 2,
        thresh_rel: float = 0.38,
    ) -> list[tuple[int, int, int, int, np.ndarray]]:
        # Use HSV Value = max(R, G, B) so white, dimmed gray, gold, AND red (unaffordable) text pop cleanly.
        val = roi_rgb.max(axis=2).astype(np.float32)
        bg = float(np.percentile(val, 25))
        hi = float(np.percentile(val, 99.5))
        if hi - bg < 22.0:
            return []
        norm = np.clip((val - bg) / (hi - bg), 0.0, 1.0)
        mask = norm > thresh_rel
        # Suppress stray top/bottom border rows that span almost the entire ROI width
        row_fill = mask.mean(axis=1)
        mask[row_fill > 0.72, :] = False

        col_cnt = mask.sum(axis=0)
        col_has = col_cnt >= 2
        spans: list[tuple[int, int]] = []
        in_s = False
        x0 = 0
        for x, has in enumerate(col_has):
            if has and not in_s:
                x0 = x
                in_s = True
            elif not has and in_s:
                if x - x0 >= min_w:
                    spans.append((x0, x))
                in_s = False
        if in_s and len(col_has) - x0 >= min_w:
            spans.append((x0, len(col_has)))

        # Merge split '0' fragments (two <=5px halves separated by 1px)
        merged: list[tuple[int, int]] = []
        for sp in spans:
            if (
                merged
                and sp[0] - merged[-1][1] <= 1
                and (merged[-1][1] - merged[-1][0]) <= 5
                and (sp[1] - sp[0]) <= 5
                and (sp[1] - merged[-1][0]) <= 12
            ):
                merged[-1] = (merged[-1][0], sp[1])
            else:
                merged.append(sp)

        glyphs: list[tuple[int, int, int, int, np.ndarray]] = []
        for sx0, sx1 in merged:
            sub = mask[:, sx0:sx1]
            ys = np.where(sub.any(axis=1))[0]
            if len(ys) == 0:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            h, w = y1 - y0, sx1 - sx0
            if h < min_h:
                continue
            if w > 1.25 * h:
                col_sum = norm[y0:y1, sx0:sx1].sum(axis=0)
                mid_lo, mid_hi = w // 3, (2 * w) // 3
                split_x = sx0 + mid_lo + int(np.argmin(col_sum[mid_lo:mid_hi]))
                for ax0, ax1 in ((sx0, split_x), (split_x, sx1)):
                    if ax1 - ax0 >= min_w:
                        sub2 = mask[:, ax0:ax1]
                        ys2 = np.where(sub2.any(axis=1))[0]
                        if len(ys2) and int(ys2.max()) - int(ys2.min()) + 1 >= min_h:
                            ay0, ay1 = int(ys2.min()), int(ys2.max()) + 1
                            glyphs.append((ax0, ay0, ax1, ay1, norm[ay0:ay1, ax0:ax1]))
            else:
                glyphs.append((sx0, y0, sx1, y1, norm[y0:y1, sx0:sx1]))
        return glyphs

    @staticmethod
    def _norm_glyph(patch: np.ndarray, out_w: int = 20, out_h: int = 28) -> np.ndarray:
        h, w = patch.shape
        scale = min((out_w - 2) / max(w, 1), (out_h - 2) / max(h, 1))
        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))
        im = Image.fromarray((np.clip(patch, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
            (nw, nh), Image.Resampling.BILINEAR
        )
        canvas = np.zeros((out_h, out_w), dtype=np.float32)
        ox = (out_w - nw) // 2
        oy = (out_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = np.asarray(im, dtype=np.float32) / 255.0
        return canvas

    def read(self, roi_rgb: np.ndarray, min_score: float = 0.56) -> str:
        blobs = self._extract_blobs(roi_rgb)
        out: list[str] = []
        for b in blobs:
            g = self._norm_glyph(b[4]).reshape(-1)
            g = g - g.mean()
            n = float(np.linalg.norm(g))
            if n < 1e-4:
                continue
            sc = self.tpl_vecs @ (g / n)
            bi = int(np.argmax(sc))
            if float(sc[bi]) >= min_score:
                out.append(self.chars[bi])
        return "".join(out)


class VisionParser:
    """Parses normalized 1920x1080 Scarlet Gambit frames into structured `FrameObservation`."""

    RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
    SUITS = ("Rose", "Feather", "Snowflake", "Moon")

    # Shop 2x2 slot top-left card artwork coordinates (w=126, h=190)
    SHOP_CARD_XY = ((454, 288), (994, 288), (454, 510), (994, 510))
    SHOP_CARD_W = 126
    SHOP_CARD_H = 190
    SHOP_PAD_X = 10
    SHOP_PAD_Y = 12

    # Price number boxes inside each shop slot's "X | 购买" button
    SHOP_PRICE_ROIS = (
        (465, 486, 822, 850),
        (465, 486, 1362, 1390),
        (687, 708, 822, 850),
        (687, 708, 1362, 1390),
    )

    def __init__(self, assets_dir: str | Path = "assets") -> None:
        self.assets_dir = Path(assets_dir)
        self.ocr = DigitOCR()
        self._load_poker_templates()
        self._load_shop_templates()
        self._load_avatar_templates()

    def _load_card_rgb(self, suit: str, rank: str, cw: int, ch: int) -> np.ndarray:
        path = self.assets_dir / "poker" / f"T_Poker_{suit}_{rank}.png"
        im = Image.open(path).convert("RGBA").resize((cw, ch), Image.Resampling.BILINEAR)
        bg = Image.new("RGBA", (cw, ch), (255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(bg, im).convert("RGB"))

    def _build_card_scale(
        self, cw: int, ch: int, rk_box: tuple[int, int, int, int], body_box: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        ry1, ry2, rx1, rx2 = rk_box
        by1, by2, bx1, bx2 = body_box
        rank_vecs: list[np.ndarray] = []
        suit_by_rank: dict[str, np.ndarray] = {}
        for r in self.RANKS:
            imgs = [self._load_card_rgb(s, r, cw, ch) for s in self.SUITS]
            avg_gray = np.mean([im[ry1:ry2, rx1:rx2].mean(axis=2) for im in imgs], axis=0)
            rank_vecs.append(_norm_vec(avg_gray))
            s_vecs = []
            for im in imgs:
                ink = np.clip(245.0 - im[by1:by2, bx1:bx2].astype(np.float32), 0.0, 255.0).reshape(-1)
                ink /= float(np.linalg.norm(ink)) + 1e-8
                s_vecs.append(ink)
            suit_by_rank[r] = np.stack(s_vecs, axis=0)
        return np.stack(rank_vecs, axis=0), suit_by_rank

    def _load_poker_templates(self) -> None:
        # Unselected card (114x172, y0=806) and Selected raised card (130x196, y0=740)
        self.rk_box_normal = (6, 42, 3, 38)
        self.body_box_normal = (40, 148, 4, 74)
        self.rank_mat_normal, self.suit_by_rank_normal = self._build_card_scale(
            114, 172, self.rk_box_normal, self.body_box_normal
        )

        self.rk_box_sel = (7, 48, 3, 43)
        self.body_box_sel = (46, 168, 4, 84)
        self.rank_mat_sel, self.suit_by_rank_sel = self._build_card_scale(
            130, 196, self.rk_box_sel, self.body_box_sel
        )

    def _load_shop_templates(self) -> None:
        w, h = self.SHOP_CARD_W, self.SHOP_CARD_H
        px, py = self.SHOP_PAD_X, self.SHOP_PAD_Y

        # 1. Planets (9 Lagers) & Tarots (18 Wax Seals) inner crop
        self.pt_meta: list[tuple[str, int]] = []
        pt_vecs: list[np.ndarray] = []
        for p in sorted(glob.glob(str(self.assets_dir / "planets" / "T_PlanetCards_*.png"))):
            key = os.path.basename(p)[len("T_PlanetCards_") : -4]
            if key not in PLANET_KEY_TO_HAND_IDX:
                continue
            im = Image.open(p).convert("RGBA").resize((w, h), Image.Resampling.BILINEAR)
            bg = Image.new("RGBA", (w, h), (28, 22, 24, 255))
            rgb = np.asarray(Image.alpha_composite(bg, im).convert("RGB"))[py : h - py, px : w - px]
            self.pt_meta.append(("lager", PLANET_KEY_TO_HAND_IDX[key]))
            pt_vecs.append(_norm_vec(rgb))

        self.wax_held_ids: list[int] = []
        wax_held_vecs: list[np.ndarray] = []
        for p in sorted(glob.glob(str(self.assets_dir / "tarots" / "T_TarotCards_*.png"))):
            key = os.path.basename(p)[len("T_TarotCards_") : -4]
            if key not in WAX_SEAL_BY_KEY:
                continue
            wid = WAX_SEAL_BY_KEY[key].id
            raw = Image.open(p).convert("RGBA")
            # Shop size
            im = raw.resize((w, h), Image.Resampling.BILINEAR)
            bg = Image.new("RGBA", (w, h), (28, 22, 24, 255))
            rgb = np.asarray(Image.alpha_composite(bg, im).convert("RGB"))[py : h - py, px : w - px]
            self.pt_meta.append(("wax", wid))
            pt_vecs.append(_norm_vec(rgb))
            # Held wax seal size (74x113 inner [4:-4, 4:-4])
            im_h = raw.resize((74, 113), Image.Resampling.BILINEAR)
            bg_h = Image.new("RGBA", (74, 113), (28, 22, 24, 255))
            rgb_h = np.asarray(Image.alpha_composite(bg_h, im_h).convert("RGB"))[4:-4, 4:-4]
            self.wax_held_ids.append(wid)
            wax_held_vecs.append(_norm_vec(rgb_h))

        self.pt_mat = np.stack(pt_vecs, axis=0)
        self.wax_held_mat = np.stack(wax_held_vecs, axis=0)

        # 2. All 72 Informants (pure dark bg composite 112x112 + color-preserving channel-weighted vector)
        self.joker_ids: list[int] = []
        jk_vecs: list[np.ndarray] = []
        jk_color_vecs: list[np.ndarray] = []
        for p in sorted(glob.glob(str(self.assets_dir / "jokers" / "T_JokerCards_*.png"))):
            key = os.path.basename(p)[len("T_JokerCards_") : -4]
            if key not in INFORMANT_BY_KEY:
                continue
            jid = INFORMANT_BY_KEY[key].id
            im = Image.open(p).convert("RGBA").resize((112, 112), Image.Resampling.BILINEAR)
            bg = Image.new("RGBA", (112, 112), (32, 20, 22, 255))
            rgb = np.asarray(Image.alpha_composite(bg, im).convert("RGB"), dtype=np.float32)
            self.joker_ids.append(jid)
            jk_vecs.append(_norm_vec(rgb))
            # Chroma vector (R-G, G-B, B-R) helps strongly separate identically-shaped colored Crowns!
            chroma = np.stack([rgb[:, :, 0] - rgb[:, :, 1], rgb[:, :, 1] - rgb[:, :, 2]], axis=-1)
            cn = float(np.linalg.norm(chroma)) + 1e-8
            jk_color_vecs.append(chroma.reshape(-1) / cn)
        self.jk_mat = np.stack(jk_vecs, axis=0)
        self.jk_chroma_mat = np.stack(jk_color_vecs, axis=0)

    def _load_avatar_templates(self) -> None:
        self.avatar_chars: list[int] = []
        av_vecs: list[np.ndarray] = []
        for p in sorted(
            glob.glob(str(self.assets_dir / "dungeons" / "settlement" / "T_Balatro_DifficultySelect_Role_Avatar_*.png"))
        ):
            code = os.path.basename(p).rsplit("_", 1)[1][:-4]
            if code not in AVATAR_CODE_TO_CHAR:
                continue
            im = Image.open(p).convert("RGBA")
            arr = np.asarray(im)
            ys, xs = np.where(arr[:, :, 3] > 20)
            crop = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            t = crop.resize((92, 88), Image.Resampling.BILINEAR)
            bg = Image.new("RGBA", (92, 88), (25, 25, 30, 255))
            rgb = np.asarray(Image.alpha_composite(bg, t).convert("RGB"))
            self.avatar_chars.append(AVATAR_CODE_TO_CHAR[code])
            av_vecs.append(_norm_vec(rgb))
        self.avatar_mat = np.stack(av_vecs, axis=0)

    def classify_scene(self, frame: np.ndarray) -> SceneType:
        # 1. SHOP check: bright cream "下一回合" button at bottom right + dark "更换" button at bottom left
        next_btn = frame[942:986, 1080:1330]
        ref_btn = frame[942:986, 670:850]
        if (
            float(next_btn.mean()) > 165.0
            and float(next_btn[:, :, 0].mean()) > 175.0
            and float(ref_btn.mean()) < 72.0
        ):
            return SceneType.SHOP

        # 2. PLAYING check: top blue "传闻" bar + top red "可信度" bar + bottom hand/deck area
        blue_bar = frame[132:160, 775:925].astype(np.float32)
        red_bar = frame[132:160, 995:1145].astype(np.float32)
        has_score_bars = (
            float(blue_bar[:, :, 2].mean() - blue_bar[:, :, 0].mean()) > 10.0
            and float(red_bar[:, :, 0].mean() - red_bar[:, :, 2].mean()) > 16.0
        )
        # Also verify bottom deck card-back exists (right side green deck) so round-intro banners are excluded
        deck_patch = frame[830:960, 1525:1660].astype(np.float32)
        has_deck = float(deck_patch[:, :, 1].mean()) > 65.0
        if has_score_bars and has_deck:
            return SceneType.PLAYING

        # 3. DIFFICULTY_SELECT check: bright cream "开始竞秘" button at bottom right
        start_btn = frame[925:975, 1500:1820]
        if float(start_btn.mean()) > 175.0 and float(frame[25:80, 100:260].mean()) < 75.0:
            return SceneType.DIFFICULTY_SELECT

        # 4. ROUND_WIN / ROUND_INTRO banner across y=410..670
        left_band = frame[440:620, 120:420].astype(np.float32)
        if float(left_band[:, :, 0].mean()) > 70.0 and float(frame[960:995, 880:1040].mean()) > 40.0:
            if float(left_band[:, :, 1].mean()) > 58.0:
                return SceneType.ROUND_WIN
            return SceneType.ROUND_INTRO

        return SceneType.OTHER

    def _detect_character_playing(self, frame: np.ndarray) -> int | None:
        best_char: int | None = None
        best_score = -1.0
        for rx1 in (1750, 1760, 1770):
            for ry1 in (48, 54):
                patch = frame[ry1 : ry1 + 88, rx1 : rx1 + 92]
                sc = self.avatar_mat @ _norm_vec(patch)
                bi = int(np.argmax(sc))
                if float(sc[bi]) > best_score:
                    best_score = float(sc[bi])
                    best_char = self.avatar_chars[bi]
        return best_char if best_score > 0.35 else None

    def _detect_card_insignia_and_edition(
        self, frame: np.ndarray, x0: int, y0: int, cw: int, ch: int
    ) -> tuple[int, int]:
        """Lightweight heuristic detection for Card Insignia (Lurk/Bind/Sacrifice/etc.) & Edition glow."""
        # Sample card body avoiding rank/suit center
        patch = frame[y0 + 18 : y0 + ch - 18, x0 + 6 : x0 + min(cw - 8, 72)].astype(np.float32)
        if patch.size == 0:
            return 0, 0
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        # Edition tint check on border pixels (white card background becomes tinted)
        border = frame[y0 + 6 : y0 + 20, x0 + 36 : x0 + 66].astype(np.float32)
        br, bg_c, bb = float(border[:, :, 0].mean()), float(border[:, :, 1].mean()), float(border[:, :, 2].mean())
        edition = 0
        if bb - br > 28.0 and bb > 170.0:
            edition = 1  # Fear (Foil - bluish sheen)
        elif br - bg_c > 28.0 and bb - bg_c > 20.0:
            edition = 2  # Cunning (Holographic - magenta/purple tint)
        elif (br > 170 and bg_c > 160 and bb > 160) and float(border.std()) > 42.0:
            edition = 3  # Delight (Polychrome - prismatic variance)

        # Insignia tint heuristics (e.g. Gold/Bind golden hue, Steel/Lurk teal tint)
        insignia = 0
        gold_px = ((r > 160) & (g > 130) & (b < 95) & ((r - b) > 70)).mean()
        teal_px = ((g > 110) & (b > 110) & ((g - r) > 30)).mean()
        if gold_px > 0.14:
            insignia = 6  # Bind (GoldCard)
        elif teal_px > 0.14:
            insignia = 5  # Lurk (SteelCard)
        return insignia, edition

    def _detect_hand(self, frame: np.ndarray) -> list[DetectedCard]:
        """Detect 1..12 hand cards across arbitrary spacing/counts (including after Decay destroys cards)."""
        hits: list[tuple[float, int, int, int, int, bool, int, int]] = []
        configs = (
            # Unselected cards (normal baseline y~806, allow slight vertical drift 798..814)
            (
                False,
                (798, 802, 806, 810, 814),
                114,
                172,
                self.rk_box_normal,
                self.body_box_normal,
                self.rank_mat_normal,
                self.suit_by_rank_normal,
            ),
            # Selected/raised cards (baseline y~740, allow 734..748)
            (
                True,
                (734, 738, 740, 744, 748),
                130,
                196,
                self.rk_box_sel,
                self.body_box_sel,
                self.rank_mat_sel,
                self.suit_by_rank_sel,
            ),
        )
        for is_sel, y_list, cw, ch, rk_box, body_box, rank_mat, suit_by_rank in configs:
            ry1, ry2, rx1, rx2 = rk_box
            by1, by2, bx1, bx2 = body_box
            for y0 in y_list:
                xs_cand: list[int] = []
                patches: list[np.ndarray] = []
                # Wide scan x=290..1520 handles 1..12 cards with any spacing (non-overlapping after destruction too)
                for x0 in range(290, 1520, 2):
                    p = frame[y0 + ry1 : y0 + ry2, x0 + rx1 : x0 + rx2]
                    if p.shape[0] != (ry2 - ry1) or p.shape[1] != (rx2 - rx1):
                        continue
                    if float(p.mean()) < 155.0 or int(p.min()) > 150:
                        continue
                    body = frame[y0 + by1 : y0 + by2, x0 + bx1 : x0 + bx2]
                    if float(body.mean()) < 140.0:
                        continue
                    g = p.mean(axis=2).astype(np.float32).reshape(-1)
                    g = g - g.mean()
                    nrm = float(np.linalg.norm(g))
                    if nrm < 260.0:
                        continue
                    xs_cand.append(x0)
                    patches.append(g / nrm)
                if not patches:
                    continue
                p_mat = np.stack(patches, axis=0)
                scores = p_mat @ rank_mat.T
                best_r = np.argmax(scores, axis=1)
                best_s = scores[np.arange(len(xs_cand)), best_r]
                for idx in np.where(best_s > 0.70)[0]:
                    x0 = xs_cand[int(idx)]
                    r_idx = int(best_r[int(idx)])
                    r_score = float(best_s[int(idx)])
                    body_rgb = frame[y0 + by1 : y0 + by2, x0 + bx1 : x0 + bx2].astype(np.float32)
                    ink = np.clip(245.0 - body_rgb, 0.0, 255.0).reshape(-1)
                    ink /= float(np.linalg.norm(ink)) + 1e-8
                    s_scores = suit_by_rank[self.RANKS[r_idx]] @ ink
                    s_idx = int(np.argmax(s_scores))
                    s_score = float(s_scores[s_idx])
                    total = 0.62 * r_score + 0.38 * s_score
                    if total > 0.72:
                        hits.append(
                            (
                                total,
                                x0,
                                y0,
                                cw,
                                ch,
                                is_sel,
                                SUIT_KEY_TO_ID[self.SUITS[s_idx]],
                                RANK_STR_TO_ID[self.RANKS[r_idx]],
                            )
                        )

        hits.sort(key=lambda t: t[0], reverse=True)
        kept: list[tuple[float, int, int, int, int, bool, int, int]] = []
        for h in hits:
            if all(abs(h[1] - k[1]) > 48 for k in kept):
                kept.append(h)
        kept.sort(key=lambda t: t[1])

        cards: list[DetectedCard] = []
        for conf, x0, y0, cw, ch, is_sel, suit_id, rank_id in kept:
            ins, ed = self._detect_card_insignia_and_edition(frame, x0, y0, cw, ch)
            cards.append(
                DetectedCard(
                    suit=suit_id,
                    rank=rank_id,
                    x=x0,
                    y=y0,
                    w=cw,
                    h=ch,
                    selected=is_sel,
                    insignia=ins,
                    edition=ed,
                    confidence=conf,
                )
            )
        return cards

    def _detect_held_wax_seals(self, frame: np.ndarray, is_shop: bool, expected_count: int | None) -> list[int]:
        if expected_count == 0:
            return []
        y0 = 302 if is_shop else 212
        # Candidate x positions: centered single slot (1572) or two side-by-side slots (~1524, ~1620)
        cand_xs = [1572] if expected_count == 1 else list(range(1516, 1636, 4))
        hits: list[tuple[float, int, int]] = []
        for x0 in cand_xs:
            patch = frame[y0 : y0 + 113, x0 : x0 + 74]
            if float(patch.mean()) < 45.0:
                continue
            inner = patch[4:-4, 4:-4]
            sc = self.wax_held_mat @ _norm_vec(inner)
            bi = int(np.argmax(sc))
            bs = float(sc[bi])
            if bs > 0.72:
                hits.append((bs, x0, self.wax_held_ids[bi]))
        hits.sort(reverse=True)
        kept: list[tuple[float, int, int]] = []
        for h in hits:
            if all(abs(h[1] - k[1]) > 50 for k in kept):
                kept.append(h)
        kept.sort(key=lambda t: t[1])
        if expected_count is not None and len(kept) > expected_count:
            kept = kept[:expected_count]
        return [k[2] for k in kept]

    def _detect_shop_slots(self, frame: np.ndarray) -> list[DetectedShopSlot]:
        w, h = self.SHOP_CARD_W, self.SHOP_CARD_H
        px, py = self.SHOP_PAD_X, self.SHOP_PAD_Y
        slots: list[DetectedShopSlot] = []
        for idx, (sx, sy) in enumerate(self.SHOP_CARD_XY):
            patch = frame[sy : sy + h, sx : sx + w]
            if float(patch.mean()) < 34.0:
                slots.append(DetectedShopSlot(slot_idx=idx, kind="empty", confidence=1.0))
                continue

            # 1. Score planets & tarots on inner crop
            inner = patch[py : h - py, px : w - px]
            pt_sc = self.pt_mat @ _norm_vec(inner)
            pt_best_i = int(np.argmax(pt_sc))
            pt_best_s = float(pt_sc[pt_best_i])

            # 2. Score 72 jokers on centered 112x112 with ±2px shift + chroma tie-breaker
            jk_best_per = np.full(len(self.joker_ids), -1.0, dtype=np.float32)
            for dy in (-2, 0, 2):
                for dx in (-2, 0, 2):
                    jp = frame[sy + 36 + dy : sy + 36 + dy + 112, sx + 4 + dx : sx + 4 + dx + 112].astype(np.float32)
                    s_rgb = self.jk_mat @ _norm_vec(jp)
                    chroma = np.stack([jp[:, :, 0] - jp[:, :, 1], jp[:, :, 1] - jp[:, :, 2]], axis=-1)
                    cn = float(np.linalg.norm(chroma)) + 1e-8
                    s_chr = self.jk_chroma_mat @ (chroma.reshape(-1) / cn)
                    comb = 0.80 * s_rgb + 0.20 * s_chr
                    jk_best_per = np.maximum(jk_best_per, comb)
            jk_best_i = int(np.argmax(jk_best_per))
            jk_best_s = float(jk_best_per[jk_best_i])

            # Price OCR
            py1, py2, px1, px2 = self.SHOP_PRICE_ROIS[idx]
            price_val = _parse_int(self.ocr.read(frame[py1:py2, px1:px2])) or 0

            # Decide category: planets/tarots have bright cream/red frames so pt_best_s > 0.72 cleanly separates them
            if pt_best_s >= 0.68 and pt_best_s >= jk_best_s - 0.03:
                kind, item_id = self.pt_meta[pt_best_i]
                from scarlet_gambit_ai.live.catalog import WAX_SEAL_BY_ID

                exact_price = 3 if kind == "lager" else WAX_SEAL_BY_ID[item_id].buy
                slots.append(
                    DetectedShopSlot(
                        slot_idx=idx,
                        kind=kind,
                        item_id=item_id,
                        price=exact_price,
                        confidence=pt_best_s,
                    )
                )
            else:
                jid = self.joker_ids[jk_best_i]
                # Fate detection: "宿命：无法卖出或摧毁" is magenta-red (B > G + 8), unlike orange keywords (B < G)
                desc_roi = frame[sy + 92 : sy + 138, sx + 140 : sx + 325].astype(np.int32)
                r_ch, g_ch, b_ch = desc_roi[:, :, 0], desc_roi[:, :, 1], desc_roi[:, :, 2]
                fate_mask = (r_ch > 85) & ((r_ch - g_ch) > 35) & ((b_ch - g_ch) > 8)
                is_fate = int(fate_mask.sum()) >= 35

                # Infer Edition from price delta vs base_buy
                from scarlet_gambit_ai.live.catalog import INFORMANT_BY_ID

                base_buy = INFORMANT_BY_ID[jid].base_buy
                delta = price_val - base_buy if price_val >= base_buy else 0
                edition = 0
                if delta == 2:
                    edition = 1  # Fear
                elif delta == 3:
                    edition = 2  # Cunning
                elif delta >= 5:
                    # Distinguish Fervour (Negative - inverted dark cyan/greenish) vs Delight (Polychrome)
                    jp_mean = float(patch.mean())
                    edition = 4 if jp_mean < 62.0 else 3

                slots.append(
                    DetectedShopSlot(
                        slot_idx=idx,
                        kind="informant",
                        item_id=jid,
                        edition=edition,
                        is_fate=is_fate,
                        price=price_val if price_val > 0 else base_buy,
                        confidence=jk_best_s,
                    )
                )
        return slots

    def parse(self, frame: np.ndarray, frame_idx: int = 0, timestamp_sec: float = 0.0) -> FrameObservation:
        scene = self.classify_scene(frame)
        obs = FrameObservation(scene=scene, frame_idx=frame_idx, timestamp_sec=timestamp_sec)

        if scene == SceneType.PLAYING:
            obs.character_hint = self._detect_character_playing(frame)
            obs.money = _parse_int(self.ocr.read(frame[44:82, 375:445]))
            obs.round_num, obs.regular_rounds = _parse_pair(self.ocr.read(frame[72:102, 1680:1748]))
            obs.total_score = _parse_int(self.ocr.read(frame[144:174, 1580:1668]))
            obs.target_score = _parse_int(self.ocr.read(frame[144:174, 1800:1892]))
            obs.discards_remaining = _parse_int(self.ocr.read(frame[676:708, 704:724]))
            obs.hands_remaining = _parse_int(self.ocr.read(frame[676:708, 1239:1259]))
            obs.hand_count_ui, obs.hand_limit_ui = _parse_pair(self.ocr.read(frame[992:1022, 920:1005]))
            obs.deck_remaining_ui, obs.deck_total_ui = _parse_pair(self.ocr.read(frame[1006:1036, 1545:1655]))
            obs.joker_count_ui, obs.joker_limit_ui = _parse_pair(self.ocr.read(frame[126:158, 336:392]))
            obs.wax_count_ui, _ = _parse_pair(self.ocr.read(frame[328:360, 1626:1692]))
            obs.hand_cards = self._detect_hand(frame)
            obs.held_wax_ids = self._detect_held_wax_seals(frame, is_shop=False, expected_count=obs.wax_count_ui)

        elif scene == SceneType.SHOP:
            obs.money = _parse_int(self.ocr.read(frame[44:82, 340:415]))
            obs.joker_count_ui, obs.joker_limit_ui = _parse_pair(self.ocr.read(frame[218:250, 336:392]))
            obs.wax_count_ui, _ = _parse_pair(self.ocr.read(frame[420:452, 1626:1692]))
            obs.deck_remaining_ui, obs.deck_total_ui = _parse_pair(self.ocr.read(frame[1006:1036, 1545:1655]))
            obs.refresh_cost = _parse_int(self.ocr.read(frame[950:984, 620:648]))
            obs.shop_slots = self._detect_shop_slots(frame)
            obs.held_wax_ids = self._detect_held_wax_seals(frame, is_shop=True, expected_count=obs.wax_count_ui)

        return obs
