"""Fixed 600-game Tier VIII Benchmark Harness (6 Characters x 100 Fixed Seeds)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.model import ScarletGambitNet, unpack_obs_dict

CHAR_NAMES = ["RedRose", "Alf", "Lorin", "Bentham", "Argos", "Gratia"]
BENCH_SEED_BASE = 10_000


def summarize_outcomes(label: str, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    def calc(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        r14 = sum(1 for o in sub if o["won_r14"]) / n
        r24 = sum(1 for o in sub if o["won_r24"]) / n
        avg_r = sum(int(o["rounds_reached"]) for o in sub) / n
        cleared_scores = sorted(int(o["max_hand_score"]) for o in sub if o["won_r24"])
        if cleared_scores:
            m = len(cleared_scores)
            med = cleared_scores[m // 2]
            p90 = cleared_scores[min(m - 1, (m * 9) // 10)]
            mx = cleared_scores[-1]
        else:
            med = p90 = mx = 0
        return {
            "games": len(sub),
            "r14_clear_rate": r14,
            "r24_clear_rate": r24,
            "avg_rounds": avg_r,
            "clear_max_hand_median": med,
            "clear_max_hand_p90": p90,
            "clear_max_hand_max": mx,
        }

    per_char = []
    for ci, name in enumerate(CHAR_NAMES):
        sub = [o for o in outcomes if int(o["character"]) == ci]
        row = calc(sub)
        row["character"] = name
        per_char.append(row)

    agg = calc(outcomes)
    return {
        "label": label,
        "total_games": len(outcomes),
        "r14_clear_rate": agg["r14_clear_rate"],
        "r24_clear_rate": agg["r24_clear_rate"],
        "avg_rounds": agg["avg_rounds"],
        "clear_max_hand_median": agg["clear_max_hand_median"],
        "clear_max_hand_p90": agg["clear_max_hand_p90"],
        "clear_max_hand_max": agg["clear_max_hand_max"],
        "per_character": per_char,
    }


def format_report_table(report: dict[str, Any]) -> str:
    lines = [
        f"=== {report['label']} ({report['total_games']} games, Tier VIII) ===",
        f"{'Character':<10} | {'R14%':>6} | {'R24%':>6} | {'AvgRnd':>6} | {'MedMaxHand':>11} | {'P90MaxHand':>11} | {'MaxHand':>11}",
        "-" * 79,
    ]
    for c in report["per_character"]:
        lines.append(
            f"{c['character']:<10} | {c['r14_clear_rate']*100:5.1f}% | {c['r24_clear_rate']*100:5.1f}% | "
            f"{c['avg_rounds']:6.2f} | {c['clear_max_hand_median']:11,d} | {c['clear_max_hand_p90']:11,d} | "
            f"{c['clear_max_hand_max']:11,d}"
        )
    lines.append("-" * 79)
    lines.append(
        f"{'OVERALL':<10} | {report['r14_clear_rate']*100:5.1f}% | {report['r24_clear_rate']*100:5.1f}% | "
        f"{report['avg_rounds']:6.2f} | {report['clear_max_hand_median']:11,d} | {report['clear_max_hand_p90']:11,d} | "
        f"{report['clear_max_hand_max']:11,d}"
    )
    return "\n".join(lines)


@torch.no_grad()
def evaluate_policy_600(
    model: ScarletGambitNet,
    device: torch.device,
    label: str = "NN_Policy",
    seeds_per_char: int = 100,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Run all 600 fixed Tier VIII games in parallel using PyVecEnv + GPU batch inference!"""
    was_training = model.training
    model.eval()
    t0 = time.time()

    specs = []
    for ch in range(6):
        for s in range(seeds_per_char):
            specs.append((ch, 8, BENCH_SEED_BASE + s))

    total_games = len(specs)
    env = _core.PyVecEnv(total_games, 999, 8, 8, 1.0)
    env.reset_exact(specs)

    outcomes: list[dict[str, Any]] = []
    done_envs = set()

    max_steps = 1200
    for _ in range(max_steps):
        if len(done_envs) >= total_games:
            break
        raw = env.get_obs()
        obs = unpack_obs_dict(raw, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.act(obs, deterministic=deterministic)
        prim = out["primary"].cpu().tolist()
        sub = out["sub_arg"].cpu().tolist()
        _, _, step_outcomes = env.step(prim, sub)
        for o in step_outcomes:
            if o["env_idx"] not in done_envs:
                done_envs.add(o["env_idx"])
                outcomes.append(o)

    dt = time.time() - t0
    if was_training:
        model.train()

    report = summarize_outcomes(label, outcomes)
    report["elapsed_sec"] = round(dt, 2)
    return report


def save_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
