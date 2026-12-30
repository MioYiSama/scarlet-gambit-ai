"""CLI entrypoint for Scarlet Gambit AI (Benchmark, Stage 1 PPO, Stage 2 Distillation, Deep Search)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scarlet_gambit_ai import _core
from scarlet_gambit_ai.alf_finetune import AlfFinetuneConfig, train_alf_specialist
from scarlet_gambit_ai.distill import (
    Stage2Config,
    evaluate_neural_deep_search,
    train_stage2,
)
from scarlet_gambit_ai.eval_bench import (
    evaluate_policy_600,
    format_report_table,
    save_report,
)
from scarlet_gambit_ai.interpret import run_interpretability_suite
from scarlet_gambit_ai.live.advisor import (
    AdvisorConfig,
    parse_char_arg,
    run_live_assistant,
)
from scarlet_gambit_ai.live.seed_cracker import crack_seed as run_crack_seed
from scarlet_gambit_ai.live.seed_cracker import (
    parse_cards_text,
    parse_hand_from_image,
    parse_suit_order,
    predict_seed_rounds,
    print_crack_result,
    print_predictions,
)
from scarlet_gambit_ai.live.webui import run_web_assistant
from scarlet_gambit_ai.ppo import Stage1Config, load_model_from_checkpoint, train_stage1


def main() -> None:
    parser = argparse.ArgumentParser(description="Scarlet Gambit AI CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("bench-heuristic", help="Run 600-game Day-1 Heuristic benchmark")
    p_h.add_argument("--fast", action="store_true", help="Disable local search")
    p_h.add_argument("--seeds", type=int, default=100)
    p_h.add_argument("--out", type=str, default="runs/day1_heuristic_600.json")

    p_s = sub.add_parser("bench-search", help="Run 600-game pure Rust SO-ISMCTS + Shop Tree benchmark")
    p_s.add_argument("--play-sims", type=int, default=64)
    p_s.add_argument("--shop-rollouts", type=int, default=4)
    p_s.add_argument("--shop-refresh", type=int, default=6)
    p_s.add_argument("--shop-leaves", type=int, default=16)
    p_s.add_argument("--budget-ms", type=int, default=0)
    p_s.add_argument("--seeds", type=int, default=100)
    p_s.add_argument("--out", type=str, default="runs/rust_search_600.json")

    p_1 = sub.add_parser("train-stage1", help="Run Stage 1 BC warm-start + Dual-Policy PPO")
    p_1.add_argument("--run-dir", type=str, default="runs/stage1_ppo")
    p_1.add_argument("--resume-ckpt", type=str, default=None)
    p_1.add_argument("--bc-updates", type=int, default=40)
    p_1.add_argument("--ppo-updates", type=int, default=120)

    p_2 = sub.add_parser("train-stage2", help="Run Stage 2 Search-Guided Distillation + Weak-Char Fine-Tune")
    p_2.add_argument("--init-ckpt", type=str, default="runs/stage1_ppo/ckpt_stage1_best.ckpt")
    p_2.add_argument("--run-dir", type=str, default="runs/stage2_distill")
    p_2.add_argument("--distill-iters", type=int, default=20)
    p_2.add_argument("--finetune-iters", type=int, default=10)

    p_e = sub.add_parser("eval-nn", help="Evaluate NN policy (greedy or Neural-Guided Deep Search) on 600-game Tier VIII benchmark")
    p_e.add_argument("--ckpt", type=str, required=True)
    p_e.add_argument("--deep-search", action="store_true")
    p_e.add_argument("--play-sims", type=int, default=160)
    p_e.add_argument("--shop-rollouts", type=int, default=6)
    p_e.add_argument("--shop-refresh", type=int, default=10)
    p_e.add_argument("--shop-leaves", type=int, default=20)
    p_e.add_argument("--budget-ms", type=int, default=0)
    p_e.add_argument("--seeds", type=int, default=100)
    p_e.add_argument("--label", type=str, default="Eval_NN")
    p_e.add_argument("--out", type=str, default="runs/eval_600.json")

    p_i = sub.add_parser("interpret", help="Run 6-dimension interpretability analysis & plots")
    p_i.add_argument("--ckpt", type=str, default="runs/stage1_ppo/ckpt_stage1_best.ckpt")
    p_i.add_argument("--out-dir", type=str, default="runs/interpretability")
    p_i.add_argument("--seeds", type=int, default=50)

    p_a = sub.add_parser("train-alf", help="Fine-tune dedicated Alf Tier VIII specialist branch")
    p_a.add_argument("--init-ckpt", type=str, default="runs/stage1_ppo/ckpt_stage1_best.ckpt")
    p_a.add_argument("--run-dir", type=str, default="runs/alf_specialist")
    p_a.add_argument("--ppo-updates", type=int, default=120)

    p_live = sub.add_parser(
        "live-assist",
        help="Real-time OBS stream / video frame parser + Neural SO-ISMCTS console advisor",
    )
    p_live.add_argument(
        "--source",
        type=str,
        default="udp://0.0.0.0:12345",
        help="OBS stream URL (udp://0.0.0.0:12345, srt://0.0.0.0:9999?mode=listener, rtmp://...) or local video file (e.g. assets/video.mp4)",
    )
    p_live.add_argument("--ckpt", type=str, default="runs/stage1_ppo/ckpt_stage1_best.ckpt")
    p_live.add_argument("--alf-ckpt", type=str, default="runs/alf_specialist_v2/ckpt_alf_best.ckpt")
    p_live.add_argument("--assets-dir", type=str, default="assets")
    p_live.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate (default 2.0 FPS)")
    p_live.add_argument("--stability", type=int, default=2, help="Consecutive stable frames before advising")
    p_live.add_argument("--play-sims", type=int, default=256)
    p_live.add_argument("--budget-ms", type=int, default=500, help="Search time budget per decision (ms)")
    p_live.add_argument("--char", type=str, default=None, help="Optional character override (RedRose/Alf/Lorin/Bentham/Argos/Gratia)")
    p_live.add_argument("--tier", type=int, default=None, help="Optional Tier override (1..8)")
    p_live.add_argument("--realtime", action="store_true", help="Pace local video file at 1x real-time speed")

    p_web = sub.add_parser(
        "live-web",
        help="Launch interactive WebUI with live canvas highlight boxes & Accept/Reject/Analyze controls",
    )
    p_web.add_argument(
        "--source",
        type=str,
        default="udp://0.0.0.0:12345",
        help="OBS stream URL (udp://0.0.0.0:12345, srt://0.0.0.0:9999, rtmp://...) or video file (assets/video.mp4)",
    )
    p_web.add_argument("--host", type=str, default="0.0.0.0")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.add_argument("--auto", action="store_true", help="Start in auto-analyze mode (default: manual click)")
    p_web.add_argument("--ckpt", type=str, default="runs/exp_highscore/ckpt_exp_highscore_best.ckpt")
    p_web.add_argument("--alf-ckpt", type=str, default="")
    p_web.add_argument("--assets-dir", type=str, default="assets")
    p_web.add_argument("--fps", type=float, default=3.0)
    p_web.add_argument("--stability", type=int, default=2)
    p_web.add_argument("--play-sims", type=int, default=256)
    p_web.add_argument("--budget-ms", type=int, default=500)
    p_web.add_argument("--char", type=str, default=None)
    p_web.add_argument("--tier", type=int, default=None)
    p_web.add_argument("--realtime", action="store_true")

    p_cs = sub.add_parser(
        "crack-seed",
        help="Reverse-engineer run BaseSeed from Round 1 opening hand cards (or a 1920x1080 screenshot)",
    )
    p_cs.add_argument("--hand", type=str, default=None, help="Opening hand cards, e.g. '♥K ♥Q ♠J ♦9 ♥8 ♥7 ♣7 ♦4'")
    p_cs.add_argument("--image", type=str, default=None, help="Optional screenshot path parsed via VisionParser")
    p_cs.add_argument("--draw", action="append", default=[], help="Optional extra drawn batch after play/discard (repeatable)")
    p_cs.add_argument("--char", type=str, default=None, help="Character (RedRose/Alf/Lorin/Bentham/Argos/Gratia)")
    p_cs.add_argument("--hand-size", type=int, default=None, help="Override opening hand size (default 8, Argos 10)")
    p_cs.add_argument("--round", type=int, default=1, help="Round number of the input hand (default 1)")
    p_cs.add_argument("--max-results", type=int, default=20)
    p_cs.add_argument("--predict-rounds", type=int, default=3)
    p_cs.add_argument("--assets-dir", type=str, default="assets")
    p_cs.add_argument(
        "--preset",
        type=str,
        default="live",
        choices=["live", "live-auto", "live-2x", "live-1x", "sim"],
        help="Shuffle preset (default: live = Lua 5.4 FloatMod + 3x R1 shuffle verified on video.mp4)",
    )
    p_cs.add_argument("--shuffle-count", type=int, default=None, help="Override consecutive ShuffleDeck() count")
    p_cs.add_argument("--suit-order", type=str, default=None, help="Suit order permutation, e.g. 4,1,3,2")
    p_cs.add_argument("--rank-order", type=str, default=None, choices=["asc", "desc", "2toa"])
    p_cs.add_argument("--rank-outer", action="store_true", help="Iterate rank outside suit when building initial deck")
    p_cs.add_argument("--rng-mode", type=str, default=None, choices=["mod", "float", "mod2p31"])
    p_cs.add_argument("--shuffle-dir", type=str, default=None, choices=["back", "forward"])
    p_cs.add_argument("--draw-from", type=str, default=None, choices=["back", "front"])

    p_ps = sub.add_parser("predict-seed", help="Print full predicted deck order for a known BaseSeed")
    p_ps.add_argument("--seed", type=int, required=True)
    p_ps.add_argument("--char", type=str, default="RedRose")
    p_ps.add_argument("--start-round", type=int, default=1)
    p_ps.add_argument("--rounds", type=int, default=5)
    p_ps.add_argument(
        "--preset",
        type=str,
        default="live",
        choices=["live", "live-2x", "live-1x", "sim"],
    )
    p_ps.add_argument("--shuffle-count", type=int, default=None)
    p_ps.add_argument("--suit-order", type=str, default=None)
    p_ps.add_argument("--rank-order", type=str, default=None, choices=["asc", "desc", "2toa"])
    p_ps.add_argument("--rank-outer", action="store_true")
    p_ps.add_argument("--rng-mode", type=str, default=None, choices=["mod", "float", "mod2p31"])
    p_ps.add_argument("--shuffle-dir", type=str, default=None, choices=["back", "forward"])
    p_ps.add_argument("--draw-from", type=str, default=None, choices=["back", "front"])

    args = parser.parse_args()

    if args.cmd == "bench-heuristic":
        raw = _core.run_heuristic_benchmark(not args.fast, args.seeds)
        rep = json.loads(raw)
        print(format_report_table(rep))
        save_report(rep, Path(args.out))
    elif args.cmd == "bench-search":
        raw = _core.run_search_benchmark(
            "Rust_SOISMCTS_ShopTree",
            args.play_sims,
            args.shop_rollouts,
            args.shop_refresh,
            args.shop_leaves,
            args.budget_ms,
            args.seeds,
        )
        rep = json.loads(raw)
        print(format_report_table(rep))
        save_report(rep, Path(args.out))
    elif args.cmd == "interpret":
        run_interpretability_suite(args.ckpt, args.out_dir, args.seeds)
    elif args.cmd == "train-alf":
        train_alf_specialist(
            AlfFinetuneConfig(
                init_ckpt=args.init_ckpt,
                run_dir=args.run_dir,
                ppo_updates=args.ppo_updates,
            )
        )
    elif args.cmd == "train-stage1":
        cfg = Stage1Config(
            run_dir=args.run_dir,
            resume_ckpt=args.resume_ckpt,
            bc_updates=args.bc_updates,
            ppo_updates=args.ppo_updates,
        )
        train_stage1(cfg)
    elif args.cmd == "train-stage2":
        cfg = Stage2Config(
            init_ckpt=args.init_ckpt,
            run_dir=args.run_dir,
            distill_iters=args.distill_iters,
            finetune_iters=args.finetune_iters,
        )
        train_stage2(cfg)
    elif args.cmd == "eval-nn":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model_from_checkpoint(args.ckpt, device)
        if args.deep_search:
            rep = evaluate_neural_deep_search(
                model,
                device,
                label=args.label,
                seeds_per_char=args.seeds,
                play_sims=args.play_sims,
                shop_rollouts=args.shop_rollouts,
                shop_refresh_samples=args.shop_refresh,
                shop_max_leaves=args.shop_leaves,
                time_budget_ms=args.budget_ms,
            )
        else:
            rep = evaluate_policy_600(model, device, label=args.label, seeds_per_char=args.seeds)
        print(format_report_table(rep))
        save_report(rep, Path(args.out))
    elif args.cmd == "live-assist":
        live_cfg = AdvisorConfig(
            ckpt=args.ckpt,
            alf_ckpt=args.alf_ckpt,
            assets_dir=args.assets_dir,
            play_sims=args.play_sims,
            budget_ms=args.budget_ms,
            fps=args.fps,
            stability_frames=args.stability,
            char_override=parse_char_arg(args.char),
            tier_override=args.tier,
            realtime_file=args.realtime,
        )
        run_live_assistant(args.source, live_cfg)
    elif args.cmd == "live-web":
        web_cfg = AdvisorConfig(
            ckpt=args.ckpt,
            alf_ckpt=args.alf_ckpt or None,
            assets_dir=args.assets_dir,
            play_sims=args.play_sims,
            budget_ms=args.budget_ms,
            fps=args.fps,
            stability_frames=args.stability,
            char_override=parse_char_arg(args.char),
            tier_override=args.tier,
            realtime_file=args.realtime,
        )
        run_web_assistant(
            args.source,
            web_cfg,
            host=args.host,
            port=args.port,
            auto_analyze=args.auto,
        )
    elif args.cmd == "crack-seed":
        char_idx = parse_char_arg(args.char)
        round_num = args.round
        if args.image:
            hand_cards, char_hint, round_hint = parse_hand_from_image(args.image, args.assets_dir)
            if char_idx is None and char_hint is not None:
                char_idx = char_hint
            if round_hint is not None and args.round == 1:
                round_num = round_hint
        elif args.hand:
            hand_cards = parse_cards_text(args.hand)
        else:
            parser.error("crack-seed requires either --hand or --image")
        if char_idx is None:
            char_idx = 0
        extra_batches = [parse_cards_text(b) for b in args.draw]
        res = run_crack_seed(
            hand_cards,
            character=char_idx,
            hand_size=args.hand_size,
            extra_draws=extra_batches,
            round_num=round_num,
            max_results=args.max_results,
            predict_extra_rounds=args.predict_rounds,
            preset=args.preset,
            suit_order=parse_suit_order(args.suit_order),
            rank_order=args.rank_order,
            suit_outer=(False if args.rank_outer else None),
            rng_mode=args.rng_mode,
            shuffle_dir=args.shuffle_dir,
            draw_from_back=(None if args.draw_from is None else args.draw_from == "back"),
            shuffle_count=args.shuffle_count,
        )
        print_crack_result(res, char_idx, round_num, hand_cards, preset=args.preset)
    elif args.cmd == "predict-seed":
        char_idx = parse_char_arg(args.char)
        if char_idx is None:
            char_idx = 0
        preds = predict_seed_rounds(
            args.seed,
            character=char_idx,
            start_round=args.start_round,
            num_rounds=args.rounds,
            preset=args.preset,
            suit_order=parse_suit_order(args.suit_order),
            rank_order=args.rank_order,
            suit_outer=(False if args.rank_outer else None),
            rng_mode=args.rng_mode,
            shuffle_dir=args.shuffle_dir,
            draw_from_back=(None if args.draw_from is None else args.draw_from == "back"),
            shuffle_count=args.shuffle_count,
        )
        print_predictions(args.seed, char_idx, preds)


if __name__ == "__main__":
    main()
