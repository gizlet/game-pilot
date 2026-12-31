"""Command-line entry point for game-pilot."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

from PIL import Image

from game_pilot import __version__
from game_pilot.analytics import analyze_run
from game_pilot.backends import GameBackend
from game_pilot.backends.gizlet_bridge import GizletBridgeBackend
from game_pilot.backends.gzfr_headless import GzfrHeadlessBackend
from game_pilot.backends.web_player import WebPlayerBackend
from game_pilot.brains import NullStrategist, Strategist
from game_pilot.brains.cli import CliStrategist, detect_available_clis
from game_pilot.brains.local_mlx import LocalMlxStrategist
from game_pilot.config import PilotConfig, load_config
from game_pilot.loop import GamePilotLoop
from game_pilot.recorder import export_highlight_clips
from game_pilot.reflex.qwen_mlx import Qwen35MlxReflex
from game_pilot.types import DEFAULT_8WAY_ACTIONS


def _build_backend(cfg: PilotConfig) -> GameBackend:
    kind = cfg.backend.type.strip().lower()
    if kind == "gizlet-bridge":
        return GizletBridgeBackend(cfg.backend)
    if kind == "gzfr-headless":
        return GzfrHeadlessBackend(cfg.backend)
    if kind == "web-player":
        return WebPlayerBackend(cfg.backend)
    raise ValueError(f"Unsupported backend.type: {cfg.backend.type!r}")


def _build_strategist(cfg: PilotConfig) -> Strategist:
    kind = cfg.brain.type.strip().lower()
    if kind in ("", "none", "off", "disabled"):
        return NullStrategist()
    if kind in ("local-mlx", "mlx"):
        return LocalMlxStrategist(cfg.brain)
    return CliStrategist(cfg.brain)


def _cmd_play(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else PilotConfig()
    if args.backend:
        cfg.backend.type = args.backend
    if args.endpoint:
        cfg.backend.endpoint = args.endpoint
    if args.unix_socket:
        cfg.backend.unix_socket = args.unix_socket
    if args.token:
        cfg.backend.token = args.token
    if args.token_file:
        cfg.backend.token_file = args.token_file
    if args.headless:
        cfg.backend.headless = True
    if args.app_id:
        cfg.backend.app_id = args.app_id
    if args.url:
        cfg.backend.url = args.url
    if args.cartridge:
        cfg.backend.cartridge_path = args.cartridge
    if args.brain:
        cfg.brain.type = args.brain
    if args.model:
        cfg.reflex.model = args.model
    if args.duration is not None:
        cfg.duration_sec = float(args.duration)
    if args.out:
        cfg.output.dir = args.out
    if args.no_reflex:
        cfg.reflex.enabled = False
    if args.time_scale is not None:
        cfg.backend.time_scale = float(args.time_scale)

    backend = _build_backend(cfg)
    reflex = Qwen35MlxReflex(cfg.reflex) if cfg.reflex.enabled else None
    strategist = _build_strategist(cfg)

    loop = GamePilotLoop(
        config=cfg,
        backend=backend,
        reflex=reflex,
        strategist=strategist,
    )
    meta = asyncio.run(loop.run())
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = PilotConfig()
    if args.model:
        cfg.reflex.model = args.model
    cfg.reflex.width = args.width
    cfg.reflex.height = args.height

    frames = sorted(
        p
        for p in Path(args.frames_dir).expanduser().glob("*")
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    )
    if not frames:
        print(f"No image frames found in {args.frames_dir}", file=sys.stderr)
        return 1

    async def _run() -> dict:
        reflex = Qwen35MlxReflex(cfg.reflex)
        await reflex.load()
        lats = []
        picks = []
        for p in frames[: args.limit]:
            img = Image.open(p).convert("RGB")
            dec = await reflex.decide(img, goal=args.goal, actions=DEFAULT_8WAY_ACTIONS)
            lats.append(dec.latency_ms)
            picks.append(
                {
                    "frame": p.name,
                    "action": dec.action_name,
                    "conf": dec.confidence,
                    "ms": dec.latency_ms,
                }
            )
        return {
            "model": cfg.reflex.model,
            "resolution": f"{cfg.reflex.width}x{cfg.reflex.height}",
            "frames": len(picks),
            "median_ms": round(statistics.median(lats), 1),
            "min_ms": round(min(lats), 1),
            "max_ms": round(max(lats), 1),
            "picks": picks,
        }

    print(json.dumps(asyncio.run(_run()), ensure_ascii=False, indent=2))
    return 0


def _cmd_export_clips(args: argparse.Namespace) -> int:
    clips = export_highlight_clips(
        args.run_dir,
        video_path=args.video,
        pre_sec=args.pre,
        post_sec=args.post,
    )
    print(json.dumps({"exported": [str(p) for p in clips]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_check_clis(_args: argparse.Namespace) -> int:
    found = detect_available_clis()
    print(json.dumps(found, ensure_ascii=False, indent=2))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    report = analyze_run(args.run_dir, video_path=args.video)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="game-pilot",
        description="Dual-brain AI game player & headless 60fps capture agent",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_play = sub.add_parser("play", help="Play and record a game session")
    p_play.add_argument("-c", "--config", help="Path to YAML config file")
    p_play.add_argument(
        "--backend",
        choices=["gizlet-bridge", "gzfr-headless", "web-player"],
        help="Override backend type",
    )
    p_play.add_argument("--endpoint", help="GizletBridge HTTP endpoint (default http://127.0.0.1:17777)")
    p_play.add_argument("--unix-socket", help="GizletBridge Unix socket path")
    p_play.add_argument("--token", help="GizletBridge Bearer auth token")
    p_play.add_argument("--token-file", help="Path to GizletBridge bridge.token file")
    p_play.add_argument(
        "--headless", action="store_true", help="Launch hosted .wasm in headless mode"
    )
    p_play.add_argument("--app-id", help="Gizlet app ID for GizletBridge")
    p_play.add_argument("--url", help="Game URL for web-player backend")
    p_play.add_argument("--cartridge", help=".wasm cartridge path for gzfr-headless backend")
    p_play.add_argument(
        "--brain",
        choices=["agy", "codex", "claude", "gemini", "local-mlx", "custom", "none"],
        help="System-2 strategist (local CLI or local-mlx Qwen3.5-4B)",
    )
    p_play.add_argument("--model", help="Local path or HuggingFace repo ID for Qwen3.5-4B-MLX-4bit")
    p_play.add_argument("--duration", type=float, help="Session duration in seconds")
    p_play.add_argument("--time-scale", type=float, help="Optional game clock scale (e.g. 0.4)")
    p_play.add_argument("--no-reflex", action="store_true", help="Disable local MLX reflex")
    p_play.add_argument("-o", "--out", help="Output run directory")
    p_play.set_defaults(func=_cmd_play)

    p_bench = sub.add_parser("bench", help="Benchmark local Qwen3.5-4B reflex latency on frames")
    p_bench.add_argument("--frames-dir", required=True, help="Directory of PNG/JPEG game frames")
    p_bench.add_argument("--model", help="Local path or HuggingFace repo ID")
    p_bench.add_argument("--width", type=int, default=448)
    p_bench.add_argument("--height", type=int, default=336)
    p_bench.add_argument("--limit", type=int, default=12)
    p_bench.add_argument("--goal", default="观察画面并选择最合理的下一步手柄动作")
    p_bench.set_defaults(func=_cmd_bench)

    p_exp = sub.add_parser("export-clips", help="Slice raw_capture.mp4 by highlights.jsonl")
    p_exp.add_argument("--run-dir", required=True, help="Session output directory")
    p_exp.add_argument("--video", help="Optional override path to source MP4")
    p_exp.add_argument("--pre", type=float, default=3.0, help="Seconds before highlight")
    p_exp.add_argument("--post", type=float, default=4.0, help="Seconds after highlight")
    p_exp.set_defaults(func=_cmd_export_clips)

    p_cli = sub.add_parser("check-clis", help="Check which local AI CLIs are available in PATH")
    p_cli.set_defaults(func=_cmd_check_clis)

    p_ana = sub.add_parser(
        "analyze",
        help="Compute visual/color/motion/control mathematical metrics for a recorded run",
    )
    p_ana.add_argument("--run-dir", required=True, help="Session output directory")
    p_ana.add_argument("--video", help="Optional override path to source MP4")
    p_ana.set_defaults(func=_cmd_analyze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
