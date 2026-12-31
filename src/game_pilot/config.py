"""YAML configuration loader and defaults for game-pilot."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from game_pilot.types import DEFAULT_8WAY_ACTIONS, ActionSpec

DEFAULT_QWEN_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
DEFAULT_LOCAL_MODEL_CANDIDATES = (
    Path.home() / "Downloads/game-pilot-models/qwen3.5-4b-4bit",
    Path.home() / ".cache/game-pilot/qwen3.5-4b-4bit",
)


def resolve_default_model_path() -> str:
    """Prefer an already-downloaded local Qwen3.5-4B-MLX-4bit checkpoint when present."""
    for candidate in DEFAULT_LOCAL_MODEL_CANDIDATES:
        if (candidate / "config.json").is_file():
            return str(candidate)
    return DEFAULT_QWEN_REPO


@dataclass(slots=True)
class BackendConfig:
    type: str = "gizlet-bridge"  # gizlet-bridge | gzfr-headless | web-player
    endpoint: str = "http://127.0.0.1:17777"
    unix_socket: str = ""
    token: str = ""
    token_file: str = ""
    app_id: str = ""
    profile_id: str = ""
    headless: bool = False
    window_size: str = ""
    url: str = ""
    cartridge_path: str = ""
    game_host_bin: str = "gizlet-game-host"
    stream_width: int = 448
    stream_height: int = 336
    stream_fps: int = 15
    stream_quality: int = 80
    time_scale: float = 1.0
    target_fps: int = 60
    step_mode: bool = False
    capture_video: bool = True
    capture_codec: str = "h264"
    capture_bitrate: int = 12_000_000
    capture_audio: bool = True
    mute_local_audio: bool = True
    chrome_path: str = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    boot_taps_a: int = 0
    boot_wait_sec: float = 3.0


@dataclass(slots=True)
class ReflexConfig:
    # Single fixed local vision reflex proven best on Apple Silicon (M6 24 GB):
    # Qwen3.5-4B-MLX-4bit single-forward logit scoring (~257ms, 3.44 GB, zero bias).
    model: str = field(default_factory=resolve_default_model_path)
    width: int = 448
    height: int = 336
    default_ttl_ms: int = 600
    enabled: bool = True


@dataclass(slots=True)
class BrainConfig:
    type: str = "none"  # agy | codex | claude | gemini | custom | none
    command: list[str] = field(default_factory=list)
    command_template: str = ""
    model: str = ""
    interval_sec: float = 4.5
    timeout_sec: float = 45.0
    history_frames: int = 4
    extra_args: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SentinelConfig:
    stuck_threshold: float = 2.2
    stuck_sec: float = 1.8
    scene_change_threshold: float = 24.0


@dataclass(slots=True)
class GameProfileConfig:
    name: str = "Untitled Game"
    initial_goal: str = "探索当前游戏画面，推进剧情或正常游玩。"
    controls_summary: str = ""
    actions: list[ActionSpec] = field(default_factory=lambda: list(DEFAULT_8WAY_ACTIONS))


@dataclass(slots=True)
class OutputConfig:
    dir: str = "./runs/latest"
    save_keyframes: bool = True
    keyframe_every_n: int = 4
    max_contact_frames: int = 24


@dataclass(slots=True)
class PilotConfig:
    duration_sec: float = 60.0
    max_ticks: int = 0
    backend: BackendConfig = field(default_factory=BackendConfig)
    reflex: ReflexConfig = field(default_factory=ReflexConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    sentinel: SentinelConfig = field(default_factory=SentinelConfig)
    game: GameProfileConfig = field(default_factory=GameProfileConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _parse_actions(raw_actions: list[dict[str, Any]] | None) -> list[ActionSpec]:
    if not raw_actions:
        return list(DEFAULT_8WAY_ACTIONS)
    out: list[ActionSpec] = []
    for item in raw_actions:
        ls = item.get("left_stick", [0.0, 0.0])
        rs = item.get("right_stick", [0.0, 0.0])
        tr = item.get("triggers", [0.0, 0.0])
        out.append(
            ActionSpec(
                name=str(item["name"]),
                description=str(item.get("description", item["name"])),
                buttons=[str(b) for b in item.get("buttons", [])],
                presses=[str(b) for b in item.get("presses", [])],
                left_stick=(float(ls[0]), float(ls[1])),
                right_stick=(float(rs[0]), float(rs[1])),
                triggers=(float(tr[0]), float(tr[1])),
                hold_ms=int(item.get("hold_ms", 0)),
            )
        )
    return out


def load_config(path: str | Path) -> PilotConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = PilotConfig()
    if "duration_sec" in raw:
        cfg.duration_sec = float(raw["duration_sec"])
    if "max_ticks" in raw:
        cfg.max_ticks = int(raw["max_ticks"])

    if b := raw.get("backend"):
        for k, v in b.items():
            if hasattr(cfg.backend, k):
                setattr(cfg.backend, k, v)
    if r := raw.get("reflex"):
        for k, v in r.items():
            if hasattr(cfg.reflex, k):
                setattr(cfg.reflex, k, v)
    if br := raw.get("brain"):
        for k, v in br.items():
            if hasattr(cfg.brain, k):
                setattr(cfg.brain, k, v)
    if s := raw.get("sentinel"):
        for k, v in s.items():
            if hasattr(cfg.sentinel, k):
                setattr(cfg.sentinel, k, v)
    if g := raw.get("game"):
        cfg.game.name = str(g.get("name", cfg.game.name))
        cfg.game.initial_goal = str(g.get("initial_goal", cfg.game.initial_goal))
        cfg.game.controls_summary = str(g.get("controls_summary", cfg.game.controls_summary))
        if "actions" in g:
            cfg.game.actions = _parse_actions(g["actions"])
    if o := raw.get("output"):
        for k, v in o.items():
            if hasattr(cfg.output, k):
                setattr(cfg.output, k, v)
    return cfg
