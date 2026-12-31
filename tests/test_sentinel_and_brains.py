"""Tests for VisualSentinel and pluggable multi-CLI System-2 strategist."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

from game_pilot.analytics import analyze_run
from game_pilot.brains import HistoryFrame
from game_pilot.brains.cli import (
    CliStrategist,
    build_cli_command,
    extract_json_object,
    parse_strategy_plan,
)
from game_pilot.brains.local_mlx import LocalMlxStrategist
from game_pilot.cli import _build_strategist
from game_pilot.config import BrainConfig, PilotConfig, SentinelConfig
from game_pilot.sentinel import VisualSentinel


def test_visual_sentinel_detects_stuck_and_scene_change() -> None:
    sentinel = VisualSentinel(
        SentinelConfig(stuck_threshold=2.0, stuck_sec=1.5, scene_change_threshold=25.0)
    )
    dark = Image.new("RGB", (128, 96), (20, 20, 25))
    bright = Image.new("RGB", (128, 96), (220, 230, 240))

    r0 = sentinel.observe(dark, 0.0)
    assert not r0.is_stuck and not r0.scene_changed

    r1 = sentinel.observe(dark, 0.8)
    assert not r1.is_stuck

    r2 = sentinel.observe(dark, 2.4)
    assert r2.is_stuck and r2.stuck_for_sec >= 1.5

    r3 = sentinel.observe(bright, 2.7)
    assert r3.scene_changed
    assert not r3.is_stuck


def test_cli_command_builders_for_all_adapters(tmp_path: Path) -> None:
    pf = tmp_path / "p.txt"
    im = tmp_path / "f.jpg"
    of = tmp_path / "o.txt"

    argv_codex, stdin_c, reads_c = build_cli_command(
        BrainConfig(type="codex", model="gpt-5"),
        prompt_text="hello",
        prompt_file=pf,
        image_file=im,
        output_file=of,
    )
    assert argv_codex[:4] == ["codex", "exec", "-i", str(im)]
    assert "-m" in argv_codex and stdin_c == "hello" and reads_c is True

    argv_agy, stdin_a, reads_a = build_cli_command(
        BrainConfig(type="agy"),
        prompt_text="hello",
        prompt_file=pf,
        image_file=im,
        output_file=of,
    )
    assert argv_agy[0] == "agy" and "-p" in argv_agy and stdin_a is None and not reads_a

    argv_claude, _, _ = build_cli_command(
        BrainConfig(type="claude"),
        prompt_text="hello",
        prompt_file=pf,
        image_file=im,
        output_file=of,
    )
    assert argv_claude[:4] == ["claude", "-p", "--output-format", "text"]

    argv_gemini, _, _ = build_cli_command(
        BrainConfig(type="gemini"),
        prompt_text="hello",
        prompt_file=pf,
        image_file=im,
        output_file=of,
    )
    assert argv_gemini[0] == "gemini" and "-p" in argv_gemini


def test_extract_json_handles_fenced_and_noisy_output() -> None:
    noisy = 'Thinking...\n```json\n{"goal": "往右走进传送门", "mode": "explore"}\n```\nDone.'
    obj = extract_json_object(noisy)
    assert obj is not None
    assert obj["goal"] == "往右走进传送门"

    plan = parse_strategy_plan(
        '{"goal": "打开菜单", "macro": [{"buttons": ["a"], "duration_ms": 150}]}',
        fallback_goal="old",
        latency_ms=42.0,
    )
    assert plan.goal == "打开菜单"
    assert len(plan.macro) == 1
    assert plan.macro[0].buttons == ["a"]


async def test_cli_strategist_runs_custom_cli_subprocess(tmp_path: Path) -> None:
    stub = tmp_path / "stub_brain.py"
    stub.write_text(
        "import json, pathlib, sys\n"
        "img = pathlib.Path(sys.argv[1])\n"
        "out = pathlib.Path(sys.argv[2])\n"
        "assert img.exists() and img.stat().st_size > 100\n"
        "out.write_text(json.dumps({\n"
        "  'goal': '去右侧点亮石灯',\n"
        "  'mode': 'puzzle',\n"
        "  'reflex_hint': '往屏幕右边移动',\n"
        "  'macro': [{'buttons': ['a'], 'presses': ['a'], 'duration_ms': 120}],\n"
        "  'highlight_title': '发现蓝色石灯',\n"
        "  'highlight_tag': 'discovery',\n"
        "  'journal_note': '刚看到右边亮起一座蓝光石灯！'\n"
        "}, ensure_ascii=False), encoding='utf-8')\n",
        encoding="utf-8",
    )

    cfg = BrainConfig(
        type="custom",
        command=[sys.executable, str(stub), "{image_file}", "{output_file}"],
        timeout_sec=10.0,
    )
    strategist = CliStrategist(cfg)
    history = [
        HistoryFrame(
            t_sec=0.5, seq=1, action="RIGHT", image=Image.new("RGB", (160, 120), (40, 80, 120))
        ),
        HistoryFrame(
            t_sec=1.0, seq=2, action="RIGHT", image=Image.new("RGB", (160, 120), (60, 90, 140))
        ),
    ]
    plan = await strategist.plan(
        game_name="Elements",
        controls_summary="dpad + A/B",
        current_goal="探索山谷",
        trigger_reason="定期规划",
        history=history,
        journal=[],
    )
    assert plan is not None
    assert plan.goal == "去右侧点亮石灯"
    assert plan.highlight_title == "发现蓝色石灯"
    assert len(plan.macro) == 1
    assert plan.journal_note.startswith("刚看到")


def test_local_mlx_strategist_builder_and_prompt() -> None:
    cfg = PilotConfig(brain=BrainConfig(type="local-mlx"))
    strat = _build_strategist(cfg)
    assert isinstance(strat, LocalMlxStrategist)
    prompt = strat._build_prompt(
        game_name="Summit Table",
        controls_summary="left/right/a/b",
        current_goal="合理弃牌或加注",
        trigger_reason="轮到自己行动",
        history=[],
        journal=["第1手过牌"],
    )
    assert "Summit Table" in prompt
    assert "确认全下" in prompt


def test_analyze_run_computes_visual_and_control_math(tmp_path: Path) -> None:
    kf = tmp_path / "keyframes"
    kf.mkdir()
    Image.new("RGB", (160, 120), (20, 90, 210)).save(kf / "f0.jpg")
    Image.new("RGB", (160, 120), (230, 180, 40)).save(kf / "f1.jpg")
    (tmp_path / "meta.json").write_text('{"game":"Demo","duration_sec":10.0}', encoding="utf-8")
    (tmp_path / "inputs.jsonl").write_text(
        '{"buttons":["left"]}\n{"buttons":["right"]}\n{"buttons":["a"]}\n',
        encoding="utf-8",
    )
    rep = analyze_run(tmp_path)
    assert rep["frames_analyzed"] == 2
    assert rep["visual_math"]["temporal_motion_flux"] > 10.0
    assert rep["control_math"]["distinct_combos"] == 3
    assert rep["control_math"]["action_entropy_bits"] > 1.5
    assert (tmp_path / "analytics.json").is_file()


@pytest.mark.asyncio
async def test_web_player_stop_capture_flushes_valid_mp4(tmp_path: Path) -> None:
    import io
    import shutil
    import subprocess

    from game_pilot.backends.web_player import WebPlayerBackend
    from game_pilot.config import BackendConfig

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not available")

    backend = WebPlayerBackend(BackendConfig(type="web-player", time_scale=0.35))
    backend._active_time_scale = 0.35
    out_mp4 = tmp_path / "slowmo_test.mp4"
    backend._capture_output_path = out_mp4
    backend._screencast_active = True
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-use_wallclock_as_timestamps",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-i",
        "-",
        "-vf",
        "setpts=(PTS-STARTPTS)*0.350000,scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    backend._ffmpeg_proc = proc
    assert proc.stdin is not None
    for idx in range(6):
        buf = io.BytesIO()
        Image.new("RGB", (160, 120), (idx * 35, 80, 200)).save(buf, format="JPEG")
        proc.stdin.write(buf.getvalue())
        proc.stdin.flush()
        backend._screencast_frames += 1

    res = await backend.stop_capture()
    assert res["supported"] is True
    assert res["bytes"] > 500
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0
    assert "h264" in probe.stdout


def test_web_player_audio_mux_and_atempo_chain(tmp_path: Path) -> None:
    import math
    import shutil
    import struct
    import subprocess

    from game_pilot.backends.web_player import WebPlayerBackend, _build_atempo_chain
    from game_pilot.config import BackendConfig

    assert _build_atempo_chain(3.333333).startswith("atempo=2.0,atempo=1.6666")
    assert _build_atempo_chain(0.25) == "atempo=0.5,atempo=0.500000"

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not available")

    mp4_path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:r=30:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
    )
    pcm_path = tmp_path / "clip.pcm"
    sr = 48000
    samples = bytearray()
    for i in range(sr):
        v = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
        samples.extend(struct.pack("<hh", v, v))
    pcm_path.write_bytes(bytes(samples))

    backend = WebPlayerBackend(BackendConfig(type="web-player", time_scale=0.30))
    backend._active_time_scale = 0.30
    backend._audio_sample_rate = sr
    backend._audio_mode = "virtual_clock"
    backend._audio_peak = 0.37
    mux_res = backend._mux_audio_into_mp4(mp4_path, pcm_path)
    assert mux_res["captured"] is True
    assert mux_res["sample_rate"] == 48000

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name",
            "-of",
            "csv=p=0",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "h264" in probe.stdout
    assert "aac" in probe.stdout
