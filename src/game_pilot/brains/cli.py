"""Configurable local CLI strategist supporting agy, codex, claude, gemini, and custom CLIs."""
from __future__ import annotations

import asyncio
import json
import re
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from game_pilot.brains import HistoryFrame, Strategist
from game_pilot.config import BrainConfig
from game_pilot.types import MacroStep, StrategyPlan

SUPPORTED_CLI_BINS: dict[str, str] = {
    "agy": "agy",
    "codex": "codex",
    "claude": "claude",
    "gemini": "gemini",
}


def detect_available_clis() -> dict[str, str | None]:
    """Return installed binary paths for all built-in System-2 CLI adapters."""
    return {name: shutil.which(binary) for name, binary in SUPPORTED_CLI_BINS.items()}


def compose_filmstrip(history: list[HistoryFrame], dest: Path) -> Path:
    """Compose up to 4 recent gameplay frames into a compact labeled 2x2 JPEG filmstrip."""
    frames = history[-4:]
    if not frames:
        Image.new("RGB", (320, 240), (16, 16, 22)).save(dest, "JPEG", quality=80)
        return dest

    cols = 2 if len(frames) > 1 else 1
    rows = (len(frames) + cols - 1) // cols
    tw, th = 360, 270
    sheet = Image.new("RGB", (cols * tw, rows * th), (18, 18, 26))
    draw = ImageDraw.Draw(sheet)
    for idx, hf in enumerate(frames):
        im = hf.image.convert("RGB")
        im.thumbnail((tw - 8, th - 24), Image.Resampling.BILINEAR)
        cx = (idx % cols) * tw + 4
        cy = (idx // cols) * th + 20
        sheet.paste(im, (cx, cy))
        caption = f"t={hf.t_sec:.1f}s #{hf.seq} {hf.action}"
        draw.text((cx + 4, cy - 16), caption, fill=(255, 225, 90))
    sheet.save(dest, "JPEG", quality=78, optimize=True)
    return dest


def build_strategist_prompt(
    *,
    game_name: str,
    controls_summary: str,
    current_goal: str,
    trigger_reason: str,
    journal: list[str],
    image_path: Path,
) -> str:
    recent_notes = "\n".join(f"- {line}" for line in journal[-6:]) or "- （暂无历史记录）"
    default_ctrl = "方向键 up/down/left/right，功能键 a/b/x/y/l1/r1/start/select"
    return (
        f"你是正在深度试玩《{game_name}》的 AI 游戏大脑"
        "（同时为视频剪辑记录高光与第一人称游玩笔记）。\n"
        f"请查看附带的近期实机连续拼图（左上到右下按时间顺序）：{image_path}\n"
        f"按键说明：{controls_summary or default_ctrl}\n"
        f"当前目标：{current_goal}\n"
        f"本次唤醒原因：{trigger_reason}\n"
        f"近期游玩笔记：\n{recent_notes}\n\n"
        "请只输出一个合法 JSON 对象（不要额外解释），字段如下：\n"
        "{\n"
        '  "goal": "下一阶段清晰的中文目标（给下层视觉控制器看，强调屏幕绝对方向）",\n'
        '  "mode": "explore | puzzle | combat | menu | cutscene",\n'
        '  "reflex_hint": "一句话极简提示（如：先往屏幕右侧发光石门走，避开障碍）",\n'
        '  "macro": [\n'
        '    {"buttons": ["a"], "presses": ["a"], "duration_ms": 140, '
        '"note": "仅在菜单或固定解谜动作时填写，平时留空 []"}\n'
        "  ],\n"
        '  "highlight_title": "如果刚刚发生了值得剪进视频的高光时刻，写一句简短标题，'
        '否则留空字符串",\n'
        '  "highlight_tag": "boss | puzzle | discovery | funny | menu | 空",\n'
        '  "journal_note": "用简短第一人称写一句真实游玩心得/发现（没有新发现则留空）",\n'
        '  "should_stop": false\n'
        "}\n"
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw or markdown-fenced CLI output."""
    cleaned = text.strip()
    if not cleaned:
        return None
    # Try fenced code blocks first.
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL):
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Direct parse or balanced brace scan.
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_strategy_plan(raw_output: str, fallback_goal: str, latency_ms: float) -> StrategyPlan:
    data = extract_json_object(raw_output)
    if not data:
        return StrategyPlan(
            goal=fallback_goal,
            latency_ms=round(latency_ms, 1),
            raw_output=raw_output[:1000],
        )

    macros: list[MacroStep] = []
    for step in data.get("macro") or []:
        if not isinstance(step, dict):
            continue
        ls = step.get("left_stick", [0.0, 0.0])
        rs = step.get("right_stick", [0.0, 0.0])
        macros.append(
            MacroStep(
                buttons=[str(b) for b in (step.get("buttons") or [])],
                presses=[str(b) for b in (step.get("presses") or [])],
                left_stick=(float(ls[0]), float(ls[1])),
                right_stick=(float(rs[0]), float(rs[1])),
                duration_ms=max(40, min(3000, int(step.get("duration_ms", 180)))),
                note=str(step.get("note", "")),
            )
        )

    return StrategyPlan(
        goal=str(data.get("goal") or fallback_goal),
        mode=str(data.get("mode") or "explore"),
        reflex_hint=str(data.get("reflex_hint") or ""),
        macro=macros,
        highlight_title=str(data.get("highlight_title") or ""),
        highlight_tag=str(data.get("highlight_tag") or ""),
        journal_note=str(data.get("journal_note") or ""),
        should_stop=bool(data.get("should_stop", False)),
        latency_ms=round(latency_ms, 1),
        raw_output=raw_output[:1000],
    )


def build_cli_command(
    cfg: BrainConfig,
    *,
    prompt_text: str,
    prompt_file: Path,
    image_file: Path,
    output_file: Path,
) -> tuple[list[str], str | None, bool]:
    """Build argv for the configured local CLI adapter.

    Returns `(argv, stdin_text, reads_output_file)`.
    """
    kind = cfg.type.strip().lower()
    extra = list(cfg.extra_args)

    if kind == "custom":
        if cfg.command_template:
            rendered = cfg.command_template.format(
                prompt_file=str(prompt_file),
                image_file=str(image_file),
                output_file=str(output_file),
                model=cfg.model,
            )
            return shlex.split(rendered), prompt_text, output_file.name in cfg.command_template
        if cfg.command:
            argv = [
                part.format(
                    prompt_file=str(prompt_file),
                    image_file=str(image_file),
                    output_file=str(output_file),
                    model=cfg.model,
                )
                for part in cfg.command
            ]
            return argv + extra, prompt_text, any("{output_file}" in p for p in cfg.command)
        raise ValueError("brain.type=custom requires brain.command_template or brain.command")

    if kind == "codex":
        argv = ["codex", "exec", "-i", str(image_file), "-o", str(output_file)]
        if cfg.model:
            argv += ["-m", cfg.model]
        argv += extra + ["-"]
        return argv, prompt_text, True

    if kind == "agy":
        argv = ["agy"]
        if cfg.model:
            argv += ["--model", cfg.model]
        argv += extra + ["-p", prompt_text]
        return argv, None, False

    if kind == "claude":
        argv = ["claude", "-p", "--output-format", "text"]
        if cfg.model:
            argv += ["--model", cfg.model]
        argv += extra + [prompt_text]
        return argv, None, False

    if kind == "gemini":
        argv = ["gemini"]
        if cfg.model:
            argv += ["-m", cfg.model]
        argv += extra + ["-p", prompt_text]
        return argv, None, False

    raise ValueError(f"Unsupported brain CLI type: {cfg.type!r}")


class CliStrategist(Strategist):
    """Runs any configured local AI CLI asynchronously in a subprocess."""

    def __init__(self, config: BrainConfig) -> None:
        self.cfg = config

    async def plan(
        self,
        *,
        game_name: str,
        controls_summary: str,
        current_goal: str,
        trigger_reason: str,
        history: list[HistoryFrame],
        journal: list[str],
    ) -> StrategyPlan | None:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="game-pilot-brain-") as tmp:
            tmp_dir = Path(tmp)
            image_file = compose_filmstrip(history, tmp_dir / "filmstrip.jpg")
            prompt_text = build_strategist_prompt(
                game_name=game_name,
                controls_summary=controls_summary,
                current_goal=current_goal,
                trigger_reason=trigger_reason,
                journal=journal,
                image_path=image_file,
            )
            prompt_file = tmp_dir / "prompt.txt"
            output_file = tmp_dir / "output.txt"
            prompt_file.write_text(prompt_text, encoding="utf-8")

            argv, stdin_text, reads_output_file = build_cli_command(
                self.cfg,
                prompt_text=prompt_text,
                prompt_file=prompt_file,
                image_file=image_file,
                output_file=output_file,
            )

            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE if stdin_text is not None else None,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Configured brain CLI {argv[0]!r} not found in PATH. "
                    f"Install it or switch brain.type in config."
                ) from exc

            stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(stdin_bytes),
                    timeout=self.cfg.timeout_sec,
                )
            except TimeoutError:
                proc.kill()
                await proc.wait()
                return None

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if reads_output_file and output_file.exists():
                raw = output_file.read_text(encoding="utf-8", errors="replace")
            else:
                raw = stdout_b.decode("utf-8", errors="replace")
            if not raw.strip() and stderr_b:
                raw = stderr_b.decode("utf-8", errors="replace")

            return parse_strategy_plan(raw, fallback_goal=current_goal, latency_ms=latency_ms)
