"""Session telemetry recorder, journal writer, contact sheet builder, and FFmpeg clip exporter."""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from game_pilot.config import OutputConfig
from game_pilot.types import GamepadState, HighlightEvent


class RunRecorder:
    """Writes structured run artifacts ready for nana-studio or any video editing workflow."""

    def __init__(self, output_cfg: OutputConfig, game_name: str) -> None:
        self.cfg = output_cfg
        self.game_name = game_name
        self.dir = Path(output_cfg.dir).expanduser().resolve()
        self.keyframes_dir = self.dir / "keyframes"
        self.dir.mkdir(parents=True, exist_ok=True)
        if output_cfg.save_keyframes:
            self.keyframes_dir.mkdir(parents=True, exist_ok=True)

        self._inputs_f = (self.dir / "inputs.jsonl").open("w", encoding="utf-8")
        self._trace_f = (self.dir / "trace.jsonl").open("w", encoding="utf-8")
        self._highlights_f = (self.dir / "highlights.jsonl").open("w", encoding="utf-8")
        self._journal_entries: list[tuple[float, str]] = []
        self._keyframe_paths: list[tuple[str, Path]] = []

    @property
    def raw_capture_path(self) -> Path:
        return self.dir / "raw_capture.mp4"

    def record_input(self, t_sec: float, frame_seq: int, state: GamepadState, source: str) -> None:
        row = {
            "t_sec": round(t_sec, 4),
            "t_ms": int(round(t_sec * 1000.0)),
            "frame_seq": frame_seq,
            "source": source,
            **state.to_bridge_payload(),
        }
        self._inputs_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._inputs_f.flush()

    def record_trace(self, entry: dict[str, Any]) -> None:
        self._trace_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._trace_f.flush()

    def record_highlight(self, ev: HighlightEvent) -> None:
        self._highlights_f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")
        self._highlights_f.flush()

    def record_journal(self, t_sec: float, note: str) -> None:
        text = note.strip()
        if text:
            self._journal_entries.append((t_sec, text))

    def maybe_save_keyframe(self, tick: int, t_sec: float, label: str, image: Image.Image) -> None:
        if not self.cfg.save_keyframes:
            return
        if tick % max(1, self.cfg.keyframe_every_n) != 0:
            return
        if len(self._keyframe_paths) >= self.cfg.max_contact_frames:
            return
        safe_label = "".join(c if c.isalnum() or c in "_-" else "_" for c in label)[:28]
        p = self.keyframes_dir / f"k_{tick:04d}_{t_sec:05.1f}s_{safe_label}.jpg"
        image.convert("RGB").save(p, "JPEG", quality=82, optimize=True)
        self._keyframe_paths.append((f"{t_sec:.1f}s {label}", p))

    def finalize(self, meta: dict[str, Any]) -> Path:
        self._inputs_f.close()
        self._trace_f.close()
        self._highlights_f.close()

        # Write meta.json
        (self.dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Write human-readable journal.md for video scripting
        lines = [
            f"# {self.game_name} — AI 试玩日记",
            "",
            f"- 后端：`{meta.get('backend')}`",
            f"- 总时长：`{meta.get('duration_sec')}s` · 总决策数：`{meta.get('ticks')}` "
            f"· 有效频率：`{meta.get('effective_hz')} Hz`",
            f"- 小脑中位延迟：`{meta.get('median_reflex_ms')} ms`",
            "",
            "## 实玩观察与高光笔记",
            "",
        ]
        if self._journal_entries:
            for t_sec, note in self._journal_entries:
                lines.append(f"- **[{t_sec:05.1f}s]** {note}")
        else:
            lines.append("- （本次为纯小脑试玩，未启用 System-2 笔记记录）")
        (self.dir / "journal.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Build compact JPEG contact sheet
        if self._keyframe_paths:
            cols = 4
            rows = (len(self._keyframe_paths) + cols - 1) // cols
            tw, th = 320, 260
            sheet = Image.new("RGB", (cols * tw, rows * th), (15, 15, 22))
            draw = ImageDraw.Draw(sheet)
            for idx, (caption, p) in enumerate(self._keyframe_paths):
                im = Image.open(p).convert("RGB")
                im.thumbnail((tw - 8, th - 22), Image.Resampling.BILINEAR)
                cx = (idx % cols) * tw + 4
                cy = (idx // cols) * th + 20
                sheet.paste(im, (cx, cy))
                draw.text((cx + 4, cy - 16), caption[:34], fill=(255, 230, 90))
            sheet.save(self.dir / "contact_sheet.jpg", "JPEG", quality=80, optimize=True)

        return self.dir


def export_highlight_clips(
    run_dir: str | Path,
    *,
    video_path: str | Path | None = None,
    pre_sec: float = 3.0,
    post_sec: float = 4.0,
) -> list[Path]:
    """Slice captured MP4 around every timestamp in highlights.jsonl using ffmpeg."""
    rdir = Path(run_dir).expanduser().resolve()
    if video_path:
        src_video = Path(video_path).expanduser().resolve()
    elif (rdir / "bridge_capture" / "video.mp4").exists():
        src_video = rdir / "bridge_capture" / "video.mp4"
    else:
        src_video = rdir / "raw_capture.mp4"
    hl_file = rdir / "highlights.jsonl"
    if not src_video.exists():
        raise FileNotFoundError(f"Capture video not found: {src_video}")
    if not hl_file.exists():
        raise FileNotFoundError(f"highlights.jsonl not found: {hl_file}")

    clips_dir = rdir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    for idx, line in enumerate(hl_file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        ev = json.loads(line)
        t0 = max(0.0, float(ev["t_sec"]) - pre_sec)
        dur = pre_sec + post_sec
        tag = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(ev.get("tag", "clip")))
        out = clips_dir / f"clip_{idx:02d}_{tag}_{t0:.1f}s.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{t0:.3f}",
                "-i",
                str(src_video),
                "-t",
                f"{dur:.3f}",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
        exported.append(out)
    return exported
