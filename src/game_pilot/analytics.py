"""Quantitative visual, color, motion, and input-focus mathematical analysis for game-pilot.

Computes objective metrics from recorded MP4 footage + inputs.jsonl + trace.jsonl and emits
a structured JSON payload compatible with Gizlet Store's `deep_ai` review track (`meta`).
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _shannon_entropy(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    if p.size == 0:
        return 0.0
    val = float(-np.sum(p * np.log2(p)))
    return 0.0 if abs(val) < 1e-12 else val


def _colorfulness_hasler_susstrunk(rgb: np.ndarray) -> float:
    """Hasler & Süsstrunk (2003) perceptual colorfulness metric M."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_root = math.sqrt(float(np.var(rg) + np.var(yb)))
    mean_root = math.sqrt(float(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    return std_root + 0.3 * mean_root


def _laplacian_sharpness(gray: np.ndarray) -> float:
    """Variance of discrete 2D Laplacian (higher = crisper edges/UI text)."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _hsv_metrics(rgb: np.ndarray) -> tuple[float, float, float]:
    """Return (mean_saturation, p90_saturation, hue_entropy_bits) on chromatic pixels."""
    arr = rgb.astype(np.float32) / 255.0
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    mean_sat = float(np.mean(sat))
    p90_sat = float(np.percentile(sat, 90))

    # Compute hue (0..360) only for sufficiently chromatic pixels to avoid gray noise.
    mask = (sat > 0.15) & (cmax > 0.15) & (delta > 1e-5)
    if int(np.sum(mask)) < 32:
        return mean_sat, p90_sat, 0.0

    r, g, b = arr[:, :, 0][mask], arr[:, :, 1][mask], arr[:, :, 2][mask]
    d = delta[mask]
    cm = cmax[mask]
    hue = np.zeros_like(d)
    r_eq = cm == r
    g_eq = (~r_eq) & (cm == g)
    b_eq = (~r_eq) & (~g_eq)
    hue[r_eq] = (60.0 * (((g[r_eq] - b[r_eq]) / d[r_eq]) % 6.0)) % 360.0
    hue[g_eq] = (60.0 * (((b[g_eq] - r[g_eq]) / d[g_eq]) + 2.0)) % 360.0
    hue[b_eq] = (60.0 * (((r[b_eq] - g[b_eq]) / d[b_eq]) + 4.0)) % 360.0
    hist, _ = np.histogram(hue, bins=18, range=(0.0, 360.0))
    probs = hist.astype(np.float64) / max(1, int(hist.sum()))
    return mean_sat, p90_sat, _shannon_entropy(probs)


def _sample_video_frames(
    video_path: Path, sample_fps: float = 2.0, max_frames: int = 80
) -> list[np.ndarray]:
    """Extract evenly spaced RGB frames from video_path via ffmpeg into a temp dir."""
    with tempfile.TemporaryDirectory(prefix="gp_ana_") as tmp:
        out_pat = str(Path(tmp) / "f_%04d.jpg")
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps:.3f},scale=320:-2",
            "-frames:v",
            str(max_frames),
            "-q:v",
            "3",
            out_pat,
        ]
        subprocess.run(cmd, check=True)
        frames: list[np.ndarray] = []
        for p in sorted(Path(tmp).glob("f_*.jpg")):
            frames.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
        return frames


def _probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,bit_rate",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {}
    streams = (json.loads(res.stdout) or {}).get("streams") or []
    if not streams:
        return {}
    s = streams[0]
    avg_fr = str(s.get("avg_frame_rate", "0/1"))
    fps = 0.0
    if "/" in avg_fr:
        num, den = avg_fr.split("/", 1)
        if float(den) > 0:
            fps = float(num) / float(den)
    return {
        "codec": s.get("codec_name"),
        "width": int(s.get("width") or 0),
        "height": int(s.get("height") or 0),
        "fps": round(fps, 2),
        "nb_frames": int(s.get("nb_frames") or 0),
        "duration_sec": round(float(s.get("duration") or 0.0), 2),
        "bitrate_kbps": round(float(s.get("bit_rate") or 0.0) / 1000.0, 1),
    }


def analyze_run(run_dir: str | Path, *, video_path: str | Path | None = None) -> dict[str, Any]:
    """Run full visual/color/motion/control mathematical analysis on a game-pilot session."""
    rdir = Path(run_dir).expanduser().resolve()
    if video_path:
        vpath = Path(video_path).expanduser().resolve()
    elif (rdir / "bridge_capture" / "video.mp4").exists():
        vpath = rdir / "bridge_capture" / "video.mp4"
    elif (rdir / "raw_capture.mp4").exists():
        vpath = rdir / "raw_capture.mp4"
    else:
        vpath = None

    meta = (
        json.loads((rdir / "meta.json").read_text(encoding="utf-8"))
        if (rdir / "meta.json").exists()
        else {}
    )

    frames: list[np.ndarray] = []
    video_info: dict[str, Any] = {}
    if vpath is not None and vpath.exists():
        video_info = _probe_video(vpath)
        frames = _sample_video_frames(vpath, sample_fps=2.0, max_frames=80)
    elif (rdir / "keyframes").is_dir():
        for p in sorted((rdir / "keyframes").glob("*.jpg"))[:40]:
            frames.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))

    # 1. Visual & Color Mathematics
    colorfulness_vals: list[float] = []
    luma_mean_vals: list[float] = []
    luma_rms_contrast: list[float] = []
    sharpness_vals: list[float] = []
    spatial_entropy_vals: list[float] = []
    sat_mean_vals: list[float] = []
    sat_p90_vals: list[float] = []
    hue_ent_vals: list[float] = []
    motion_deltas: list[float] = []

    prev_gray: np.ndarray | None = None
    for rgb in frames:
        gray = (
            0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        ).astype(np.float32)
        colorfulness_vals.append(_colorfulness_hasler_susstrunk(rgb))
        luma_mean_vals.append(float(np.mean(gray)))
        luma_rms_contrast.append(float(np.std(gray)))
        sharpness_vals.append(_laplacian_sharpness(gray))
        hist, _ = np.histogram(gray, bins=64, range=(0.0, 256.0))
        spatial_entropy_vals.append(
            _shannon_entropy(hist.astype(np.float64) / max(1, int(hist.sum())))
        )
        ms, ps, he = _hsv_metrics(rgb)
        sat_mean_vals.append(ms)
        sat_p90_vals.append(ps)
        hue_ent_vals.append(he)
        if prev_gray is not None and prev_gray.shape == gray.shape:
            motion_deltas.append(float(np.mean(np.abs(gray - prev_gray))))
        prev_gray = gray

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 2) if xs else 0.0

    # Active-motion ratio: fraction of sampled frame intervals with noticeable visual change (>1.5)
    active_motion_ratio = (
        round(sum(1 for d in motion_deltas if d > 1.5) / len(motion_deltas), 3)
        if motion_deltas
        else 0.0
    )

    # 2. Control Focus & Input Cadence Mathematics
    inputs_file = rdir / "inputs.jsonl"
    input_rows: list[dict[str, Any]] = []
    if inputs_file.exists():
        for line in inputs_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                input_rows.append(json.loads(line))

    action_counter: Counter[str] = Counter()
    active_inputs = 0
    for row in input_rows:
        btns = tuple(sorted(row.get("buttons") or []))
        if btns:
            active_inputs += 1
        key = "+".join(btns) if btns else "IDLE"
        action_counter[key] += 1

    total_inputs = len(input_rows)
    act_probs = np.array(list(action_counter.values()), dtype=np.float64)
    act_probs = act_probs / max(1.0, float(act_probs.sum()))
    action_entropy = round(_shannon_entropy(act_probs), 3)
    max_possible_ent = math.log2(max(2, len(action_counter)))
    action_diversity_norm = round(action_entropy / max_possible_ent, 3) if total_inputs else 0.0

    duration_s = float(meta.get("duration_sec") or video_info.get("duration_sec") or 1.0)
    apm = round((active_inputs / max(0.5, duration_s)) * 60.0, 1)

    # Focus / Engagement Index (0..100): blends active visual flow, input cadence, and diversity
    motion_score = min(1.0, _mean(motion_deltas) / 14.0)
    cadence_score = min(1.0, apm / 90.0)
    diversity_score = min(1.0, action_diversity_norm)
    focus_index = round(
        100.0 * (0.45 * motion_score + 0.30 * cadence_score + 0.25 * diversity_score), 1
    )

    report = {
        "game": meta.get("game", rdir.name),
        "video": video_info,
        "frames_analyzed": len(frames),
        "visual_math": {
            "colorfulness_hasler_m": _mean(colorfulness_vals),
            "hue_entropy_bits": _mean(hue_ent_vals),
            "saturation_mean": round(float(np.mean(sat_mean_vals)), 3) if sat_mean_vals else 0.0,
            "saturation_p90": round(float(np.mean(sat_p90_vals)), 3) if sat_p90_vals else 0.0,
            "luminance_mean": _mean(luma_mean_vals),
            "rms_contrast": _mean(luma_rms_contrast),
            "laplacian_sharpness": _mean(sharpness_vals),
            "spatial_entropy_bits": _mean(spatial_entropy_vals),
            "temporal_motion_flux": _mean(motion_deltas),
            "active_motion_ratio": active_motion_ratio,
        },
        "control_math": {
            "total_input_ticks": total_inputs,
            "active_input_ratio": round(active_inputs / max(1, total_inputs), 3),
            "actions_per_minute": apm,
            "distinct_combos": len(action_counter),
            "action_entropy_bits": action_entropy,
            "action_diversity_norm": action_diversity_norm,
            "engagement_focus_index": focus_index,
            "top_actions": dict(action_counter.most_common(6)),
        },
    }

    (rdir / "analytics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
