"""Sub-millisecond pure-NumPy visual sentinel for stuck & scene-change detection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from game_pilot.config import SentinelConfig


@dataclass(slots=True)
class SentinelReport:
    diff_score: float
    is_stuck: bool
    stuck_for_sec: float
    scene_changed: bool


class VisualSentinel:
    """Computes 64x48 grayscale frame differences in <0.5ms with zero AI overhead."""

    def __init__(self, config: SentinelConfig) -> None:
        self.cfg = config
        self._prev_gray: np.ndarray | None = None
        self._stuck_since: float | None = None

    def observe(self, image: Image.Image, now_sec: float) -> SentinelReport:
        tiny = image.convert("L").resize((64, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(tiny, dtype=np.float32)

        if self._prev_gray is None:
            self._prev_gray = arr
            return SentinelReport(
                diff_score=0.0,
                is_stuck=False,
                stuck_for_sec=0.0,
                scene_changed=False,
            )

        diff = float(np.mean(np.abs(arr - self._prev_gray)))
        self._prev_gray = arr

        scene_changed = diff >= self.cfg.scene_change_threshold
        if diff <= self.cfg.stuck_threshold:
            if self._stuck_since is None:
                self._stuck_since = now_sec
            stuck_for = now_sec - self._stuck_since
        else:
            self._stuck_since = None
            stuck_for = 0.0

        return SentinelReport(
            diff_score=round(diff, 2),
            is_stuck=stuck_for >= self.cfg.stuck_sec,
            stuck_for_sec=round(stuck_for, 2),
            scene_changed=scene_changed,
        )

    def reset_stuck(self) -> None:
        self._stuck_since = None
