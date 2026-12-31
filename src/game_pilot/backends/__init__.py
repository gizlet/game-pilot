"""Abstract game backend interface shared by GizletBridge, GZFR headless, and WebPlayer."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from game_pilot.types import FramePacket, GamepadState


class GameBackend(ABC):
    """Uniform async control & video stream backend."""

    @abstractmethod
    async def start(self) -> None:
        """Launch or attach to the target game without stealing foreground focus."""

    @abstractmethod
    async def stop(self) -> None:
        """Release inputs, stop recording if active, and clean up the game session."""

    @abstractmethod
    async def next_frame(self, timeout_sec: float = 5.0) -> FramePacket:
        """Return the freshest available video frame (dropping stale queued frames)."""

    @abstractmethod
    async def send_state(self, state: GamepadState) -> None:
        """Apply a logical Gizlet gamepad state immediately (non-blocking)."""

    async def send_action(self, state: GamepadState, hold_ms: int = 0) -> None:
        """Apply a timed action (default falls back to send_state)."""
        await self.send_state(state)

    async def start_capture(self, output_path: Path) -> dict[str, Any]:
        """Start background 60fps video+audio recording if supported by the backend."""
        return {"supported": False, "path": str(output_path)}

    async def stop_capture(self) -> dict[str, Any]:
        """Stop background recording and return artifact metadata."""
        return {"supported": False}
