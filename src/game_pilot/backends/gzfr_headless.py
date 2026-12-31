"""Direct headless gizlet-game-host runner using GZVI v1 + GZFR v1 (zero window, zero TCC)."""
from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from game_pilot.backends import GameBackend
from game_pilot.config import BackendConfig
from game_pilot.protocols.gzfr import read_gzfr_frame_async
from game_pilot.protocols.gzvi import GzviWriter
from game_pilot.types import FramePacket, GamepadState


class GzfrHeadlessBackend(GameBackend):
    """Spawns `gizlet-game-host <cartridge.wasm>` with `GIZLET_HEADLESS=1`.

    - Writes logical controls directly into a 136-byte `GZVI` v1 seqlock file
      (`GIZLET_VIRTUAL_INPUT`).
    - Reads 32-byte `GZFR` v1 headers + raw RGBA8 frames from stdout (`GIZLET_FRAME_OUT=-`).
    - Supports `GIZLET_TIME_SCALE` and `GIZLET_STEP_MODE=1` for slow-mo / step play.
    - Optionally pipes every RGBA frame straight into `ffmpeg` for a crisp 60fps MP4.
    """

    def __init__(self, config: BackendConfig) -> None:
        self.cfg = config
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._gzvi: GzviWriter | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._latest_frame: FramePacket | None = None
        self._frame_event = asyncio.Event()
        self._ffmpeg: subprocess.Popen[bytes] | None = None
        self._capture_path: Path | None = None

    async def start(self) -> None:
        if not self.cfg.cartridge_path:
            raise ValueError("gzfr-headless backend requires backend.cartridge_path (.wasm)")
        self._tmpdir = tempfile.TemporaryDirectory(prefix="game-pilot-gzvi-")
        gzvi_path = Path(self._tmpdir.name) / "virtual_input.gzvi"
        self._gzvi = GzviWriter(gzvi_path)

        env = os.environ.copy()
        env["GIZLET_HEADLESS"] = "1"
        env["GIZLET_BACKGROUND_MODE"] = "1"
        env["GIZLET_VIRTUAL_INPUT"] = str(gzvi_path)
        env["GIZLET_FRAME_OUT"] = "-"
        env["GIZLET_TARGET_FPS"] = str(self.cfg.target_fps)
        env["GIZLET_TIME_SCALE"] = str(self.cfg.time_scale)
        if self.cfg.step_mode:
            env["GIZLET_STEP_MODE"] = "1"

        self._proc = await asyncio.create_subprocess_exec(
            self.cfg.game_host_bin,
            self.cfg.cartridge_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        self._reader_task = asyncio.create_task(self._read_loop(), name="gzfr-frame-reader")

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            pkt = await read_gzfr_frame_async(self._proc.stdout)
            if pkt is None:
                break
            if self._ffmpeg is not None and self._ffmpeg.stdin is not None:
                try:
                    self._ffmpeg.stdin.write(pkt.image.tobytes())
                except BrokenPipeError:
                    self._ffmpeg = None
            self._latest_frame = pkt
            self._frame_event.set()

    async def next_frame(self, timeout_sec: float = 5.0) -> FramePacket:
        if self._frame_event.is_set() and self._latest_frame is not None:
            self._frame_event.clear()
            return self._latest_frame
        await asyncio.wait_for(self._frame_event.wait(), timeout=timeout_sec)
        self._frame_event.clear()
        if self._latest_frame is None:
            raise RuntimeError("GZFR headless stream ended before yielding a frame")
        return self._latest_frame

    async def send_state(self, state: GamepadState) -> None:
        if self._gzvi is None:
            raise RuntimeError("GZVI writer not initialized")
        self._gzvi.write(state)

    async def start_capture(self, output_path: Path) -> dict[str, Any]:
        # Wait for first frame so we know exact cartridge dimensions.
        first = self._latest_frame or await self.next_frame(timeout_sec=5.0)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._capture_path = output_path
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{first.width}x{first.height}",
            "-r",
            str(self.cfg.target_fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        self._ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        return {"supported": True, "path": str(output_path), "fps": self.cfg.target_fps}

    async def stop_capture(self) -> dict[str, Any]:
        if self._ffmpeg is None:
            return {"supported": False}
        proc = self._ffmpeg
        self._ffmpeg = None
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        proc.wait(timeout=15)
        return {"supported": True, "path": str(self._capture_path)}

    async def stop(self) -> None:
        with contextlib.suppress(Exception):
            await self.stop_capture()
        if self._gzvi is not None:
            self._gzvi.close()
            self._gzvi = None
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
            self._reader_task = None
        if self._proc is not None:
            if self._proc.returncode is None:
                self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                except TimeoutError:
                    self._proc.kill()
            self._proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
