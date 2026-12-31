"""Headless Chromium WebPlayer backend for playing gizlet.io/play/... in the background."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from PIL import Image

from game_pilot.backends import GameBackend
from game_pilot.config import BackendConfig
from game_pilot.types import Button, FramePacket, GamepadState

# Default Gizlet InputMapping keyboard bindings (gizlet/macos InputMapping.defaults).
BUTTON_TO_KEY: dict[str, str] = {
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "a": "KeyK",
    "b": "KeyJ",
    "x": "KeyI",
    "y": "KeyU",
    "l1": "KeyQ",
    "r1": "KeyE",
    "l2": "KeyZ",
    "r2": "KeyC",
    "select": "KeyO",
    "start": "KeyP",
}


class WebPlayerBackend(GameBackend):
    """Drives a gizlet.io/play/... web cartridge inside headless Chromium via Playwright.

    Zero focus stealing, cross-platform, and ready to test immediately against live
    WASM games (Elements, Fishon, Dungeon Six, Sunskip Tennis, Baseline Atlas, etc.).
    Supports real-time MP4 recording via Chromium CDP `Page.startScreencast` -> system `ffmpeg`.
    """

    def __init__(self, config: BackendConfig) -> None:
        self.cfg = config
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._cdp: Any = None
        self._clip: dict[str, float] | None = None
        self._held_keys: set[str] = set()
        self._tap_tasks: set[asyncio.Task[None]] = set()
        self._seq = 0
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._capture_output_path: Path | None = None
        self._screencast_frames = 0
        self._screencast_active = False
        self._capture_task: asyncio.Task[None] | None = None
        self._latest_frame: FramePacket | None = None
        self._frame_event = asyncio.Event()

    async def start(self) -> None:
        if not self.cfg.url:
            raise ValueError("web-player backend requires backend.url")
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "playwright is required for backend.type=web-player "
                "(install with `uv pip install -e '.[web]'`)."
            ) from exc

        self._pw = await async_playwright().start()
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": [
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--autoplay-policy=no-user-gesture-required",
            ],
        }
        if self.cfg.chrome_path and Path(self.cfg.chrome_path).exists():
            launch_kwargs["executable_path"] = self.cfg.chrome_path
        self._browser = await self._pw.chromium.launch(**launch_kwargs)
        self._context = await self._browser.new_context(
            viewport={"width": 640, "height": 760},
            device_scale_factor=1,
        )
        self._page = await self._context.new_page()
        await self._page.goto(self.cfg.url, wait_until="domcontentloaded", timeout=30000)

        # Wait for Gizlet web player iframe status indicator to hide (WASM can take 30-60s).
        with contextlib.suppress(Exception):
            await self._page.wait_for_function(
                "() => { const el = document.getElementById('status'); return el && el.hidden; }",
                timeout=65000,
            )
        if self.cfg.boot_wait_sec > 0:
            await asyncio.sleep(self.cfg.boot_wait_sec)

        # Optional initial A taps to get past title/character screens if configured.
        for _ in range(max(0, int(self.cfg.boot_taps_a))):
            await self._page.keyboard.down("KeyK")
            await asyncio.sleep(0.13)
            await self._page.keyboard.up("KeyK")
            await asyncio.sleep(1.0)

        screen = self._page.locator("section.screen")
        if await screen.count() > 0:
            box = await screen.bounding_box()
            if box:
                self._clip = {
                    "x": float(box["x"]),
                    "y": float(box["y"]),
                    "width": float(box["width"]),
                    "height": float(box["height"]),
                    "scale": 1.0,
                }
        self._cdp = await self._context.new_cdp_session(self._page)

    async def start_capture(self, output_path: Path) -> dict[str, Any]:
        if not self.cfg.capture_video or self._cdp is None:
            return {"supported": False}
        if shutil.which("ffmpeg") is None:
            return {"supported": False, "error": "ffmpeg not found in PATH"}

        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = output_path.resolve()

        vf_parts: list[str] = ["scale=trunc(iw/2)*2:trunc(ih/2)*2"]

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
            ",".join(vf_parts),
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        self._ffmpeg_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._capture_output_path = out_path
        self._screencast_frames = 0
        self._screencast_active = True
        self._capture_task = asyncio.create_task(
            self._capture_loop(), name="web-player-capture"
        )
        return {
            "supported": True,
            "mode": "cdp_screenshot_ffmpeg",
            "video_path": str(out_path),
        }

    async def _grab_cdp_frame(self, timeout_sec: float = 5.0) -> FramePacket:
        assert self._cdp is not None
        params: dict[str, Any] = {"format": "jpeg", "quality": 85}
        if self._clip is not None:
            params["clip"] = self._clip
        res = await asyncio.wait_for(
            self._cdp.send("Page.captureScreenshot", params), timeout=timeout_sec
        )
        jpeg = base64.b64decode(res["data"])
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        self._seq += 1
        return FramePacket(
            seq=self._seq,
            timestamp_ms=int(time.time() * 1000),
            image=img,
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg,
        )

    async def _capture_loop(self) -> None:
        target_interval = 1.0 / max(5, min(30, int(self.cfg.stream_fps)))
        while self._screencast_active and self._cdp is not None:
            t0 = time.perf_counter()
            try:
                pkt = await self._grab_cdp_frame(timeout_sec=3.0)
                self._latest_frame = pkt
                self._frame_event.set()
                proc = self._ffmpeg_proc
                if proc is not None and proc.stdin is not None and not proc.stdin.closed:
                    if pkt.jpeg_bytes:
                        proc.stdin.write(pkt.jpeg_bytes)
                        proc.stdin.flush()
                        self._screencast_frames += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.05)
                continue
            rem = target_interval - (time.perf_counter() - t0)
            if rem > 0.002:
                await asyncio.sleep(rem)

    async def stop_capture(self) -> dict[str, Any]:
        if not self._screencast_active and self._ffmpeg_proc is None:
            return {"supported": False}
        self._screencast_active = False
        if self._capture_task is not None:
            self._capture_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._capture_task
            self._capture_task = None
        proc = self._ffmpeg_proc
        self._ffmpeg_proc = None
        err_text = ""
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.closed:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            try:
                _, stderr_bytes = proc.communicate(timeout=15)
                err_text = stderr_bytes.decode("utf-8", errors="ignore").strip()
            except Exception:
                proc.kill()
        out_path = self._capture_output_path
        self._capture_output_path = None
        ok = out_path is not None and out_path.exists() and out_path.stat().st_size > 0
        res: dict[str, Any] = {
            "supported": ok,
            "frames": self._screencast_frames,
            "video_path": str(out_path) if out_path else "",
            "bytes": out_path.stat().st_size if ok and out_path else 0,
        }
        if err_text:
            res["ffmpeg_stderr"] = err_text
        return res

    async def next_frame(self, timeout_sec: float = 5.0) -> FramePacket:
        if self._screencast_active:
            if self._frame_event.is_set() and self._latest_frame is not None:
                self._frame_event.clear()
                return self._latest_frame
            try:
                await asyncio.wait_for(self._frame_event.wait(), timeout=min(1.0, timeout_sec))
                self._frame_event.clear()
                if self._latest_frame is not None:
                    return self._latest_frame
            except TimeoutError:
                pass
        return await self._grab_cdp_frame(timeout_sec=timeout_sec)

    async def _pulse_key_async(self, key: str, hold_ms: int) -> None:
        assert self._page is not None
        try:
            await self._page.keyboard.down(key)
            await asyncio.sleep(max(0.05, hold_ms / 1000.0))
        finally:
            if key not in self._held_keys:
                with contextlib.suppress(Exception):
                    await self._page.keyboard.up(key)

    async def send_state(self, state: GamepadState) -> None:
        assert self._page is not None
        desired_keys: set[str] = set()
        for btn_name in state.buttons:
            norm = Button.from_name(btn_name).wire_name
            if norm in BUTTON_TO_KEY:
                desired_keys.add(BUTTON_TO_KEY[norm])

        # Translate left stick into d-pad keys for web games without native virtual stick.
        lx, ly = state.left_stick
        if lx < -0.35:
            desired_keys.add("ArrowLeft")
        elif lx > 0.35:
            desired_keys.add("ArrowRight")
        if ly < -0.35:
            desired_keys.add("ArrowUp")
        elif ly > 0.35:
            desired_keys.add("ArrowDown")

        # Release keys no longer held.
        for key in list(self._held_keys - desired_keys):
            await self._page.keyboard.up(key)
            self._held_keys.discard(key)

        # Press newly held keys (non-blocking).
        for key in desired_keys - self._held_keys:
            await self._page.keyboard.down(key)
            self._held_keys.add(key)

        # Fire one-shot presses asynchronously so they NEVER stall the inference loop!
        for btn_name in state.presses:
            norm = Button.from_name(btn_name).wire_name
            key = BUTTON_TO_KEY.get(norm)
            if key and key not in desired_keys:
                task = asyncio.create_task(self._pulse_key_async(key, 85))
                self._tap_tasks.add(task)
                task.add_done_callback(self._tap_tasks.discard)

    async def send_action(self, state: GamepadState, hold_ms: int = 0) -> None:
        if hold_ms <= 0:
            await self.send_state(state)
            return
        # Hold non-press buttons continuously; pulse press buttons asynchronously for hold_ms.
        press_set = {Button.from_name(b).wire_name for b in state.presses}
        hold_only = [
            b for b in state.buttons if Button.from_name(b).wire_name not in press_set
        ]
        await self.send_state(
            GamepadState(
                buttons=hold_only,
                presses=[],
                left_stick=state.left_stick,
                right_stick=state.right_stick,
                triggers=state.triggers,
                ttl_ms=state.ttl_ms,
            )
        )
        for btn in press_set:
            key = BUTTON_TO_KEY.get(btn)
            if key:
                task = asyncio.create_task(self._pulse_key_async(key, hold_ms))
                self._tap_tasks.add(task)
                task.add_done_callback(self._tap_tasks.discard)

    async def stop(self) -> None:
        await self.stop_capture()
        for task in list(self._tap_tasks):
            task.cancel()
        self._tap_tasks.clear()
        if self._page is not None:
            for key in list(self._held_keys):
                with contextlib.suppress(Exception):
                    await self._page.keyboard.up(key)
            self._held_keys.clear()
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.close()
            self._context = None
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        if self._pw is not None:
            with contextlib.suppress(Exception):
                await self._pw.stop()
            self._pw = None
