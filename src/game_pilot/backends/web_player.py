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

# Injected into every frame & child iframe before game code runs so `backend.time_scale < 1.0`
# smoothly slows down requestAnimationFrame / performance.now / Date.now (for Emscripten WASM
# and JS canvas games) without slowing initial page boot (activated via __gpSetTimeScale).
_TIME_SCALE_INIT_SCRIPT = r"""
(() => {
  if (window.__gpClockInstalled) return;
  window.__gpClockInstalled = true;

  const origPerfNow = performance.now.bind(performance);
  const origDateNow = Date.now.bind(Date);
  const origRAF = window.requestAnimationFrame.bind(window);
  const origCancelRAF = window.cancelAnimationFrame.bind(window);

  let scale = 1.0;
  let lastRealPerf = origPerfNow();
  let virtualPerf = lastRealPerf;
  let lastRealDate = origDateNow();
  let virtualDate = lastRealDate;

  function syncClocks() {
    const rp = origPerfNow();
    const dp = Math.max(0, rp - lastRealPerf);
    virtualPerf += dp * scale;
    lastRealPerf = rp;

    const rd = origDateNow();
    const dd = Math.max(0, rd - lastRealDate);
    virtualDate += dd * scale;
    lastRealDate = rd;
  }

  performance.now = function() {
    syncClocks();
    return virtualPerf;
  };

  Date.now = function() {
    syncClocks();
    return Math.floor(virtualDate);
  };

  let nextId = 1;
  const pending = new Map();
  let acc = 0.0;
  let pumping = false;

  function pump(_realTs) {
    syncClocks();
    if (pending.size === 0) {
      pumping = false;
      return;
    }
    acc += scale;
    if (acc >= 1.0 - 1e-6) {
      acc -= 1.0;
      if (acc > 1.0) acc = 0.0;
      const batch = Array.from(pending.entries());
      pending.clear();
      for (const [, cb] of batch) {
        try {
          cb(virtualPerf);
        } catch (err) {
          setTimeout(() => { throw err; }, 0);
        }
      }
    }
    if (pending.size > 0) {
      origRAF(pump);
    } else {
      pumping = false;
    }
  }

  window.requestAnimationFrame = function(cb) {
    const id = nextId++;
    pending.set(id, cb);
    if (!pumping) {
      pumping = true;
      origRAF(pump);
    }
    return id;
  };

  window.cancelAnimationFrame = function(id) {
    pending.delete(id);
    return origCancelRAF(id);
  };

  window.__gpSetTimeScale = function(nextScale) {
    syncClocks();
    const s = Number(nextScale);
    scale = (Number.isFinite(s) && s > 0) ? Math.max(0.05, Math.min(4.0, s)) : 1.0;
    acc = 0.0;
    return scale;
  };

  window.__gpGetTimeScale = function() { return scale; };
})();
"""


class WebPlayerBackend(GameBackend):
    """Drives a gizlet.io/play/... web cartridge inside headless Chromium via Playwright.

    Zero focus stealing, cross-platform, and ready to test immediately against live
    WASM games (Elements, Fishon, Dungeon Six, Sunskip Tennis, Baseline Atlas, etc.).
    Supports `backend.time_scale < 1.0` slow-motion AI play with automatic FFmpeg
    time-remapping back to smooth 1.0x real-time H.264 MP4 output.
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
        self._pulsing_keys: set[str] = set()
        self._tap_tasks: set[asyncio.Task[None]] = set()
        self._seq = 0
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._capture_output_path: Path | None = None
        self._screencast_frames = 0
        self._screencast_active = False
        self._capture_task: asyncio.Task[None] | None = None
        self._latest_frame: FramePacket | None = None
        self._frame_event = asyncio.Event()
        self._active_time_scale: float = 1.0

    async def _apply_time_scale_all_frames(self, scale: float) -> int:
        if self._page is None:
            return 0
        applied = 0
        for frame in self._page.frames:
            with contextlib.suppress(Exception):
                ok = await frame.evaluate(
                    "(s) => typeof window.__gpSetTimeScale === 'function' "
                    "? window.__gpSetTimeScale(s) : null",
                    scale,
                )
                if ok is not None:
                    applied += 1
        self._active_time_scale = scale if applied > 0 else 1.0
        return applied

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
                "--mute-audio",
            ],
        }
        if self.cfg.chrome_path and Path(self.cfg.chrome_path).exists():
            launch_kwargs["executable_path"] = self.cfg.chrome_path
        self._browser = await self._pw.chromium.launch(**launch_kwargs)
        self._context = await self._browser.new_context(
            viewport={"width": 640, "height": 760},
            device_scale_factor=1,
        )
        if self.cfg.time_scale and abs(float(self.cfg.time_scale) - 1.0) > 1e-3:
            await self._context.add_init_script(_TIME_SCALE_INIT_SCRIPT)

        self._page = await self._context.new_page()
        await self._page.goto(self.cfg.url, wait_until="domcontentloaded", timeout=60000)

        # Wait for Gizlet web player iframe status indicator to hide (fast if absent).
        with contextlib.suppress(Exception):
            await self._page.wait_for_function(
                "() => { const el = document.getElementById('status'); return !el || el.hidden; }",
                timeout=65000,
            )
        if self.cfg.boot_wait_sec > 0:
            await asyncio.sleep(self.cfg.boot_wait_sec)

        # Optional initial A taps to get past title/character screens at normal 1.0x speed.
        for _ in range(max(0, int(self.cfg.boot_taps_a))):
            await self._page.keyboard.down("KeyK")
            await asyncio.sleep(0.13)
            await self._page.keyboard.up("KeyK")
            await asyncio.sleep(1.0)

        # Engage slow-motion virtual clock across page & child game iframes once in-game.
        if self.cfg.time_scale and abs(float(self.cfg.time_scale) - 1.0) > 1e-3:
            await self._apply_time_scale_all_frames(float(self.cfg.time_scale))

        screen = self._page.locator("section.screen")
        if await screen.count() == 0:
            screen = self._page.locator("canvas").first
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

        # When running in slow-mo (e.g. time_scale=0.30), remap wall-clock PTS back to
        # smooth 1.0x real-time playback speed: setpts=(PTS-STARTPTS)*time_scale, and
        # emit CFR at the resulting effective frame rate (up to 60 fps) so no captured
        # slow-mo frames are quantized down to ffmpeg's 25 fps image2pipe default.
        scale = self._active_time_scale
        out_fps = min(60, max(24, int(round(max(5, int(self.cfg.stream_fps)) / max(0.1, scale)))))
        vf_parts: list[str] = [
            f"setpts=(PTS-STARTPTS)*{scale:.6f}",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        ]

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
            "cfr",
            "-r",
            str(out_fps),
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
            "time_scale": scale,
            "playback_speedup": round(1.0 / scale, 2),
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
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    if not proc.stdin.closed:
                        proc.stdin.flush()
                        proc.stdin.close()
                # Detach closed stdin before communicate() so Python does not raise
                # ValueError("flush of closed file") and prematurely SIGKILL ffmpeg
                # before it writes the MP4 moov atom.
                proc.stdin = None
            try:
                _, stderr_bytes = proc.communicate(timeout=25)
                err_text = (stderr_bytes or b"").decode("utf-8", errors="ignore").strip()
            except Exception:
                proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
        out_path = self._capture_output_path
        self._capture_output_path = None
        ok = out_path is not None and out_path.exists() and out_path.stat().st_size > 0
        res: dict[str, Any] = {
            "supported": ok,
            "frames": self._screencast_frames,
            "time_scale": self._active_time_scale,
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
        if key in self._pulsing_keys:
            return
        self._pulsing_keys.add(key)
        # Stretch button hold duration proportionally in slow-mo so the game sees the same
        # virtual hold duration as at 1.0x!
        scaled_s = max(0.05, (hold_ms / 1000.0) / max(0.1, self._active_time_scale))
        try:
            await self._page.keyboard.down(key)
            await asyncio.sleep(min(3.0, scaled_s))
        finally:
            self._pulsing_keys.discard(key)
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
