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

# Injected into every frame & child iframe before game code runs so headless Chromium
# captures full-scale stereo Web Audio PCM with ZERO speaker playback and ZERO macOS TCC
# prompts. For Emscripten / raylib miniaudio games (ScriptProcessorNode), audio callbacks
# are stepped by the exact same virtual-clock accumulator (`audioAcc += scale`) as rAF,
# yielding exact 1.0x pitch, 1.0x tempo BGM, and millisecond-accurate SFX even during
# 0.30x slow-mo capture. Pure Web Audio games (AudioBufferSourceNode -> destination) fall
# back to a silent destination tap.
_AUDIO_CAPTURE_INIT_SCRIPT = r"""
(() => {
  if (window.__gpAudioHooked) return;
  window.__gpAudioHooked = true;

  const contexts = new Set();
  const tapNodes = new WeakMap();
  const chunks = [];
  let recording = false;
  let sampleRate = 48000;
  let scriptCaptured = false;
  let audioAcc = 0.0;
  let maxPeak = 0.0;
  let totalFrames = 0;

  function captureBuffer(audioBuffer) {
    const ch = Math.min(2, audioBuffer.numberOfChannels);
    const len = audioBuffer.length;
    if (len <= 0 || ch <= 0) return;
    sampleRate = audioBuffer.sampleRate || sampleRate;
    const c0 = audioBuffer.getChannelData(0);
    const c1 = ch > 1 ? audioBuffer.getChannelData(1) : c0;
    const pcm = new Int16Array(len * 2);
    for (let i = 0; i < len; i++) {
      const s0 = Math.max(-1, Math.min(1, c0[i]));
      const s1 = Math.max(-1, Math.min(1, c1[i]));
      const a0 = Math.abs(s0);
      const a1 = Math.abs(s1);
      if (a0 > maxPeak) maxPeak = a0;
      if (a1 > maxPeak) maxPeak = a1;
      pcm[i * 2] = s0 < 0 ? (s0 * 32768) | 0 : (s0 * 32767) | 0;
      pcm[i * 2 + 1] = s1 < 0 ? (s1 * 32768) | 0 : (s1 * 32767) | 0;
    }
    chunks.push(new Uint8Array(pcm.buffer));
    totalFrames += len;
  }

  function zeroBuffer(audioBuffer) {
    for (let c = 0; c < audioBuffer.numberOfChannels; c++) {
      audioBuffer.getChannelData(c).fill(0);
    }
  }

  const OrigAC = window.AudioContext || window.webkitAudioContext;
  if (OrigAC) {
    const origCSP = OrigAC.prototype.createScriptProcessor;
    const origConnect = AudioNode.prototype.connect;

    const WrappedAC = function(...args) {
      const ctx = new OrigAC(...args);
      contexts.add(ctx);
      return ctx;
    };
    WrappedAC.prototype = OrigAC.prototype;
    Object.setPrototypeOf(WrappedAC, OrigAC);
    window.AudioContext = WrappedAC;
    if (window.webkitAudioContext) window.webkitAudioContext = WrappedAC;

    function getOrCreateDestTap(ctx) {
      if (tapNodes.has(ctx)) return tapNodes.get(ctx);
      if (!origCSP) return null;
      const tap = origCSP.call(ctx, 2048, 2, 2);
      tap.__gpTapInternal = true;
      tap.onaudioprocess = function(event) {
        if (recording && !scriptCaptured) {
          captureBuffer(event.inputBuffer);
        }
        zeroBuffer(event.outputBuffer);
      };
      origConnect.call(tap, ctx.destination);
      tapNodes.set(ctx, tap);
      return tap;
    }

    if (origCSP) {
      OrigAC.prototype.createScriptProcessor = function(bufSize, inCh, outCh) {
        const node = origCSP.call(this, bufSize, inCh, outCh);
        if ((outCh === undefined || outCh > 0) && !node.__gpTapInternal) {
          scriptCaptured = true;
          let userHandler = null;
          const protoDesc =
            Object.getOwnPropertyDescriptor(Object.getPrototypeOf(node), "onaudioprocess") ||
            Object.getOwnPropertyDescriptor(ScriptProcessorNode.prototype, "onaudioprocess");

          const wrapper = function(event) {
            const scale =
              typeof window.__gpGetTimeScale === "function"
                ? window.__gpGetTimeScale()
                : 1.0;
            if (!userHandler) {
              zeroBuffer(event.outputBuffer);
              return;
            }
            if (!recording) {
              userHandler.call(node, event);
              zeroBuffer(event.outputBuffer);
              return;
            }
            audioAcc += scale;
            while (audioAcc >= 1.0 - 1e-6) {
              audioAcc -= 1.0;
              if (audioAcc > 4.0) audioAcc = 0.0;
              userHandler.call(node, event);
              captureBuffer(event.outputBuffer);
            }
            zeroBuffer(event.outputBuffer);
          };

          if (protoDesc && protoDesc.set) {
            protoDesc.set.call(node, wrapper);
            Object.defineProperty(node, "onaudioprocess", {
              configurable: true,
              get() { return userHandler; },
              set(fn) { userHandler = typeof fn === "function" ? fn : null; },
            });
          }
        }
        return node;
      };
    }

    AudioNode.prototype.connect = function(dest, ...rest) {
      if (
        !this.__gpTapInternal &&
        this.context &&
        dest === this.context.destination &&
        !scriptCaptured
      ) {
        const tap = getOrCreateDestTap(this.context);
        if (tap && this !== tap) {
          return origConnect.call(this, tap, ...rest);
        }
      }
      return origConnect.call(this, dest, ...rest);
    };
  }

  window.__gpStartAudioCapture = () => {
    chunks.length = 0;
    audioAcc = 0.0;
    maxPeak = 0.0;
    totalFrames = 0;
    recording = true;
    for (const ctx of contexts) {
      if (ctx.state !== "running") ctx.resume().catch(() => {});
    }
    return {
      contexts: contexts.size,
      mode: scriptCaptured ? "virtual_clock" : "realtime_tap",
      sampleRate,
    };
  };

  window.__gpDrainAudioChunks = () => {
    const mode = scriptCaptured ? "virtual_clock" : "realtime_tap";
    if (chunks.length === 0) {
      return { b64: "", sampleRate, channels: 2, frames: totalFrames, peak: maxPeak, mode };
    }
    let total = 0;
    for (const c of chunks) total += c.byteLength;
    const merged = new Uint8Array(total);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.byteLength;
    }
    chunks.length = 0;
    let bin = "";
    const step = 0x8000;
    for (let i = 0; i < merged.length; i += step) {
      bin += String.fromCharCode.apply(null, merged.subarray(i, i + step));
    }
    return { b64: btoa(bin), sampleRate, channels: 2, frames: totalFrames, peak: maxPeak, mode };
  };

  window.__gpStopAudioCapture = () => {
    recording = false;
    return window.__gpDrainAudioChunks();
  };
})();
"""


def _build_atempo_chain(factor: float) -> str:
    """Build an FFmpeg atempo filter chain for any speedup/slowdown factor."""
    rem = max(0.25, min(8.0, float(factor)))
    parts: list[str] = []
    while rem > 2.0 + 1e-4:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5 - 1e-4:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.6f}")
    return ",".join(parts)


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
        self._audio_drain_task: asyncio.Task[None] | None = None
        self._audio_pcm_path: Path | None = None
        self._audio_pcm_fh: Any = None
        self._audio_sample_rate: int = 48000
        self._audio_mode: str = "virtual_clock"
        self._audio_peak: float = 0.0
        self._audio_bytes: int = 0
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
        chrome_args = [
            "--use-gl=angle",
            "--use-angle=metal",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--autoplay-policy=no-user-gesture-required",
        ]
        if not self.cfg.capture_video:
            chrome_args.append("--mute-audio")
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": chrome_args,
        }
        if self.cfg.chrome_path and Path(self.cfg.chrome_path).exists():
            launch_kwargs["executable_path"] = self.cfg.chrome_path
        self._browser = await self._pw.chromium.launch(**launch_kwargs)
        vp_w, vp_h = 640, 760
        if self.cfg.window_size and "x" in self.cfg.window_size.lower():
            parts = self.cfg.window_size.lower().split("x", 1)
            with contextlib.suppress(ValueError):
                vp_w = max(320, int(parts[0].strip()))
                vp_h = max(240, int(parts[1].strip()))
        self._context = await self._browser.new_context(
            viewport={"width": vp_w, "height": vp_h},
            device_scale_factor=1,
        )
        if self.cfg.time_scale and abs(float(self.cfg.time_scale) - 1.0) > 1e-3:
            await self._context.add_init_script(_TIME_SCALE_INIT_SCRIPT)
        if self.cfg.capture_video:
            await self._context.add_init_script(_AUDIO_CAPTURE_INIT_SCRIPT)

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
        audio_info = await self._start_audio_capture(out_path)
        self._capture_task = asyncio.create_task(
            self._capture_loop(), name="web-player-capture"
        )
        return {
            "supported": True,
            "mode": "cdp_screenshot_ffmpeg",
            "time_scale": scale,
            "playback_speedup": round(1.0 / scale, 2),
            "video_path": str(out_path),
            "audio": audio_info,
        }

    async def _start_audio_capture(self, out_path: Path) -> dict[str, Any]:
        if self._page is None:
            return {"enabled": False}
        pcm_path = out_path.with_suffix(".pcm")
        self._audio_pcm_path = pcm_path
        self._audio_pcm_fh = pcm_path.open("wb")
        self._audio_sample_rate = 48000
        self._audio_mode = "virtual_clock"
        self._audio_peak = 0.0
        self._audio_bytes = 0
        contexts = 0
        for frame in self._page.frames:
            with contextlib.suppress(Exception):
                info = await frame.evaluate(
                    "() => typeof window.__gpStartAudioCapture === 'function' "
                    "? window.__gpStartAudioCapture() : null"
                )
                if isinstance(info, dict):
                    contexts += int(info.get("contexts") or 0)
                    if info.get("sampleRate"):
                        self._audio_sample_rate = int(info["sampleRate"])
                    if info.get("contexts"):
                        self._audio_mode = str(info.get("mode") or self._audio_mode)
        self._audio_drain_task = asyncio.create_task(
            self._audio_drain_loop(), name="web-player-audio-drain"
        )
        return {
            "enabled": True,
            "contexts": contexts,
            "mode": self._audio_mode,
            "sample_rate": self._audio_sample_rate,
        }

    async def _drain_audio_once(self, stop: bool = False) -> None:
        if self._page is None or self._audio_pcm_fh is None:
            return
        fn = "__gpStopAudioCapture" if stop else "__gpDrainAudioChunks"
        for frame in self._page.frames:
            with contextlib.suppress(Exception):
                res = await frame.evaluate(
                    f"() => typeof window.{fn} === 'function' ? window.{fn}() : null"
                )
                if not isinstance(res, dict):
                    continue
                b64 = res.get("b64") or ""
                if b64:
                    raw = base64.b64decode(b64)
                    self._audio_pcm_fh.write(raw)
                    self._audio_pcm_fh.flush()
                    self._audio_bytes += len(raw)
                    if res.get("sampleRate"):
                        self._audio_sample_rate = int(res["sampleRate"])
                    if res.get("mode"):
                        self._audio_mode = str(res["mode"])
                peak = float(res.get("peak") or 0.0)
                if peak > self._audio_peak:
                    self._audio_peak = peak

    async def _audio_drain_loop(self) -> None:
        while self._screencast_active:
            await asyncio.sleep(2.0)
            await self._drain_audio_once(stop=False)

    def _mux_audio_into_mp4(self, mp4_path: Path, pcm_path: Path) -> dict[str, Any]:
        """Mux captured stereo s16le PCM into mp4_path as AAC without re-encoding video."""
        if (
            not mp4_path.exists()
            or not pcm_path.exists()
            or pcm_path.stat().st_size < 4096
            or shutil.which("ffmpeg") is None
        ):
            return {"captured": False}
        mux_tmp = mp4_path.with_suffix(".mux.mp4")
        cmd: list[str] = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-f",
            "s16le",
            "-ar",
            str(self._audio_sample_rate),
            "-ac",
            "2",
            "-i",
            str(pcm_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
        ]
        # ScriptProcessor virtual-clock audio is already rendered at exact 1.0x speed.
        # Pure WebAudio realtime taps need atempo speedup when time_scale < 1.0.
        if (
            self._audio_mode == "realtime_tap"
            and abs(self._active_time_scale - 1.0) > 1e-3
        ):
            cmd.extend(["-af", _build_atempo_chain(1.0 / self._active_time_scale)])
        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(mux_tmp),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode == 0 and mux_tmp.exists() and mux_tmp.stat().st_size > 0:
            mux_tmp.replace(mp4_path)
            raw_dur = pcm_path.stat().st_size / max(1, self._audio_sample_rate * 4)
            return {
                "captured": True,
                "mode": self._audio_mode,
                "sample_rate": self._audio_sample_rate,
                "channels": 2,
                "duration_sec": round(raw_dur, 2),
                "peak": round(self._audio_peak, 3),
            }
        with contextlib.suppress(Exception):
            mux_tmp.unlink(missing_ok=True)
        return {
            "captured": False,
            "error": proc.stderr.strip() or f"ffmpeg mux exited {proc.returncode}",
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
        if self._audio_drain_task is not None:
            self._audio_drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._audio_drain_task
            self._audio_drain_task = None
        await self._drain_audio_once(stop=True)
        if self._audio_pcm_fh is not None:
            with contextlib.suppress(Exception):
                self._audio_pcm_fh.close()
            self._audio_pcm_fh = None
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
        pcm_path = self._audio_pcm_path
        self._audio_pcm_path = None
        audio_res: dict[str, Any] = {"captured": False}
        if out_path is not None and pcm_path is not None:
            if out_path.exists() and out_path.stat().st_size > 0 and self._audio_bytes > 0:
                audio_res = self._mux_audio_into_mp4(out_path, pcm_path)
            with contextlib.suppress(Exception):
                pcm_path.unlink(missing_ok=True)
        ok = out_path is not None and out_path.exists() and out_path.stat().st_size > 0
        res: dict[str, Any] = {
            "supported": ok,
            "frames": self._screencast_frames,
            "time_scale": self._active_time_scale,
            "video_path": str(out_path) if out_path else "",
            "bytes": out_path.stat().st_size if ok and out_path else 0,
            "audio": audio_res,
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
