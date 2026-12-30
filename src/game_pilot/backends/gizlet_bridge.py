"""HTTP + WebSocket client for gizlet/macos GizletBridge (Topic #243)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import websockets
from PIL import Image

from game_pilot.backends import GameBackend
from game_pilot.config import BackendConfig
from game_pilot.types import FramePacket, GamepadState


class GizletBridgeBackend(GameBackend):
    """Connects to the standalone macOS `GizletBridge` HTTP/WS server.

    Endpoints (aligned with Gizlet Topic #243):
      - GET  /apps
      - POST /apps/launch
      - POST /apps/stop
      - GET  /stream/frame
      - WS   /stream/video?width=&height=&fps=
      - POST /input/state
      - POST /input/action
      - POST /capture/start
      - POST /capture/stop
    """

    def __init__(self, config: BackendConfig) -> None:
        self.cfg = config
        self.base_url = config.endpoint.rstrip("/")
        self._http: httpx.AsyncClient | None = None
        self._ws_task: asyncio.Task[None] | None = None
        self._latest_frame: FramePacket | None = None
        self._frame_event = asyncio.Event()
        self._seq = 0
        self._launched = False
        self._capturing = False
        self._ws_alive = False
        self._stop_event = asyncio.Event()

    def _ws_url(self) -> str:
        ws_base = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        params = urlencode(
            {
                "width": self.cfg.stream_width,
                "height": self.cfg.stream_height,
                "fps": self.cfg.stream_fps,
            }
        )
        return f"{ws_base}/stream/video?{params}"

    async def start(self) -> None:
        self._stop_event.clear()
        self._http = httpx.AsyncClient(base_url=self.base_url, timeout=15.0)
        if self.cfg.app_id:
            payload: dict[str, Any] = {
                "app_id": self.cfg.app_id,
                "background": True,
                "time_scale": self.cfg.time_scale,
                "target_fps": self.cfg.target_fps,
            }
            if self.cfg.step_mode:
                payload["step_mode"] = True
            resp = await self._http.post("/apps/launch", json=payload)
            resp.raise_for_status()
            self._launched = True
            if self.cfg.boot_wait_sec > 0:
                await asyncio.sleep(self.cfg.boot_wait_sec)
        self._ws_task = asyncio.create_task(self._ws_reader(), name="gizlet-bridge-ws")

    async def _ws_reader(self) -> None:
        url = self._ws_url()
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
                    self._ws_alive = True
                    async for message in ws:
                        if self._stop_event.is_set():
                            break
                        pkt = self._decode_ws_message(message)
                        if pkt is not None:
                            self._latest_frame = pkt
                            self._frame_event.set()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._ws_alive = False
                if self._stop_event.is_set():
                    break
                await asyncio.sleep(0.35)

    def _decode_ws_message(self, message: bytes | str) -> FramePacket | None:
        now_ms = int(time.time() * 1000)
        if isinstance(message, bytes):
            jpeg = message
            self._seq += 1
            seq = self._seq
            ts = now_ms
        else:
            data = json.loads(message)
            raw_b64 = data.get("jpeg_base64") or data.get("frame_base64") or data.get("data")
            if not raw_b64:
                return None
            jpeg = base64.b64decode(raw_b64)
            self._seq += 1
            seq = int(data.get("seq", self._seq))
            ts = int(data.get("timestamp_ms", now_ms))
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        return FramePacket(
            seq=seq,
            timestamp_ms=ts,
            image=img,
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg,
        )

    async def _poll_single_frame(self) -> FramePacket:
        assert self._http is not None
        resp = await self._http.get(
            "/stream/frame",
            params={"width": self.cfg.stream_width, "height": self.cfg.stream_height},
        )
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        now_ms = int(time.time() * 1000)
        if "application/json" in ctype:
            pkt = self._decode_ws_message(resp.text)
            if pkt is None:
                raise RuntimeError("Empty frame JSON from /stream/frame")
            return pkt
        jpeg = resp.content
        self._seq += 1
        seq = int(resp.headers.get("x-frame-seq", self._seq))
        ts = int(resp.headers.get("x-frame-timestamp-ms", now_ms))
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        return FramePacket(
            seq=seq,
            timestamp_ms=ts,
            image=img,
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg,
        )

    async def next_frame(self, timeout_sec: float = 5.0) -> FramePacket:
        if self._ws_alive or self._latest_frame is not None:
            if self._frame_event.is_set() and self._latest_frame is not None:
                self._frame_event.clear()
                return self._latest_frame
            try:
                await asyncio.wait_for(self._frame_event.wait(), timeout=min(0.6, timeout_sec))
                self._frame_event.clear()
                if self._latest_frame is not None:
                    return self._latest_frame
            except TimeoutError:
                pass
        return await self._poll_single_frame()

    async def send_state(self, state: GamepadState) -> None:
        assert self._http is not None
        payload = state.to_bridge_payload()
        if self.cfg.app_id:
            payload["app_id"] = self.cfg.app_id
        resp = await self._http.post("/input/state", json=payload)
        resp.raise_for_status()

    async def send_action(self, state: GamepadState, hold_ms: int = 0) -> None:
        assert self._http is not None
        if hold_ms <= 0:
            await self.send_state(state)
            return
        payload = state.to_bridge_payload()
        payload["hold_ms"] = int(hold_ms)
        if self.cfg.app_id:
            payload["app_id"] = self.cfg.app_id
        resp = await self._http.post("/input/action", json=payload)
        if resp.status_code == 404:
            # Graceful fallback if server only exposes /input/state.
            await self.send_state(state)
            return
        resp.raise_for_status()

    async def start_capture(self, output_path: Path) -> dict[str, Any]:
        assert self._http is not None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "output_path": str(output_path.resolve()),
            "fps": self.cfg.target_fps,
            "audio": True,
        }
        if self.cfg.app_id:
            payload["app_id"] = self.cfg.app_id
        resp = await self._http.post("/capture/start", json=payload)
        if resp.status_code >= 400:
            return {"supported": False, "status": resp.status_code, "detail": resp.text}
        self._capturing = True
        return resp.json() if resp.content else {"supported": True, "path": str(output_path)}

    async def stop_capture(self) -> dict[str, Any]:
        if not self._capturing or self._http is None:
            return {"supported": False}
        self._capturing = False
        payload = {"app_id": self.cfg.app_id} if self.cfg.app_id else {}
        resp = await self._http.post("/capture/stop", json=payload)
        if resp.status_code >= 400:
            return {"supported": False, "status": resp.status_code}
        return resp.json() if resp.content else {"supported": True}

    async def stop(self) -> None:
        self._stop_event.set()
        if self._ws_task is not None:
            self._ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ws_task
            self._ws_task = None
        if self._http is not None:
            with contextlib.suppress(Exception):
                await self.send_state(GamepadState(ttl_ms=0))
            with contextlib.suppress(Exception):
                await self.stop_capture()
            if self._launched and self.cfg.app_id:
                with contextlib.suppress(Exception):
                    await self._http.post("/apps/stop", json={"app_id": self.cfg.app_id})
                self._launched = False
            await self._http.aclose()
            self._http = None
