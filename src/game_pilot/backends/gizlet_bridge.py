"""HTTP + WebSocket client for gizlet/macos GizletBridge (v0.16.16+, Topic #243)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import struct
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

# GizletBridge WS /stream/video binary frame envelope:
#   [seq: u64 LE][timestamp_ms: u64 LE][width: u32 LE][height: u32 LE][jpeg...]
_WS_ENVELOPE = struct.Struct("<QQII")
_JPEG_SOI = b"\xff\xd8"
_DEFAULT_TOKEN_FILE = (
    Path.home() / "Library/Application Support/Gizlet/device/bridge/bridge.token"
)


class GizletBridgeBackend(GameBackend):
    """Connects to the standalone macOS `GizletBridge` HTTP/WS server.

    Endpoints (aligned with `gizlet/macos` PR #91 / v0.16.16):
      - GET  /health
      - GET  /apps
      - POST /apps/launch
      - POST /apps/stop
      - GET  /stream/frame
      - WS   /stream/video?app_id=&width=&height=&fps=&quality=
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
        self._session_id: str | None = None
        self._mode: str | None = None
        self._capturing = False
        self._ws_alive = False
        self._stop_event = asyncio.Event()
        self._auth_token: str = ""

    def _resolve_auth_token(self) -> str:
        if self.cfg.token.strip():
            return self.cfg.token.strip()
        env_tok = os.environ.get("GIZLET_BRIDGE_TOKEN", "").strip()
        if env_tok:
            return env_tok
        candidates: list[Path] = []
        if self.cfg.token_file.strip():
            candidates.append(Path(self.cfg.token_file).expanduser())
        candidates.append(_DEFAULT_TOKEN_FILE)
        for path in candidates:
            if path.is_file():
                tok = path.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        return ""

    def _auth_headers(self) -> dict[str, str]:
        if not self._auth_token:
            return {}
        return {"Authorization": f"Bearer {self._auth_token}"}

    def _ws_url(self) -> str:
        ws_base = (
            self.base_url.replace("https://", "wss://").replace("http://", "ws://")
            if not self.cfg.unix_socket
            else "ws://localhost"
        )
        query: dict[str, Any] = {
            "width": self.cfg.stream_width,
            "height": self.cfg.stream_height,
            "fps": self.cfg.stream_fps,
            "quality": self.cfg.stream_quality,
        }
        if self.cfg.app_id:
            query["app_id"] = self.cfg.app_id
        return f"{ws_base}/stream/video?{urlencode(query)}"

    async def start(self) -> None:
        self._stop_event.clear()
        self._auth_token = self._resolve_auth_token()
        headers = self._auth_headers()
        if self.cfg.unix_socket:
            transport = httpx.AsyncHTTPTransport(uds=self.cfg.unix_socket)
            self._http = httpx.AsyncClient(
                base_url="http://localhost",
                transport=transport,
                headers=headers,
                timeout=15.0,
            )
        else:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=15.0,
            )

        if self.cfg.app_id:
            payload: dict[str, Any] = {
                "app_id": self.cfg.app_id,
                "headless": bool(self.cfg.headless),
                "target_fps": int(self.cfg.target_fps),
            }
            if self.cfg.profile_id:
                payload["profile_id"] = self.cfg.profile_id
            if self.cfg.time_scale and self.cfg.time_scale != 1.0:
                payload["time_scale"] = float(self.cfg.time_scale)
            if self.cfg.step_mode:
                payload["step_mode"] = True
            if self.cfg.window_size:
                payload["window_size"] = self.cfg.window_size
            resp = await self._http.post("/apps/launch", json=payload)
            resp.raise_for_status()
            info = resp.json() if resp.content else {}
            self._session_id = info.get("session_id")
            self._mode = info.get("mode")
            self._launched = True
            if self.cfg.boot_wait_sec > 0:
                await asyncio.sleep(self.cfg.boot_wait_sec)
        self._ws_task = asyncio.create_task(self._ws_reader(), name="gizlet-bridge-ws")

    async def _ws_reader(self) -> None:
        url = self._ws_url()
        headers = self._auth_headers()
        while not self._stop_event.is_set():
            try:
                if self.cfg.unix_socket:
                    conn_cm = websockets.unix_connect(
                        self.cfg.unix_socket,
                        uri=url,
                        additional_headers=headers or None,
                        max_size=8 * 1024 * 1024,
                    )
                else:
                    conn_cm = websockets.connect(
                        url,
                        additional_headers=headers or None,
                        max_size=8 * 1024 * 1024,
                    )
                async with conn_cm as ws:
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
            if (
                len(message) > _WS_ENVELOPE.size + 2
                and not message.startswith(_JPEG_SOI)
                and message[_WS_ENVELOPE.size : _WS_ENVELOPE.size + 2] == _JPEG_SOI
            ):
                seq, ts, _w, _h = _WS_ENVELOPE.unpack_from(message, 0)
                jpeg = message[_WS_ENVELOPE.size :]
                self._seq = max(self._seq + 1, int(seq))
                seq = int(seq)
                ts = int(ts)
            else:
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

    async def _poll_single_frame(self, timeout_sec: float = 5.0) -> FramePacket:
        assert self._http is not None
        params: dict[str, Any] = {
            "width": self.cfg.stream_width,
            "height": self.cfg.stream_height,
            "quality": self.cfg.stream_quality,
        }
        if self.cfg.app_id:
            params["app_id"] = self.cfg.app_id

        deadline = time.monotonic() + max(0.2, timeout_sec)
        while True:
            resp = await self._http.get("/stream/frame", params=params)
            if resp.status_code == 503 and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
                continue
            resp.raise_for_status()
            break

        ctype = resp.headers.get("content-type", "")
        now_ms = int(time.time() * 1000)
        if "application/json" in ctype:
            pkt = self._decode_ws_message(resp.text)
            if pkt is None:
                raise RuntimeError("Empty frame JSON from /stream/frame")
            return pkt
        jpeg = resp.content
        self._seq += 1
        raw_seq = resp.headers.get("x-gizlet-frame-seq") or resp.headers.get("x-frame-seq")
        raw_ts = (
            resp.headers.get("x-gizlet-timestamp-ms")
            or resp.headers.get("x-frame-timestamp-ms")
        )
        seq = int(raw_seq) if raw_seq is not None else self._seq
        ts = int(raw_ts) if raw_ts is not None else now_ms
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
        return await self._poll_single_frame(timeout_sec=timeout_sec)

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
        payload.pop("ttl_ms", None)
        payload["hold_ms"] = max(1, int(hold_ms))
        payload["release_after"] = True
        if self.cfg.app_id:
            payload["app_id"] = self.cfg.app_id
        resp = await self._http.post("/input/action", json=payload)
        if resp.status_code == 404:
            await self.send_state(state)
            return
        resp.raise_for_status()

    async def start_capture(self, output_path: Path) -> dict[str, Any]:
        assert self._http is not None
        # GizletBridge writes video.mp4, inputs.jsonl, and recording.json inside output_dir
        # and recreates those files on start. Keep them in a dedicated capture subdirectory
        # so they never collide with RunRecorder's session-level inputs.jsonl.
        out_dir = (
            output_path
            if output_path.suffix == ""
            else output_path.parent / "bridge_capture"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "output_dir": str(out_dir.resolve()),
            "codec": self.cfg.capture_codec,
            "fps": int(self.cfg.target_fps),
            "bitrate": int(self.cfg.capture_bitrate),
            "audio": bool(self.cfg.capture_audio),
            "mute_local_audio": bool(self.cfg.mute_local_audio),
        }
        if self.cfg.app_id:
            payload["app_id"] = self.cfg.app_id
        resp = await self._http.post("/capture/start", json=payload)
        if resp.status_code >= 400:
            return {"supported": False, "status": resp.status_code, "detail": resp.text}
        self._capturing = True
        return resp.json() if resp.content else {"supported": True, "output_dir": str(out_dir)}

    async def stop_capture(self) -> dict[str, Any]:
        if not self._capturing or self._http is None:
            return {"supported": False}
        self._capturing = False
        payload = {"app_id": self.cfg.app_id} if self.cfg.app_id else {}
        resp = await self._http.post("/capture/stop", json=payload)
        if resp.status_code >= 400:
            return {"supported": False, "status": resp.status_code, "detail": resp.text}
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
            if self._launched:
                stop_payload: dict[str, Any] = {}
                if self.cfg.app_id:
                    stop_payload["app_id"] = self.cfg.app_id
                if self._session_id:
                    stop_payload["session_id"] = self._session_id
                with contextlib.suppress(Exception):
                    await self._http.post("/apps/stop", json=stop_payload)
                self._launched = False
            await self._http.aclose()
            self._http = None
