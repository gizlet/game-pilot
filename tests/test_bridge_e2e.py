"""End-to-end test of GamePilotLoop against a Mock GizletBridge (auth + 24B WS envelope)."""
from __future__ import annotations

import asyncio
import io
import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image

from game_pilot.backends.gizlet_bridge import GizletBridgeBackend
from game_pilot.brains import HistoryFrame, Strategist
from game_pilot.config import (
    BackendConfig,
    BrainConfig,
    GameProfileConfig,
    OutputConfig,
    PilotConfig,
    ReflexConfig,
    SentinelConfig,
)
from game_pilot.loop import GamePilotLoop
from game_pilot.reflex import ScriptedReflex
from game_pilot.types import MacroStep, StrategyPlan


class _FakeStrategist(Strategist):
    def __init__(self) -> None:
        self.calls = 0

    async def plan(
        self,
        *,
        game_name: str,
        controls_summary: str,
        current_goal: str,
        trigger_reason: str,
        history: list[HistoryFrame],
        journal: list[str],
    ) -> StrategyPlan | None:
        self.calls += 1
        return StrategyPlan(
            goal="往屏幕右边穿过水幕石门",
            mode="puzzle",
            reflex_hint="优先向右走",
            macro=[MacroStep(buttons=["a"], presses=["a"], duration_ms=50, note="trigger gate")],
            highlight_title="成功点亮机关",
            highlight_tag="puzzle",
            journal_note="按下 A 键后机关瞬间亮起来了！",
        )


def _jpeg_frame(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (160, 120), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_decode_gizlet_bridge_24byte_ws_envelope() -> None:
    backend = GizletBridgeBackend(BackendConfig())
    jpg = _jpeg_frame((10, 90, 200))
    envelope = struct.pack("<QQII", 42, 1735600000123, 160, 120) + jpg
    pkt = backend._decode_ws_message(envelope)
    assert pkt is not None
    assert pkt.seq == 42
    assert pkt.timestamp_ms == 1735600000123
    assert pkt.width == 160
    assert pkt.height == 120
    assert pkt.jpeg_bytes == jpg


async def test_full_loop_against_mock_gizlet_bridge(tmp_path: Path) -> None:
    expected_token = "test-bridge-secret-token-243"
    token_file = tmp_path / "bridge.token"
    token_file.write_text(expected_token + "\n", encoding="utf-8")

    events: list[tuple[str, dict]] = []
    frame_idx = {"n": 0}
    frames = [
        _jpeg_frame((20, 40, 80)),
        _jpeg_frame((20, 40, 80)),
        _jpeg_frame((20, 40, 80)),
        _jpeg_frame((220, 220, 230)),  # big scene change triggers strategist!
        _jpeg_frame((30, 120, 180)),
        _jpeg_frame((40, 130, 190)),
    ]

    class MockBridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def _check_auth(self) -> bool:
            if self.headers.get("Authorization") != f"Bearer {expected_token}":
                self._send_json({"error": "unauthorized"}, 401)
                return False
            return True

        def _json_body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        def _send_json(self, obj: dict, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path.startswith("/stream/frame"):
                idx = frame_idx["n"]
                frame_idx["n"] += 1
                jpg = frames[min(idx, len(frames) - 1)]
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("X-Gizlet-Frame-Seq", str(idx + 1))
                self.send_header("X-Gizlet-Timestamp-Ms", str(1735600000000 + idx * 33))
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif self.path == "/apps":
                self._send_json({"installed": [], "sessions": [], "running": []})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            body = self._json_body()
            events.append((self.path, body))
            if self.path == "/apps/launch":
                self._send_json(
                    {"session_id": "sess-1", "app_id": body["app_id"], "mode": "native"}
                )
            else:
                self._send_json({"ok": True, "path": self.path})

    server = HTTPServer(("127.0.0.1", 0), MockBridgeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        run_dir = tmp_path / "run_e2e"
        cfg = PilotConfig(
            duration_sec=10.0,
            max_ticks=8,
            backend=BackendConfig(
                type="gizlet-bridge",
                endpoint=f"http://127.0.0.1:{port}",
                token_file=str(token_file),
                app_id="io.gizlet.element",
                boot_wait_sec=0.0,
                capture_video=True,
            ),
            reflex=ReflexConfig(enabled=True),
            brain=BrainConfig(type="custom", interval_sec=0.01),
            sentinel=SentinelConfig(scene_change_threshold=20.0),
            game=GameProfileConfig(name="Elements E2E"),
            output=OutputConfig(dir=str(run_dir), save_keyframes=True, keyframe_every_n=1),
        )
        backend = GizletBridgeBackend(cfg.backend)
        strategist = _FakeStrategist()
        loop = GamePilotLoop(
            config=cfg,
            backend=backend,
            reflex=ScriptedReflex([1, 2, 6]),
            strategist=strategist,
        )
        meta = await loop.run()

        assert meta["ticks"] == 8
        assert meta["brain_calls"] >= 1
        assert strategist.calls >= 1

        paths_hit = [p for p, _ in events]
        assert "/apps/launch" in paths_hit
        assert "/capture/start" in paths_hit
        assert "/capture/stop" in paths_hit
        assert "/apps/stop" in paths_hit
        assert "/input/state" in paths_hit or "/input/action" in paths_hit

        cap_bodies = [b for p, b in events if p == "/capture/start"]
        assert cap_bodies and "output_dir" in cap_bodies[0]
        assert cap_bodies[0]["output_dir"].endswith("bridge_capture")

        # Verify all downstream artifacts exist and are valid.
        assert (run_dir / "meta.json").is_file()
        assert (run_dir / "inputs.jsonl").is_file()
        assert (run_dir / "trace.jsonl").is_file()
        assert (run_dir / "highlights.jsonl").is_file()
        assert (run_dir / "journal.md").is_file()
        assert (run_dir / "contact_sheet.jpg").is_file()

        input_lines = (run_dir / "inputs.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(input_lines) == 8
        assert any(json.loads(line)["source"] == "macro" for line in input_lines)
        assert "机关瞬间亮起来了" in (run_dir / "journal.md").read_text(encoding="utf-8")
    finally:
        server.shutdown()
        await asyncio.sleep(0.05)
