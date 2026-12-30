"""Tests for GZVI v1 (136B virtual gamepad) and GZFR v1 (32B RGBA frame stream) codecs."""
from __future__ import annotations

import asyncio
import io
import struct
from pathlib import Path

import pytest
from PIL import Image

from game_pilot.protocols.gzfr import (
    GZFR_HEADER_SIZE,
    decode_gzfr_header,
    encode_gzfr_header,
    read_gzfr_frame_async,
    read_gzfr_frame_sync,
)
from game_pilot.protocols.gzvi import (
    GZVI_MAGIC,
    GZVI_RECORD_SIZE,
    GzviWriter,
    decode_gzvi,
    encode_gzvi,
)
from game_pilot.types import Button, GamepadState


def test_gzvi_binary_layout_matches_device_input_v240() -> None:
    raw = encode_gzvi(
        seq=4,
        buttons=Button.UP.bit | Button.A.bit,
        presses=Button.A.bit,
        sticks=(0.5, -0.75, 1.5, -2.0),  # out-of-range clamped to [-1, 1]
        triggers=(0.25, 1.5),  # out-of-range clamped to [0, 1]
        ttl_ms=600,
        updated_unix_ms=1735600000000,
        press_counts=[0, 0, 0, 0, 7] + [0] * 11,
    )
    assert len(raw) == GZVI_RECORD_SIZE == 136
    assert raw[0:4] == GZVI_MAGIC
    assert struct.unpack_from("<I", raw, 4)[0] == 1
    assert struct.unpack_from("<Q", raw, 8)[0] == 4
    assert struct.unpack_from("<Q", raw, 128)[0] == 4

    rec = decode_gzvi(raw)
    assert rec.seq == 4
    assert rec.buttons == (Button.UP.bit | Button.A.bit)
    assert rec.presses == Button.A.bit
    assert rec.sticks == pytest.approx((0.5, -0.75, 1.0, -1.0))
    assert rec.triggers == pytest.approx((0.25, 1.0))
    assert rec.ttl_ms == 600
    assert rec.press_counts[Button.A] == 7


def test_gzvi_rejects_torn_seqlock() -> None:
    raw = encode_gzvi(seq=3, buttons=0, presses=0)  # odd seq = write in progress
    with pytest.raises(ValueError, match="Torn GZVI"):
        decode_gzvi(raw)


def test_gzvi_writer_seqlock_and_monotonic_press_counts(tmp_path: Path) -> None:
    state_file = tmp_path / "pad.gzvi"
    with GzviWriter(state_file) as writer:
        assert state_file.stat().st_size == 136
        rec0 = writer.read_back()
        assert rec0.seq == 2
        assert rec0.buttons == 0

        seq1 = writer.write(
            GamepadState(
                buttons=["right", "a"],
                presses=["a"],
                left_stick=(0.8, 0.0),
                ttl_ms=450,
            )
        )
        assert seq1 == 4
        rec1 = writer.read_back()
        assert rec1.buttons == (Button.RIGHT.bit | Button.A.bit)
        assert rec1.press_counts[Button.A] == 1

        seq2 = writer.write(GamepadState(buttons=["a"], presses=["a"], ttl_ms=450))
        assert seq2 == 6
        rec2 = writer.read_back()
        assert rec2.press_counts[Button.A] == 2

    # Closing resets to neutral
    final_rec = decode_gzvi(state_file.read_bytes())
    assert final_rec.buttons == 0


def test_gzfr_header_and_frame_roundtrip_sync_and_async() -> None:
    w, h = 8, 6
    hdr = encode_gzfr_header(seq=42, timestamp_ms=1234, width=w, height=h)
    assert len(hdr) == GZFR_HEADER_SIZE == 32
    parsed = decode_gzfr_header(hdr)
    assert parsed.seq == 42
    assert parsed.timestamp_ms == 1234
    assert parsed.payload_bytes == w * h * 4

    rgba = Image.new("RGBA", (w, h), (20, 140, 250, 255)).tobytes()
    buf = hdr + rgba

    pkt_sync = read_gzfr_frame_sync(io.BytesIO(buf))
    assert pkt_sync is not None
    assert pkt_sync.seq == 42
    assert pkt_sync.image.getpixel((0, 0)) == (20, 140, 250)

    async def _read_async():
        reader = asyncio.StreamReader()
        reader.feed_data(buf)
        reader.feed_eof()
        first = await read_gzfr_frame_async(reader)
        eof = await read_gzfr_frame_async(reader)
        return first, eof

    pkt_async, eof_val = asyncio.run(_read_async())
    assert pkt_async is not None
    assert pkt_async.seq == 42
    assert pkt_async.image.getpixel((3, 3)) == (20, 140, 250)
    assert eof_val is None
