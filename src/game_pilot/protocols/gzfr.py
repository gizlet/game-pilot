"""32-byte little-endian GZFR v1 headless RGBA8 frame stream codec.

Matches `github.com/gizlet/skill` `hosted-game/src/headless.rs` (hosted-input-v0.3.0):
  0..4:   magic (`b"GZFR"`)
  4..8:   version (`1u32`)
  8..16:  seq (`u64`)
  16..24: timestamp_ms (`u64`)
  24..28: width (`u32`)
  28..32: height (`u32`)
  followed immediately by `width * height * 4` raw RGBA8 bytes.
"""
from __future__ import annotations

import asyncio
import struct
from dataclasses import dataclass
from typing import BinaryIO

from PIL import Image

from game_pilot.types import FramePacket

GZFR_MAGIC = b"GZFR"
GZFR_VERSION = 1
GZFR_HEADER_SIZE = 32

_HEADER = struct.Struct("<4sIQQII")
assert _HEADER.size == GZFR_HEADER_SIZE


@dataclass(slots=True)
class GzfrHeader:
    seq: int
    timestamp_ms: int
    width: int
    height: int

    @property
    def payload_bytes(self) -> int:
        return self.width * self.height * 4


def encode_gzfr_header(seq: int, timestamp_ms: int, width: int, height: int) -> bytes:
    return _HEADER.pack(GZFR_MAGIC, GZFR_VERSION, seq, timestamp_ms, width, height)


def decode_gzfr_header(raw: bytes) -> GzfrHeader:
    if len(raw) != GZFR_HEADER_SIZE:
        raise ValueError(f"Expected {GZFR_HEADER_SIZE} bytes, got {len(raw)}")
    magic, version, seq, timestamp_ms, width, height = _HEADER.unpack(raw)
    if magic != GZFR_MAGIC:
        raise ValueError(f"Invalid GZFR magic: {magic!r}")
    if version != GZFR_VERSION:
        raise ValueError(f"Unsupported GZFR version: {version}")
    if width <= 0 or height <= 0 or width > 8192 or height > 8192:
        raise ValueError(f"Invalid GZFR dimensions: {width}x{height}")
    return GzfrHeader(seq=seq, timestamp_ms=timestamp_ms, width=width, height=height)


def read_gzfr_frame_sync(stream: BinaryIO) -> FramePacket | None:
    """Read one GZFR v1 frame synchronously; returns None on clean EOF."""
    hdr_bytes = stream.read(GZFR_HEADER_SIZE)
    if not hdr_bytes:
        return None
    if len(hdr_bytes) < GZFR_HEADER_SIZE:
        raise EOFError("Truncated GZFR header")
    hdr = decode_gzfr_header(hdr_bytes)
    rgba = stream.read(hdr.payload_bytes)
    if len(rgba) < hdr.payload_bytes:
        raise EOFError(f"Truncated GZFR frame payload ({len(rgba)}/{hdr.payload_bytes})")
    img = Image.frombytes("RGBA", (hdr.width, hdr.height), rgba).convert("RGB")
    return FramePacket(
        seq=hdr.seq,
        timestamp_ms=hdr.timestamp_ms,
        image=img,
        width=hdr.width,
        height=hdr.height,
    )


async def read_gzfr_frame_async(reader: asyncio.StreamReader) -> FramePacket | None:
    """Read one GZFR v1 frame from an asyncio.StreamReader; returns None on EOF."""
    try:
        hdr_bytes = await reader.readexactly(GZFR_HEADER_SIZE)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise EOFError("Truncated GZFR header") from exc
    hdr = decode_gzfr_header(hdr_bytes)
    try:
        rgba = await reader.readexactly(hdr.payload_bytes)
    except asyncio.IncompleteReadError as exc:
        raise EOFError("Truncated GZFR payload") from exc
    img = Image.frombytes("RGBA", (hdr.width, hdr.height), rgba).convert("RGB")
    return FramePacket(
        seq=hdr.seq,
        timestamp_ms=hdr.timestamp_ms,
        image=img,
        width=hdr.width,
        height=hdr.height,
    )
