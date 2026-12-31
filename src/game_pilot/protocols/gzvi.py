"""136-byte little-endian GZVI v1 virtual gamepad seqlock writer/reader.

Matches `github.com/gizlet/device-input` v2.4.0 (`rust/src/virtual_input.rs`) byte-for-byte:
  0..4:    magic (`b"GZVI"`)
  4..8:    version (`1u32`)
  8..16:   seq_head (`u64`; odd while writing, even when committed)
  16..20:  buttons (`u32`, bit n = Button::ALL[n])
  20..24:  presses (`u32`, one-shot pulse edge mask for this seq)
  24..40:  sticks (`[f32; 4]`: lx, ly, rx, ry in -1..=1)
  40..48:  triggers (`[f32; 2]`: l2, r2 in 0..=1)
  48..52:  ttl_ms (`u32`; 0 = hold forever, >0 = auto-zero after ttl_ms)
  52..56:  flags (`u32`, reserved 0)
  56..64:  updated_unix_ms (`u64`, wall-clock epoch ms)
  64..128: press_counts (`[u32; 16]`, monotonic per-button press counters)
  128..136: seq_tail (`u64`; must match seq_head and be even)
"""
from __future__ import annotations

import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from game_pilot.types import ALL_BUTTON_MASK, BUTTON_COUNT, GamepadState

GZVI_MAGIC = b"GZVI"
GZVI_VERSION = 1
GZVI_RECORD_SIZE = 136

# Little-endian wire layout:
# 4s (magic), I (version), Q (seq_head), I (buttons), I (presses),
# 4f (sticks), 2f (triggers), I (ttl_ms), I (flags), Q (updated_unix_ms),
# 16I (press_counts), Q (seq_tail)
_STRUCT = struct.Struct("<4sIQII4f2fIIQ16IQ")
assert _STRUCT.size == GZVI_RECORD_SIZE


def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return max(lo, min(hi, float(v)))


@dataclass(slots=True)
class GzviRecord:
    seq: int
    buttons: int
    presses: int
    sticks: tuple[float, float, float, float]
    triggers: tuple[float, float]
    ttl_ms: int
    updated_unix_ms: int
    press_counts: tuple[int, ...]


def encode_gzvi(
    *,
    seq: int,
    buttons: int,
    presses: int,
    sticks: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    triggers: tuple[float, float] = (0.0, 0.0),
    ttl_ms: int = 500,
    updated_unix_ms: int | None = None,
    press_counts: tuple[int, ...] | list[int] | None = None,
    seq_tail: int | None = None,
) -> bytes:
    counts = list(press_counts) if press_counts is not None else [0] * BUTTON_COUNT
    if len(counts) != BUTTON_COUNT:
        raise ValueError(f"press_counts must have {BUTTON_COUNT} entries")
    ts = int(time.time() * 1000) if updated_unix_ms is None else int(updated_unix_ms)
    tail = seq if seq_tail is None else seq_tail
    return _STRUCT.pack(
        GZVI_MAGIC,
        GZVI_VERSION,
        seq,
        buttons & ALL_BUTTON_MASK,
        presses & ALL_BUTTON_MASK,
        _clamp(sticks[0], -1.0, 1.0),
        _clamp(sticks[1], -1.0, 1.0),
        _clamp(sticks[2], -1.0, 1.0),
        _clamp(sticks[3], -1.0, 1.0),
        _clamp(triggers[0], 0.0, 1.0),
        _clamp(triggers[1], 0.0, 1.0),
        max(0, int(ttl_ms)),
        0,
        max(0, ts),
        *(c & 0xFFFFFFFF for c in counts),
        tail,
    )


def decode_gzvi(raw: bytes) -> GzviRecord:
    if len(raw) != GZVI_RECORD_SIZE:
        raise ValueError(f"Expected {GZVI_RECORD_SIZE} bytes, got {len(raw)}")
    fields = _STRUCT.unpack(raw)
    magic, version, seq_head, buttons, presses = fields[0:5]
    sticks = (fields[5], fields[6], fields[7], fields[8])
    triggers = (fields[9], fields[10])
    ttl_ms, _flags, updated_unix_ms = fields[11:14]
    press_counts = tuple(fields[14:30])
    seq_tail = fields[30]
    if magic != GZVI_MAGIC:
        raise ValueError(f"Invalid GZVI magic: {magic!r}")
    if version != GZVI_VERSION:
        raise ValueError(f"Unsupported GZVI version: {version}")
    if seq_head != seq_tail or (seq_head & 1) != 0:
        raise ValueError(f"Torn GZVI seqlock record: head={seq_head}, tail={seq_tail}")
    return GzviRecord(
        seq=seq_head,
        buttons=buttons,
        presses=presses,
        sticks=sticks,
        triggers=triggers,
        ttl_ms=ttl_ms,
        updated_unix_ms=updated_unix_ms,
        press_counts=press_counts,
    )


class GzviWriter:
    """Seqlock-safe out-of-process writer for a `GIZLET_VIRTUAL_INPUT` state file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o600)
        self._seq = 0
        self._press_counts = [0] * BUTTON_COUNT
        # Initialize file to 136 bytes with committed neutral state (seq=2).
        self.reset()

    @property
    def seq(self) -> int:
        return self._seq

    def write(self, state: GamepadState) -> int:
        """Write a new logical controller frame using seqlock odd->payload->even ordering."""
        buttons = state.button_mask()
        presses = state.press_mask()
        for i in range(BUTTON_COUNT):
            if presses & (1 << i):
                self._press_counts[i] = (self._press_counts[i] + 1) & 0xFFFFFFFF

        odd_seq = self._seq + 1
        even_seq = self._seq + 2
        sticks = (
            state.left_stick[0],
            state.left_stick[1],
            state.right_stick[0],
            state.right_stick[1],
        )

        # Phase 1: mark seqlock odd (write in progress).
        os.pwrite(self._fd, struct.pack("<Q", odd_seq), 8)
        # Phase 2: write full committed payload with even tail and even head.
        buf = encode_gzvi(
            seq=even_seq,
            buttons=buttons,
            presses=presses,
            sticks=sticks,
            triggers=state.triggers,
            ttl_ms=state.ttl_ms,
            press_counts=self._press_counts,
            seq_tail=even_seq,
        )
        # Write body + tail first (offset 16..136), then header (0..16) to commit even seq_head.
        os.pwrite(self._fd, buf[16:], 16)
        os.pwrite(self._fd, buf[:16], 0)
        self._seq = even_seq
        return even_seq

    def reset(self) -> int:
        return self.write(GamepadState(ttl_ms=0))

    def read_back(self) -> GzviRecord:
        return decode_gzvi(os.pread(self._fd, GZVI_RECORD_SIZE, 0))

    def close(self) -> None:
        if self._fd >= 0:
            try:
                self.reset()
            except OSError:
                pass
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> GzviWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
