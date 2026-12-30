"""Core data models shared across backends, reflex, strategist, sentinel, and recorder."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from PIL import Image


class Button(IntEnum):
    """Canonical Gizlet logical button order matching gizlet/device-input Button::ALL."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    A = 4
    B = 5
    X = 6
    Y = 7
    L1 = 8
    R1 = 9
    L2 = 10
    R2 = 11
    SELECT = 12
    START = 13
    L3 = 14
    R3 = 15

    @classmethod
    def from_name(cls, name: str) -> Button:
        norm = name.strip().lower().replace("-", "_")
        aliases = {
            "dpad_up": "up",
            "dpad_down": "down",
            "dpad_left": "left",
            "dpad_right": "right",
            "l": "l1",
            "r": "r1",
            "confirm": "a",
            "cancel": "b",
        }
        norm = aliases.get(norm, norm)
        for btn in cls:
            if btn.name.lower() == norm:
                return btn
        raise ValueError(f"Unknown Gizlet button: {name!r}")

    @property
    def bit(self) -> int:
        return 1 << int(self)

    @property
    def wire_name(self) -> str:
        return self.name.lower()


BUTTON_COUNT = 16
ALL_BUTTON_MASK = (1 << BUTTON_COUNT) - 1


def buttons_to_mask(buttons: list[str] | tuple[str, ...] | set[str]) -> int:
    mask = 0
    for name in buttons:
        mask |= Button.from_name(name).bit
    return mask


def mask_to_buttons(mask: int) -> list[str]:
    return [btn.wire_name for btn in Button if mask & btn.bit]


@dataclass(slots=True)
class GamepadState:
    """Logical Gizlet controller state (16 buttons + 2 analog sticks + 2 triggers)."""

    buttons: list[str] = field(default_factory=list)
    presses: list[str] = field(default_factory=list)
    left_stick: tuple[float, float] = (0.0, 0.0)
    right_stick: tuple[float, float] = (0.0, 0.0)
    triggers: tuple[float, float] = (0.0, 0.0)
    ttl_ms: int = 500

    def button_mask(self) -> int:
        return buttons_to_mask(self.buttons)

    def press_mask(self) -> int:
        return buttons_to_mask(self.presses)

    def to_bridge_payload(self) -> dict[str, Any]:
        return {
            "buttons": [Button.from_name(b).wire_name for b in self.buttons],
            "presses": [Button.from_name(b).wire_name for b in self.presses],
            "sticks": {
                "left": [round(float(self.left_stick[0]), 4), round(float(self.left_stick[1]), 4)],
                "right": [
                    round(float(self.right_stick[0]), 4),
                    round(float(self.right_stick[1]), 4),
                ],
            },
            "triggers": [round(float(self.triggers[0]), 4), round(float(self.triggers[1]), 4)],
            "ttl_ms": int(self.ttl_ms),
        }


@dataclass(slots=True)
class ActionSpec:
    """One discrete reflex option selectable in a single forward pass."""

    name: str
    description: str
    buttons: list[str] = field(default_factory=list)
    presses: list[str] = field(default_factory=list)
    left_stick: tuple[float, float] = (0.0, 0.0)
    right_stick: tuple[float, float] = (0.0, 0.0)
    triggers: tuple[float, float] = (0.0, 0.0)
    hold_ms: int = 0

    def to_state(self, default_ttl_ms: int = 500) -> GamepadState:
        ttl = max(default_ttl_ms, self.hold_ms + 150) if self.hold_ms > 0 else default_ttl_ms
        return GamepadState(
            buttons=list(self.buttons),
            presses=list(self.presses),
            left_stick=self.left_stick,
            right_stick=self.right_stick,
            triggers=self.triggers,
            ttl_ms=ttl,
        )


DEFAULT_8WAY_ACTIONS: list[ActionSpec] = [
    ActionSpec("LEFT", "往屏幕左边移动", buttons=["left"]),
    ActionSpec("RIGHT", "往屏幕右边移动", buttons=["right"]),
    ActionSpec("UP", "往屏幕上方移动", buttons=["up"]),
    ActionSpec("DOWN", "往屏幕下方移动", buttons=["down"]),
    ActionSpec("UP_LEFT", "往屏幕左上方移动", buttons=["up", "left"]),
    ActionSpec("UP_RIGHT", "往屏幕右上方移动", buttons=["up", "right"]),
    ActionSpec("A", "按 A 键确认、交互、攻击或发球", buttons=["a"], presses=["a"], hold_ms=110),
    ActionSpec("B", "按 B 键跳跃、取消或关闭菜单", buttons=["b"], presses=["b"], hold_ms=110),
]


@dataclass(slots=True)
class FramePacket:
    """One video frame from any game backend."""

    seq: int
    timestamp_ms: int
    image: Image.Image
    width: int
    height: int
    jpeg_bytes: bytes | None = None


@dataclass(slots=True)
class ReflexDecision:
    """Output of the local System-1 vision reflex."""

    action_name: str
    action_index: int
    confidence: float
    probabilities: list[float]
    latency_ms: float
    raw_token: str = ""


@dataclass(slots=True)
class MacroStep:
    """Deterministic button hold step issued by System-2 strategist (menus / precision puzzles)."""

    buttons: list[str] = field(default_factory=list)
    presses: list[str] = field(default_factory=list)
    left_stick: tuple[float, float] = (0.0, 0.0)
    right_stick: tuple[float, float] = (0.0, 0.0)
    duration_ms: int = 200
    note: str = ""


@dataclass(slots=True)
class HighlightEvent:
    """Timestamped highlight marker for downstream video editing (e.g. nana-studio)."""

    t_sec: float
    frame_seq: int
    tag: str
    title: str
    note: str = ""


@dataclass(slots=True)
class StrategyPlan:
    """Structured guidance returned asynchronously by the System-2 local CLI brain."""

    goal: str
    mode: str = "explore"
    reflex_hint: str = ""
    macro: list[MacroStep] = field(default_factory=list)
    highlight_title: str = ""
    highlight_tag: str = ""
    journal_note: str = ""
    should_stop: bool = False
    latency_ms: float = 0.0
    raw_output: str = ""
