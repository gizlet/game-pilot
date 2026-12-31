"""System-1 local vision reflex interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from game_pilot.types import ActionSpec, ReflexDecision


class VisionReflex(ABC):
    """Fast local visual reflex that picks one discrete gamepad action per frame."""

    @abstractmethod
    async def load(self) -> None:
        """Load weights and warm up GPU shaders."""

    @abstractmethod
    async def decide(
        self,
        image: Image.Image,
        goal: str,
        actions: list[ActionSpec],
        hint: str = "",
    ) -> ReflexDecision:
        """Return the highest-probability action in a single forward pass."""


class ScriptedReflex(VisionReflex):
    """Deterministic reflex used for unit tests and CI without GPU hardware."""

    def __init__(self, sequence: list[int] | None = None) -> None:
        self._sequence = sequence or [0]
        self._idx = 0

    async def load(self) -> None:
        return None

    async def decide(
        self,
        image: Image.Image,
        goal: str,
        actions: list[ActionSpec],
        hint: str = "",
    ) -> ReflexDecision:
        chosen = self._sequence[self._idx % len(self._sequence)] % len(actions)
        self._idx += 1
        probs = [0.05] * len(actions)
        probs[chosen] = 1.0 - 0.05 * max(0, len(actions) - 1)
        return ReflexDecision(
            action_name=actions[chosen].name,
            action_index=chosen,
            confidence=probs[chosen],
            probabilities=probs,
            latency_ms=1.0,
            raw_token=str(chosen + 1),
        )
