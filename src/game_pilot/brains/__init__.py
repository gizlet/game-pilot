"""Pluggable System-2 strategist interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image

from game_pilot.types import StrategyPlan


@dataclass(slots=True)
class HistoryFrame:
    t_sec: float
    seq: int
    action: str
    image: Image.Image


class Strategist(ABC):
    """High-level planner invoked periodically or on stuck/scene-change triggers."""

    @abstractmethod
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
        """Analyze recent gameplay filmstrip + memory and return an updated StrategyPlan."""


class NullStrategist(Strategist):
    """No-op strategist for pure System-1 reflex sessions."""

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
        return None
