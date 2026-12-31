"""Dual-brain async game-playing orchestrator (System-1 reflex + Sentinel + async System-2 CLI)."""
from __future__ import annotations

import asyncio
import contextlib
import statistics
import time
from collections import deque
from typing import Any

from game_pilot.backends import GameBackend
from game_pilot.brains import HistoryFrame, NullStrategist, Strategist
from game_pilot.config import PilotConfig
from game_pilot.recorder import RunRecorder
from game_pilot.reflex import VisionReflex
from game_pilot.sentinel import VisualSentinel
from game_pilot.types import GamepadState, HighlightEvent, MacroStep, StrategyPlan


class GamePilotLoop:
    """Runs the non-blocking dual-brain control loop and writes complete session artifacts."""

    def __init__(
        self,
        *,
        config: PilotConfig,
        backend: GameBackend,
        reflex: VisionReflex | None,
        strategist: Strategist | None = None,
    ) -> None:
        self.cfg = config
        self.backend = backend
        self.reflex = reflex
        self.strategist = strategist or NullStrategist()
        self.sentinel = VisualSentinel(config.sentinel)
        self.recorder = RunRecorder(config.output, config.game.name)

    async def run(self) -> dict[str, Any]:
        if self.reflex is not None:
            await self.reflex.load()

        await self.backend.start()
        capture_info: dict[str, Any] = {"supported": False}
        if self.cfg.backend.capture_video:
            capture_info = await self.backend.start_capture(self.recorder.raw_capture_path)

        current_goal = self.cfg.game.initial_goal
        current_mode = "explore"
        reflex_hint = ""
        journal: list[str] = []
        history: deque[HistoryFrame] = deque(maxlen=max(2, self.cfg.brain.history_frames))
        macro_queue: deque[MacroStep] = deque()
        brain_task: asyncio.Task[StrategyPlan | None] | None = None
        last_brain_launch = -999.0

        reflex_ms_list: list[float] = []
        total_ms_list: list[float] = []
        action_counts: dict[str, int] = {}
        brain_calls = 0
        stuck_triggers = 0
        scene_triggers = 0

        t_start = time.perf_counter()
        tick = 0
        stop_requested = False

        try:
            while not stop_requested:
                elapsed = time.perf_counter() - t_start
                if self.cfg.duration_sec > 0 and elapsed >= self.cfg.duration_sec:
                    break
                if self.cfg.max_ticks > 0 and tick >= self.cfg.max_ticks:
                    break

                # Harvest completed async System-2 plan without ever stalling the reflex loop.
                if brain_task is not None and brain_task.done():
                    try:
                        plan = brain_task.result()
                    except Exception as exc:
                        self.recorder.record_trace(
                            {
                                "tick": tick,
                                "t_sec": round(elapsed, 3),
                                "source": "brain_error",
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        plan = None
                    if plan is not None:
                        current_goal = plan.goal or current_goal
                        current_mode = plan.mode or current_mode
                        reflex_hint = plan.reflex_hint
                        if plan.macro:
                            macro_queue.extend(plan.macro)
                        if plan.journal_note:
                            journal.append(plan.journal_note)
                            self.recorder.record_journal(elapsed, plan.journal_note)
                        if plan.highlight_title:
                            self.recorder.record_highlight(
                                HighlightEvent(
                                    t_sec=round(elapsed, 2),
                                    frame_seq=history[-1].seq if history else 0,
                                    tag=plan.highlight_tag or current_mode,
                                    title=plan.highlight_title,
                                    note=plan.journal_note,
                                )
                            )
                        if plan.should_stop:
                            stop_requested = True
                    brain_task = None

                t_tick0 = time.perf_counter()
                frame = await self.backend.next_frame(timeout_sec=5.0)
                t_now = time.perf_counter() - t_start
                srep = self.sentinel.observe(frame.image, t_now)

                # Decide whether to wake System-2 in the background.
                trigger_reason = ""
                if (
                    not isinstance(self.strategist, NullStrategist)
                    and brain_task is None
                    and not macro_queue
                ):
                    if srep.is_stuck:
                        trigger_reason = (
                            f"画面已连续静止 {srep.stuck_for_sec:.1f}s（疑似卡墙或等待确认）"
                        )
                        stuck_triggers += 1
                        self.sentinel.reset_stuck()
                    elif srep.scene_changed:
                        trigger_reason = f"检测到场景大幅切换（diff={srep.diff_score}）"
                        scene_triggers += 1
                        self.recorder.record_highlight(
                            HighlightEvent(
                                t_sec=round(t_now, 2),
                                frame_seq=frame.seq,
                                tag="scene",
                                title="场景切换",
                                note=f"diff={srep.diff_score}",
                            )
                        )
                    elif t_now - last_brain_launch >= self.cfg.brain.interval_sec and (
                        history or not self.cfg.reflex.enabled
                    ):
                        trigger_reason = "定期战略复盘与下一步规划"

                    if trigger_reason:
                        snap = list(history) + [
                            HistoryFrame(
                                t_sec=t_now, seq=frame.seq, action="CURRENT", image=frame.image
                            )
                        ]
                        last_brain_launch = t_now
                        brain_calls += 1
                        brain_task = asyncio.create_task(
                            self.strategist.plan(
                                game_name=self.cfg.game.name,
                                controls_summary=self.cfg.game.controls_summary,
                                current_goal=current_goal,
                                trigger_reason=trigger_reason,
                                history=snap,
                                journal=list(journal),
                            ),
                            name=f"strategist-{brain_calls}",
                        )

                # Execute queued deterministic macro step (highest priority), else System-1 reflex.
                if macro_queue:
                    step = macro_queue.popleft()
                    gstate = GamepadState(
                        buttons=step.buttons,
                        presses=step.presses,
                        left_stick=step.left_stick,
                        right_stick=step.right_stick,
                        ttl_ms=max(self.cfg.reflex.default_ttl_ms, step.duration_ms + 120),
                    )
                    await self.backend.send_action(gstate, hold_ms=step.duration_ms)
                    action_label = f"MACRO:{'+'.join(step.buttons or step.presses or ['WAIT'])}"
                    self.recorder.record_input(t_now, frame.seq, gstate, source="macro")
                    action_counts[action_label] = action_counts.get(action_label, 0) + 1
                    history.append(
                        HistoryFrame(
                            t_sec=t_now, seq=frame.seq, action=action_label, image=frame.image
                        )
                    )
                    self.recorder.maybe_save_keyframe(tick, t_now, action_label, frame.image)
                    self.recorder.record_trace(
                        {
                            "tick": tick,
                            "t_sec": round(t_now, 3),
                            "frame_seq": frame.seq,
                            "source": "macro",
                            "action": action_label,
                            "diff": srep.diff_score,
                            "goal": current_goal,
                            "mode": current_mode,
                        }
                    )
                    await asyncio.sleep(step.duration_ms / 1000.0)
                    # Brief inter-step release gap so edge-triggered UI menus see discrete clicks.
                    await asyncio.sleep(0.14)
                elif self.reflex is not None and self.cfg.reflex.enabled:
                    dec = await self.reflex.decide(
                        frame.image,
                        goal=current_goal,
                        actions=self.cfg.game.actions,
                        hint=reflex_hint,
                    )
                    spec = self.cfg.game.actions[dec.action_index]
                    gstate = spec.to_state(default_ttl_ms=self.cfg.reflex.default_ttl_ms)
                    await self.backend.send_action(gstate, hold_ms=spec.hold_ms)
                    self.recorder.record_input(t_now, frame.seq, gstate, source="reflex")
                    reflex_ms_list.append(dec.latency_ms)
                    action_counts[dec.action_name] = action_counts.get(dec.action_name, 0) + 1
                    history.append(
                        HistoryFrame(
                            t_sec=t_now, seq=frame.seq, action=dec.action_name, image=frame.image
                        )
                    )
                    self.recorder.maybe_save_keyframe(tick, t_now, dec.action_name, frame.image)
                    total_ms = round((time.perf_counter() - t_tick0) * 1000.0, 1)
                    total_ms_list.append(total_ms)
                    self.recorder.record_trace(
                        {
                            "tick": tick,
                            "t_sec": round(t_now, 3),
                            "frame_seq": frame.seq,
                            "source": "reflex",
                            "action": dec.action_name,
                            "conf": dec.confidence,
                            "reflex_ms": dec.latency_ms,
                            "total_ms": total_ms,
                            "diff": srep.diff_score,
                            "goal": current_goal,
                            "mode": current_mode,
                        }
                    )
                else:
                    # Pure brain-macro mode: pace gently while waiting for strategist macros.
                    history.append(
                        HistoryFrame(t_sec=t_now, seq=frame.seq, action="IDLE", image=frame.image)
                    )
                    self.recorder.maybe_save_keyframe(tick, t_now, "IDLE", frame.image)
                    await asyncio.sleep(0.25)

                tick += 1
        finally:
            if brain_task is not None and not brain_task.done():
                brain_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await brain_task
            stop_cap = await self.backend.stop_capture()
            await self.backend.stop()

        total_dur = max(0.001, time.perf_counter() - t_start)
        meta = {
            "game": self.cfg.game.name,
            "backend": self.cfg.backend.type,
            "brain": self.cfg.brain.type,
            "reflex_model": self.cfg.reflex.model if self.cfg.reflex.enabled else "disabled",
            "duration_sec": round(total_dur, 2),
            "ticks": tick,
            "effective_hz": round(tick / total_dur, 2),
            "median_reflex_ms": (
                round(statistics.median(reflex_ms_list), 1) if reflex_ms_list else 0.0
            ),
            "median_total_ms": (
                round(statistics.median(total_ms_list), 1) if total_ms_list else 0.0
            ),
            "brain_calls": brain_calls,
            "stuck_triggers": stuck_triggers,
            "scene_triggers": scene_triggers,
            "action_counts": action_counts,
            "capture": {"start": capture_info, "stop": stop_cap},
            "run_dir": str(self.recorder.dir),
        }
        self.recorder.finalize(meta)
        return meta
