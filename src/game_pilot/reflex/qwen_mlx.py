"""Fixed local System-1 vision reflex powered by Qwen3.5-4B-MLX-4bit.

Empirically chosen on Apple M6 (24 GB) across 12 real Gizlet game frames, a 24-item
position-debiased benchmark, an 8-way gamepad shootout, and a live Sunskip Tennis match:
  - 2.85 GB on disk, 3.44 GB peak Metal unified memory
  - ~257 ms median latency at 448x336 (~211 ms at 320x240)
  - 91.7% debiased accuracy with zero option-slot bias ([6, 6, 6, 6])
  - Zero autoregressive decoding: single prefill forward pass reading exact digit logits.
"""
from __future__ import annotations

import asyncio
import math
import sys
import time
from typing import Any

from PIL import Image

from game_pilot.config import ReflexConfig
from game_pilot.reflex import VisionReflex
from game_pilot.types import ActionSpec, ReflexDecision


def build_reflex_prompt(goal: str, actions: list[ActionSpec], hint: str = "") -> str:
    """Build an unambiguous screen-space choice prompt for single-token logit scoring."""
    lines = [f"{i + 1}. {a.name}：{a.description}" for i, a in enumerate(actions)]
    hint_line = f"即时提示：{hint}\n" if hint else ""
    return (
        f"你是掌机游戏手柄控制器，根据当前画面直接选出下一步动作。\n"
        f"当前目标：{goal}\n"
        f"{hint_line}"
        f"可选动作：\n" + "\n".join(lines) + "\n"
        f"只输出最合适动作的单个数字编号（1-{len(actions)}），不要输出其他任何字符。"
    )


class Qwen35MlxReflex(VisionReflex):
    """Single-forward logit scorer on Apple Silicon MLX using Qwen3.5-4B-MLX-4bit."""

    def __init__(self, config: ReflexConfig) -> None:
        self.cfg = config
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._gen_mod: Any = None
        self._digit_ids: dict[int, list[int]] = {}
        self._lock = asyncio.Lock()

    def _load_sync(self) -> None:
        try:
            import mlx_vlm
        except ImportError as exc:
            raise RuntimeError(
                "mlx-vlm is required for local Qwen3.5-4B inference on Apple Silicon "
                "(install with `uv pip install -e '.[mlx]'`)."
            ) from exc

        model, processor = mlx_vlm.load(self.cfg.model)
        self._model = model
        self._processor = processor
        self._tokenizer = getattr(processor, "tokenizer", processor)
        self._gen_mod = sys.modules["mlx_vlm.generate"]

    def _get_option_token_ids(self, count: int) -> list[int]:
        if count < 1 or count > 9:
            raise ValueError(f"Single-token logit reflex supports 1-9 actions, got {count}")
        cached = self._digit_ids.get(count)
        if cached is not None:
            return cached
        ids = [
            self._tokenizer.encode(str(i + 1), add_special_tokens=False)[-1]
            for i in range(count)
        ]
        self._digit_ids[count] = ids
        return ids

    def _decide_sync(
        self,
        image: Image.Image,
        goal: str,
        actions: list[ActionSpec],
        hint: str,
    ) -> ReflexDecision:
        from mlx_vlm.utils import prepare_inputs

        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        if self.cfg.width > 0 and self.cfg.height > 0:
            rgb = rgb.resize((self.cfg.width, self.cfg.height), Image.Resampling.BILINEAR)

        prompt_text = build_reflex_prompt(goal, actions, hint)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        try:
            formatted = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
        except TypeError:
            formatted = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )

        inputs = prepare_inputs(
            self._processor,
            images=[rgb],
            prompts=formatted,
            add_special_tokens=False,
        )
        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values", None)
        mask = inputs.get("attention_mask", None)
        extra = {
            k: v
            for k, v in inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }

        token, logprobs = next(
            self._gen_mod.generate_step(
                input_ids,
                self._model,
                pixel_values,
                mask,
                max_tokens=1,
                temperature=0.0,
                **extra,
            )
        )

        digit_ids = self._get_option_token_ids(len(actions))
        sel_lp = [float(logprobs[tid].item()) for tid in digit_ids]
        peak = max(sel_lp)
        exps = [math.exp(x - peak) for x in sel_lp]
        total = sum(exps)
        probs = [round(e / total, 4) for e in exps]
        pred_idx = max(range(len(probs)), key=probs.__getitem__)

        raw_id = int(token.item()) if hasattr(token, "item") else int(token)
        raw_tok = self._tokenizer.decode([raw_id])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return ReflexDecision(
            action_name=actions[pred_idx].name,
            action_index=pred_idx,
            confidence=probs[pred_idx],
            probabilities=probs,
            latency_ms=latency_ms,
            raw_token=raw_tok,
        )

    async def load(self) -> None:
        async with self._lock:
            if self._model is not None:
                return
            await asyncio.to_thread(self._load_sync)
            # Warm up Metal shaders with a tiny dummy frame so the first live tick is fast.
            dummy = Image.new("RGB", (max(64, self.cfg.width), max(64, self.cfg.height)), (0, 0, 0))
            warm_actions = [
                ActionSpec("LEFT", "往屏幕左边移动", buttons=["left"]),
                ActionSpec("RIGHT", "往屏幕右边移动", buttons=["right"]),
            ]
            await asyncio.to_thread(self._decide_sync, dummy, "warmup", warm_actions, "")

    async def decide(
        self,
        image: Image.Image,
        goal: str,
        actions: list[ActionSpec],
        hint: str = "",
    ) -> ReflexDecision:
        async with self._lock:
            if self._model is None:
                await asyncio.to_thread(self._load_sync)
            return await asyncio.to_thread(self._decide_sync, image, goal, actions, hint)
