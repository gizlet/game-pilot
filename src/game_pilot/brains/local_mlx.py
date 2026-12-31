"""Local Apple Silicon MLX System-2 tactical strategist (reusing Qwen3.5-4B-MLX-4bit).

Ideal for turn-based / card / puzzle games (e.g. Summit Table Texas Hold'em, Magic Tower)
where taking ~1.5-2.5s to read cards, UI buttons, and emit multi-step gamepad macros
(e.g. `left -> a` to Fold, `right -> a` to Raise) dramatically outperforms 1-token reflexes
while running 100% locally with zero external CLI or API dependency.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from game_pilot.brains import HistoryFrame, Strategist
from game_pilot.brains.cli import extract_json_object, parse_strategy_plan
from game_pilot.config import BrainConfig, resolve_default_model_path
from game_pilot.types import StrategyPlan


class LocalMlxStrategist(Strategist):
    """Generates structured JSON StrategyPlans (macros + journal notes) locally via mlx-vlm."""

    def __init__(self, config: BrainConfig) -> None:
        self.cfg = config
        self._model_path = config.model.strip() or resolve_default_model_path()
        self._model: Any = None
        self._processor: Any = None
        self._gen_fn: Any = None
        self._lock = asyncio.Lock()

    def _load_sync(self) -> None:
        import mlx_vlm

        model, processor = mlx_vlm.load(self._model_path)
        self._model = model
        self._processor = processor
        self._gen_fn = mlx_vlm.generate

    def _build_prompt(
        self,
        *,
        game_name: str,
        controls_summary: str,
        current_goal: str,
        trigger_reason: str,
        history: list[HistoryFrame],
        journal: list[str],
    ) -> str:
        ctrl = controls_summary or "方向键 up/down/left/right，确认 a，返回 b，菜单 start"
        # Intentionally do NOT feed self-generated journal history back to a 4B VLM,
        # otherwise text continuation inertia can override fresh visual perception.
        _ = (trigger_reason, history, journal)
        return (
            f"你是正在操控手柄玩《{game_name}》的策略玩家，只能根据眼前这张最新画面做判断。\n"
            f"手柄按键：{ctrl}\n"
            f"总目标：{current_goal}\n\n"
            "请仔细阅读画面中的中文文字、扑克牌面（如果有）、以及黄色高亮框目前停在哪个按钮上，"
            "然后严格只输出一个 JSON 对象（不要代码块、不要多余文字）：\n"
            "{\n"
            '  "highlighted": "当前黄色高亮按钮上的完整文字'
            '（例如 自己玩 / 弃牌 / 过牌 / 跟注 1,600 / 加注 / 返回）",\n'
            '  "want": "你这一步真正想点击的按钮文字（若未轮到你操作则写 等待）",\n'
            '  "goal": "下一步简短目标",\n'
            '  "mode": "menu|play|fold|call|raise|wait",\n'
            '  "macro": [{"buttons": ["按键名"], "presses": ["按键名"], "duration_ms": 90}],\n'
            '  "highlight_title": "若出现大底池/全下/获胜等高光填短标题，否则空字符串",\n'
            '  "journal_note": "一句话记录你看到的底牌、公共牌、底池以及操作理由"\n'
            "}\n"
            "铁律（必须严格遵守）：\n"
            "1. 只有当画面底部【没有】『弃牌/过牌/跟注/下注/加注』按钮，"
            "且显示『正在思考』『正在发牌』时，才允许等待（macro=[]）。\n"
            "   只要画面底部出现了『弃牌』『过牌/跟注』『下注/加注』三个行动按钮"
            "（或左侧写着『轮到你』），说明【必须由你出牌，否则牌局永远不会继续】，"
            "绝对不能写等待，macro 不能为空！\n"
            "2. 如果画面在『真人联网』/『联机』/『设置』等非单人界面：macro 只输出按 b 返回。\n"
            "3. 最重要！先对比 highlighted 和 want：\n"
            "   - 如果黄色高亮【已经】停在你想要的按钮上（highlighted == want，"
            "例如黄色高亮已经在『弃牌』上且你想弃牌，或已经在『自己玩』上）："
            '绝对不要按 left/right，必须只按一步 ["a"] 立刻确认！\n'
            "   - 如果黄色高亮不在你想要的按钮上"
            "（例如高亮在中间『跟注』而你想选左边『弃牌』）："
            "按 left 移到左边并按 a 确认"
            "（必须在 macro 数组里写两个独立对象，先 left 再 a，"
            "不要把两个键塞进同一个 buttons 数组）。\n"
            "   - 如果高亮在中间而你拿到强牌想选右边『下注/加注』："
            "在 macro 里写两个独立对象，先 right 再 a。\n"
            "4. 若弹出『确认全下？』（左『返回』、右『确认全下』）：手牌弱直接按 b 取消弹窗；"
            "手牌极强（大对子/两对/三条/顺子/同花）则切到右『确认全下』再按 a。\n"
            "5. buttons 每次只能放 1 个按键名：up/down/left/right/a/b/x/y/l1/r1/start/select。"
        )

    def _plan_sync(
        self,
        *,
        game_name: str,
        controls_summary: str,
        current_goal: str,
        trigger_reason: str,
        history: list[HistoryFrame],
        journal: list[str],
    ) -> StrategyPlan | None:
        from PIL import Image

        t0 = time.perf_counter()
        if not history:
            return None
        latest_img = history[-1].image.convert("RGB")
        # 640x480 keeps Chinese poker UI text, card ranks & suits crystal clear on M6.
        latest_img = latest_img.resize((640, 480), Image.Resampling.BILINEAR)

        prompt = self._build_prompt(
            game_name=game_name,
            controls_summary=controls_summary,
            current_goal=current_goal,
            trigger_reason=trigger_reason,
            history=history,
            journal=journal,
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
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

        res = self._gen_fn(
            self._model,
            self._processor,
            formatted,
            image=[latest_img],
            max_tokens=220,
            temperature=0.1,
            verbose=False,
        )
        text = res.text if hasattr(res, "text") else str(res)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        data = extract_json_object(text)
        if not data:
            return None
        plan = parse_strategy_plan(
            text,
            fallback_goal=current_goal,
            latency_ms=latency_ms,
        )
        # Safety post-processing for edge-triggered UIs:
        # 1) Split combined ["left", "a"] into sequential [left] -> [a] steps.
        # 2) If highlighted == want (non-empty) and the model emitted a stray direction,
        #    confirm directly with ["a"].
        from game_pilot.types import MacroStep

        normalized: list[MacroStep] = []
        for step in plan.macro:
            if len(step.buttons) > 1 and "a" in step.buttons:
                for b in step.buttons:
                    normalized.append(
                        MacroStep(buttons=[b], presses=[b], duration_ms=step.duration_ms)
                    )
            else:
                normalized.append(step)

        hl = str(data.get("highlighted") or "").strip()
        want = str(data.get("want") or "").strip()
        if (
            hl
            and want
            and want != "等待"
            and (hl == want or want in hl or hl in want)
            and normalized
            and normalized[0].buttons in (["left"], ["right"], ["up"], ["down"])
        ):
            normalized = [MacroStep(buttons=["a"], presses=["a"], duration_ms=90)]

        plan.macro = normalized
        return plan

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
        async with self._lock:
            if self._model is None:
                await asyncio.to_thread(self._load_sync)
            return await asyncio.to_thread(
                self._plan_sync,
                game_name=game_name,
                controls_summary=controls_summary,
                current_goal=current_goal,
                trigger_reason=trigger_reason,
                history=history,
                journal=journal,
            )
