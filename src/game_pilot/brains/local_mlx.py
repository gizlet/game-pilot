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
        recent_actions = ", ".join(f"{h.t_sec:.1f}s:{h.action}" for h in history[-4:]) or "无"
        recent_notes = "\n".join(f"- {n}" for n in journal[-3:]) or "（刚开始）"
        ctrl = controls_summary or "方向键 up/down/left/right，确认 a，返回 b，菜单 start"
        return (
            f"你是正在操控手柄玩《{game_name}》的策略玩家。\n"
            f"手柄按键：{ctrl}\n"
            f"当前目标：{current_goal}\n"
            f"最近动作：{recent_actions}\n"
            f"最近笔记：\n{recent_notes}\n\n"
            "请仔细阅读画面中的中文文字、扑克牌面（如果有）、以及黄色高亮选中了哪个按钮，"
            "然后严格只输出一个 JSON 对象（不要代码块、不要多余文字）：\n"
            "{\n"
            '  "seen": "简述当前画面处于什么界面、黄色高亮在哪个按钮上、你的手牌和公共牌是什么",\n'
            '  "goal": "下一步简短目标",\n'
            '  "mode": "menu|play|fold|call|raise|wait",\n'
            '  "macro": [{"buttons": ["按键名"], "presses": ["按键名"], "duration_ms": 90}],\n'
            '  "highlight_title": "若出现大底池/全下/获胜等高光填短标题，否则空字符串",\n'
            '  "journal_note": "一句话记录牌局观察与操作理由"\n'
            "}\n"
            "按键选择规则（非常重要，禁止照抄模板，必须按画面决定）：\n"
            "- 如果画面在『真人联网』/『联机』/『设置』/『排名』等非单人牌桌界面："
            '只按 ["b"] 返回！\n'
            "- 如果画面在主菜单且黄色高亮已经在『自己玩』或单人开局按钮上："
            '直接按 ["a"]，不要乱按方向键！\n'
            "- 如果画面显示『正在思考』『正在发牌』『跳过动画』或未轮到你行动："
            "macro 必须为 []（等待）。\n"
            "- 如果画面弹出『确认全下？』（左『返回』、右『确认全下』）：\n"
            "  * 手牌强（大对子/两对/三条/顺子/同花/顶对强踢脚）想接全下："
            '若高亮在左『返回』则依次按 ["right"] 再按 ["a"]；\n'
            "  * 手牌弱（高牌/小散牌）不想全下："
            '直接按 ["b"] 取消弹窗，下一轮立刻按 ["left"] 再按 ["a"] 弃牌！\n'
            "- 如果轮到你在牌桌底部三选一"
            "（左『弃牌』、中『过牌/跟注/全下跟注』、右『下注/加注』）：\n"
            '  * 默认高亮通常在中间按钮；想选左边『弃牌』就输出两步 ["left"] 然后 ["a"]；\n'
            '  * 想选中间『过牌/跟注』就直接输出一步 ["a"]；\n'
            '  * 拿到强牌想选右边『下注/加注』就输出两步 ["right"] 然后 ["a"]；\n'
            '  * 若已进入调整加注金额界面，按 ["a"] 确认下注额或 ["b"] 返回。\n'
            "- buttons 只能是：up, down, left, right, a, b, x, y, l1, r1, start, select。"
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
        return parse_strategy_plan(
            text,
            fallback_goal=current_goal,
            latency_ms=latency_ms,
        )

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
