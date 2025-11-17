from __future__ import annotations
from typing import Dict, Any, List, Tuple


class IRLPolicy:
    """
    将来放你训练好的策略模型（比如 PyTorch 模型）.

    这里先做个壳，确保 IRLWebAgent 可以正常 import。
    """

    def __init__(self, config: Dict[str, Any] | None = None):
        self.config = config or {}

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, config: Dict[str, Any] | None = None) -> "IRLPolicy":
        # TODO: 以后在这里加载模型权重
        print(f"[IRLPolicy] (stub) loading checkpoint from {ckpt_path}")
        return cls(config)

    def choose_action(
        self,
        task: Dict[str, Any],
        observation: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Tuple[str, str]:
        """
        返回 (thought, action_text)
        现在先写成一个非常简单的占位版本，后面你用真实模型替换。
        """
        thought = "IRLPolicy stub: I am not trained yet, please use GPT fallback."
        action_text = "NOOP"  # 你可以改成某个安全动作，比如 SCROLL [DOWN]

        return thought, action_text