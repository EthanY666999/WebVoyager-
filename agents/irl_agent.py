from __future__ import annotations

import os
from typing import Dict, Any, List

import torch

from agents.base_agent import BaseAgent              # 你自己的基础 WebVoyager agent
from learning.reward_model import RewardModel, featurize_step


class IRLAgent(BaseAgent):
    """
    在原始 WebVoyager Agent 的基础上，加一层 IRL reward 评分。

    设计思路：
    - 仍然用 LLM 来产生命令（CLICK / TYPE ...）。
    - 每一步拿当前 observation + 生成的 action，构造一个 step dict。
    - 用 featurize_step(step) 把它变成特征向量，喂给 RewardModel 得到 reward 分数。
    - 如果 reward 太低，可以选择触发一次“反思重想”，再让 LLM 重新规划。
    """

    def __init__(
        self,
        *args,
        reward_ckpt_path: str = None,
        device: str | None = None,
        retry_threshold: float = -0.2,
        max_retry: int = 1,
        **kwargs,
    ):
        """
        额外参数：
        - reward_ckpt_path: 训练好的 reward_model.pt 路径
        - device: cpu / cuda
        - retry_threshold: 奖励低于这个值就尝试让 LLM 再想一次
        - max_retry: 每一步最多重试多少次
        """
        super().__init__(*args, **kwargs)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # 默认使用 learning/checkpoints/reward_model.pt
        if reward_ckpt_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            reward_ckpt_path = os.path.join(
                project_root, "learning", "checkpoints", "reward_model.pt"
            )

        if not os.path.exists(reward_ckpt_path):
            raise FileNotFoundError(
                f"[IRLAgent] Reward checkpoint not found: {reward_ckpt_path}"
            )

        self.reward_model = RewardModel.load(
            reward_ckpt_path, device=self.device
        )  # 你在 reward_model.py 里实现的 load()
        self.reward_model.eval()

        self.retry_threshold = retry_threshold
        self.max_retry = max_retry

        print(
            f"[IRLAgent] Loaded reward model from {reward_ckpt_path}, "
            f"device={self.device}"
        )

    # ------------------------------------------------------------------
    # 关键：覆盖 BaseAgent 的“决策”函数
    # 你的 base_agent 里函数名可能是 act() / step() / decide()，
    # 这里假设叫 act(observation, history)，你按自己的基类改一下名字即可。
    # ------------------------------------------------------------------
    def act(self, observation: Dict[str, Any], history: List[Dict[str, Any]]):
        """
        IRL 版本的 act：
        1. 调用原始 BaseAgent.act() 拿到一个 action_text
        2. 打包为 step dict，算 reward
        3. 如果 reward 太低，触发一次“反思重想”，重新问 LLM
        4. 返回最终的 action_text，同时把 reward 附在返回结果里（可选）
        """

        # 第一次正常决策
        action_text = super().act(observation, history)
        step = self._build_step_dict(observation, action_text)
        reward = self._compute_reward(step)

        tried = 0
        # 如果 reward 太低，则尝试让 LLM 再想一次
        while reward < self.retry_threshold and tried < self.max_retry:
            tried += 1
            # 这里我们简单地在历史里加一条“反思提示”
            reflect_msg = {
                "role": "system",
                "content": (
                    "Your previous action seems unhelpful for finishing the task. "
                    "Please reflect briefly and propose a better next action."
                ),
            }
            new_history = history + [
                {"role": "assistant", "content": action_text},
                reflect_msg,
            ]

            action_text = super().act(observation, new_history)
            step = self._build_step_dict(observation, action_text)
            reward = self._compute_reward(step)

        # 你可以把 reward 打到日志里
        print(f"[IRLAgent] action='{action_text}'  reward={reward:.4f}")

        # 如果你希望把 reward 传递回 run.py，可以返回 dict：
        # return {"action": action_text, "reward": reward}
        # 否则保持和原始 BaseAgent 一样，只返回 action_text：
        return action_text

    # ------------------------------------------------------------------
    # 辅助函数：构造 step，调用 reward model
    # ------------------------------------------------------------------
    def _build_step_dict(self, observation: Dict[str, Any], action_text: str):
        """
        构造一个和 convert_to_trajectory.py 里类似的 step dict，
        至少要包含 obs + action，方便 featurize_step 使用。
        """
        step = {
            "obs": {
                "url": observation.get("url", ""),
                "elements_text": observation.get("elements_text", ""),
                "screenshot_path": observation.get("screenshot_path", ""),
            },
            "action": action_text,
            # success 这里先填 False，训练 IRL 时会用到；在线打分可以忽略
            "success": False,
        }
        return step

    @torch.no_grad()
    def _compute_reward(self, step: Dict[str, Any]) -> float:
        """
        用 featurize_step + reward_model 计算 reward 得分（标量 float）
        """
        feat = featurize_step(step)  # -> List[float]
        x = torch.tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.reward_model(x)  # [1]
        # 这里直接用 logits 作为 reward（也可以 sigmoid 到 [0,1]）
        reward = logits.item()
        return reward