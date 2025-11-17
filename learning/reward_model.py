from __future__ import annotations

import os
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ====== 一些简单的 action 类型约定 ======
ACTION_TYPES = ["CLICK", "TYPE", "SCROLL", "NOOP", "UNKNOWN"]
ACTION2IDX = {a: i for i, a in enumerate(ACTION_TYPES)}


def encode_action(parsed_action: Dict[str, Any]) -> List[float]:
    """
    把 parsed_action 变成 one-hot + 简单数值特征
    parsed_action 例子:
        {"type": "CLICK", "target_idx": 12}
        {"type": "TYPE", "content": "iphone 17", "target_idx": 4}
    """
    one_hot = [0.0] * len(ACTION_TYPES)
    a_type = parsed_action.get("type", "UNKNOWN")
    if a_type not in ACTION2IDX:
        a_type = "UNKNOWN"
    one_hot[ACTION2IDX[a_type]] = 1.0

    # 额外两个简单特征: target_idx 是否存在 / content 长度
    idx = parsed_action.get("target_idx")
    has_idx = 0.0 if idx is None else 1.0

    content = parsed_action.get("content", "")
    if not isinstance(content, str):
        content = str(content)
    content_len = min(len(content) / 50.0, 1.0)  # 简单归一化

    return one_hot + [has_idx, content_len]


def featurize_step(step: Dict[str, Any], max_steps: int = 20) -> List[float]:
    """
    把一个 step(dict) 转成数值特征 list[float]。
    目前是非常简单的 baseline，以后你可以在这里接入更强的视觉/文本 encoder。
    step 结构示例:
    {
      "step": 0,
      "obs": {
        "screenshot_path": "...",
        "elements_text": ["xxx", "yyy", ...] 或 字符串,
        "url": "https://..."
      },
      "action": "CLICK [12]",
      "parsed_action": {...},
      "done": false,
      "success": false
    }
    """
    features: List[float] = []

    # 1. step index (归一化到 0~1)
    step_idx = float(step.get("step", 0))
    features.append(step_idx / float(max_steps))

    # 2. action 特征
    parsed = step.get("parsed_action", {"type": "UNKNOWN"})
    features.extend(encode_action(parsed))

    # 3. elements_text 的长度/标点等简单信息
    elements = step.get("obs", {}).get("elements_text", "")
    if isinstance(elements, list):
        text = " ".join(str(x) for x in elements)
    else:
        text = str(elements)

    text_len = len(text)
    features.append(min(text_len / 500.0, 1.0))  # 文本长度

    # 是否包含数字（比如价格/日期）
    has_digit = any(ch.isdigit() for ch in text)
    features.append(1.0 if has_digit else 0.0)

    # 4. URL 简单特征: 深度 / 是否有 query
    url = step.get("obs", {}).get("url", "")
    depth = url.count("/") / 10.0
    features.append(min(depth, 1.0))
    has_query = "?" in url
    features.append(1.0 if has_query else 0.0)

    return features


# ====== 奖励模型定义 ======

class RewardModel(nn.Module):
    """
    一个简单的两层 MLP，把 step 特征 -> 标量 logit，越大代表“越像成功行为”。
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, input_dim]
        返回: [B, 1] logit
        """
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        logit = self.fc_out(h)
        return logit.squeeze(-1)  # [B]

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, input_dim: int, device: str = "cpu") -> "RewardModel":
        model = cls(input_dim)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        model.to(device)
        model.eval()
        return model

    def save(self, ckpt_path: str):
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({"model": self.state_dict()}, ckpt_path)


def compute_reward(model: RewardModel, step: Dict[str, Any], device: str = "cpu") -> float:
    """
    推理阶段：给一个 step，用训练好的 reward_model 输出一个标量 reward（float）。
    """
    feats = featurize_step(step)
    x = torch.tensor(feats, dtype=torch.float32, device=device).unsqueeze(0)  # [1, D]
    with torch.no_grad():
        logit = model(x).item()
    return float(logit)