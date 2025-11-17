from __future__ import annotations

import os
import json
from glob import glob
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from learning.reward_model import RewardModel, featurize_step


# --------- 路径配置：自动从当前文件推到项目根目录 ---------
# 当前文件:  webvoyager/learning/train_irl.py
# 项目根:   webvoyager/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_ROOT = os.path.join(PROJECT_ROOT, "WebVoyager", "results")
CKPT_PATH = os.path.join(PROJECT_ROOT, "learning", "checkpoints", "reward_model.pt")


class IRLStepDataset(Dataset):
    """
    把所有轨迹里的 (step, success_label) 展平成一个数据集.
    """

    def __init__(self, features: List[List[float]], labels: List[int]):
        assert len(features) == len(labels)
        self.x = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def load_all_steps(result_root: str) -> Tuple[List[List[float]], List[int]]:
    """
    遍历所有 WebVoyager/results/**/examples/**/trajectory.json

    返回:
        features: List[[float]]
        labels:   List[int]  (1: success, 0: failure)
    """
    features: List[List[float]] = []
    labels: List[int] = []

    # 递归搜索所有 trajectory.json
    pattern = os.path.join(result_root, "**", "trajectory.json")
    all_paths = glob(pattern, recursive=True)

    # 只保留路径中同时包含 WebVoyager 和 examples 的
    paths = [
        p for p in all_paths
        if ("WebVoyager" in p) and ("examples" in p)
    ]

    print(f"[train_irl] Found {len(paths)} trajectory files.")

    for traj_path in paths:
        try:
            with open(traj_path, "r", encoding="utf-8") as f:
                traj = json.load(f)
        except Exception as e:
            print(f"[train_irl] Failed to load {traj_path}: {e}")
            continue

        if not traj:
            continue

        # 这里假设每步都有 success 字段 (前面转换脚本已经写了；目前可以先全设 0/1 占位)
        for step in traj:
            success = bool(step.get("success", False))
            y = 1 if success else 0

            x = featurize_step(step)
            features.append(x)
            labels.append(y)

    print(f"[train_irl] Total steps: {len(features)}")
    return features, labels


def train(
    result_root: str = RESULT_ROOT,
    ckpt_path: str = CKPT_PATH,
    batch_size: int = 64,
    num_epochs: int = 5,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    # 1. 读数据
    features, labels = load_all_steps(result_root)
    if len(features) == 0:
        print("[train_irl] No data found, please make sure trajectory.json exists.")
        print(f"[train_irl] result_root = {result_root}")
        return

    input_dim = len(features[0])
    print(f"[train_irl] Feature dim = {input_dim}")

    dataset = IRLStepDataset(features, labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 2. 定义模型/优化器
    model = RewardModel(input_dim=input_dim, hidden_dim=64).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    # 3. 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)            # [B]
            loss = criterion(logits, y)  # y: float(0/1)

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += loss.item() * x.size(0)
            # 简单算个二分类准确率
            preds = (torch.sigmoid(logits) > 0.5).float()
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

        avg_loss = total_loss / total_samples
        acc = total_correct / total_samples
        print(f"[Epoch {epoch+1}/{num_epochs}] loss={avg_loss:.4f} acc={acc:.4f}")

    # 4. 保存 checkpoint
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    model.save(ckpt_path)
    print(f"[train_irl] Saved reward model to {ckpt_path}")


if __name__ == "__main__":
    train()
