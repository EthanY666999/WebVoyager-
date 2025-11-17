from typing import Dict, Any, List


class WebAgent:
    """
    所有 Web Agent 的统一接口。

    - reset(task): 新任务开始时调用
    - act(observation): 给出一步决策，返回 thought + action_text
    """

    def __init__(self, name: str, config: Dict[str, Any] | None = None):
        self.name = name
        self.config = config or {}
        self.history: List[Dict[str, Any]] = []
        self.task: Dict[str, Any] | None = None

    def reset(self, task: Dict[str, Any]):
        """每个新任务开始前调用"""
        self.task = task
        self.history = []

    def act(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        子类必须实现。

        observation 约定包含（以后可以扩）：
        - screenshot_path / screenshot_b64
        - elements_text
        - url

        返回:
        {
            "thought": "...",
            "action_text": "CLICK [12]"  # WebVoyager 原有动作格式
        }
        """
        raise NotImplementedError("Subclasses must implement act()")