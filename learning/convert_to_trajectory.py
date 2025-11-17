import os
import json
import re
from glob import glob


def parse_action(action_text: str):
    action_text = (action_text or "").strip()

    if action_text.startswith("CLICK"):
        m = re.search(r"\[(\d+)\]", action_text)
        return {"type": "CLICK", "target_idx": int(m.group(1)) if m else None}

    if action_text.startswith("TYPE"):
        m1 = re.search(r'"(.*?)"', action_text)
        m2 = re.search(r"\[(\d+)\]", action_text)
        return {
            "type": "TYPE",
            "content": m1.group(1) if m1 else None,
            "target_idx": int(m2.group(1)) if m2 else None,
        }

    return {"type": "UNKNOWN"}


def find_all_task_dirs(project_root: str):
    """
    在整个项目里递归搜索所有包含 interact_messages.json 的目录，
    只保留路径中包含 'WebVoyager' 且 'examples' 的那些（也就是 web 任务）。
    """
    pattern = os.path.join(project_root, "**", "interact_messages.json")
    all_json = glob(pattern, recursive=True)

    task_dirs = []
    for p in all_json:
        # 只保留 WebVoyager 的 examples 目录
        if ("WebVoyager" in p) and ("examples" in p):
            task_dirs.append(os.path.dirname(p))

    task_dirs = sorted(set(task_dirs))
    print(f"[convert] found {len(task_dirs)} task dirs.")
    return task_dirs


def convert_one_task(task_dir: str):
    json_path = os.path.join(task_dir, "interact_messages.json")
    if not os.path.exists(json_path):
        print(f"  [skip] {task_dir} (no interact_messages.json)")
        return

    print(f"  [load] {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        steps_raw = json.load(f)

    trajectory = []

    for i, step in enumerate(steps_raw):
        iter_id = step.get("iter", i)
        action_text = step.get("action", step.get("assistant_action", ""))

        traj_step = {
            "step": iter_id,
            "obs": {
                "screenshot_path": os.path.join(task_dir, f"screenshot{iter_id}.png"),
                "elements_text": step.get("elements", step.get("elements_text", "")),
                "url": step.get("url", ""),
            },
            "action": action_text,
            "parsed_action": parse_action(action_text),
            "done": False,
            "success": False,
        }
        trajectory.append(traj_step)

    if trajectory:
        trajectory[-1]["done"] = True

    out_path = os.path.join(task_dir, "trajectory.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(trajectory, f, ensure_ascii=False, indent=2)

    print(f"  [ok] wrote {out_path} (steps={len(trajectory)})")


def main():
    # 当前文件的上一级，就是项目根目录 webvoyager/
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("[convert] project_root:", project_root)

    task_dirs = find_all_task_dirs(project_root)
    if not task_dirs:
        print("[convert] no task dirs found. exit.")
        return

    for task_dir in task_dirs:
        print(f"[task] {task_dir}")
        convert_one_task(task_dir)


if __name__ == "__main__":
    main()