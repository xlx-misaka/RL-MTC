"""Shared model roles for training and evaluation."""

from pathlib import Path

PLANNER = "models/Qwen3-VL-4B-Instruct"
READER = "models/Qwen3-VL-8B-Instruct"


def check_planner_path(model: str | Path) -> None:
    if Path(model).name.lower() in {"8b", Path(READER).name.lower()}:
        raise ValueError("8B is inference-only. Train the 4B planner instead.")
