"""Shared paths, model identifiers, defaults, and configuration validators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rlmtc import CONFIG_DIR

PLANNER = "models/Qwen3-VL-4B-Instruct"
READER = "models/Qwen3-VL-8B-Instruct"
MODEL_ALIASES: dict[str, str] = {
    "4b": PLANNER,
    "8b": READER,
}

DEFAULT_IMAGE_TOKENS = 768
DEFAULT_EVAL_BATCH_SIZE = 4
DEFAULT_COLLAB_BATCH_SIZE = 12
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_COLLAB_MAX_NEW_TOKENS = 1024
COLLAB_EDIT_MODES: tuple[str, ...] = ("overlay", "zoom")
DEFAULT_COLLAB_EDIT_MODE = "overlay"
DEFAULT_VALIDATE_LIMIT = 128
ENGINES: tuple[str, ...] = ("vllm", "transformers")


def load_training_config(path: Path | None = None) -> dict[str, Any]:
    """Load the canonical training profile configuration."""
    target = path or (CONFIG_DIR / "training.json")
    return json.loads(target.read_text(encoding="utf-8"))


def resolve_model_dir(model: str) -> str:
    """Resolve short aliases ('4b', '8b') to local model directories."""
    key = model.strip().lower()
    return MODEL_ALIASES.get(key, model.strip())


def check_planner_path(model: str | Path) -> None:
    """Prevent accidentally launching training on the inference-only 8B reader."""
    if Path(model).name.lower() in {"8b", Path(READER).name.lower()}:
        raise ValueError("8B is inference-only. Train the 4B planner instead.")


def validate_batch_boundary(prefix: int, total: int, batch_size: int) -> None:
    """Ensure a partial evaluation prefix fits the split and ends on a batch boundary."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if prefix < 0:
        raise ValueError("prefix must be >= 0")
    if total > 0 and prefix > total:
        raise ValueError(f"prefix ({prefix}) exceeds selection size ({total})")
    if prefix > 0 and (total == 0 or prefix < total) and prefix % batch_size != 0:
        raise ValueError("prefix must end on a batch boundary")
