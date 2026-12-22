"""RL-MTC: visual tool planning and verification with Qwen3-VL."""

import os
from pathlib import Path

__version__ = "0.2.0"

_env_root = os.getenv("RLMTC_ROOT")
REPO_ROOT = Path(_env_root).resolve() if _env_root else Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
CONFIG_DIR = REPO_ROOT / "configs"
