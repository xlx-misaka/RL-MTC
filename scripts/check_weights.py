"""Compare safetensors metadata with the instantiated architecture, no GPU needed."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, Qwen3VLForConditionalGeneration

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rlmtc.config import PLANNER


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.getenv("MODEL", PLANNER))
    model_dir = parser.parse_args().model
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(cfg)
    model.tie_weights()
    expected = {key: list(val.shape) for key, val in model.state_dict().items()}
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_bytes())["weight_map"]
    else:
        with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as weights:
            index = dict.fromkeys(weights.keys(), "model.safetensors")
    if (
        "lm_head.weight" not in index
        and model.lm_head.weight is model.get_input_embeddings().weight
    ):
        expected.pop("lm_head.weight")
    if set(index) != set(expected):
        raise RuntimeError("different keys: " + str(sorted(set(index) ^ set(expected))[:8]))
    print(
        "Architecture and tensor index agree:",
        len(expected),
        "tensors",
        sum(val.numel() for val in model.parameters()),
        "parameters",
    )
    for shard in sorted(set(index.values())):
        with safe_open(model_dir / shard, framework="pt", device="cpu") as stream:
            keys = set(stream.keys())
            if keys != {key for key, value in index.items() if value == shard}:
                raise RuntimeError(f"tensor index mismatch: {shard}")
            for key in keys:
                if stream.get_slice(key).get_shape() != expected[key]:
                    raise RuntimeError(f"shape mismatch: {key}")
            print("shapes OK:", shard)


if __name__ == "__main__":
    main()
