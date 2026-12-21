"""Compare safetensors metadata with the instantiated architecture, no GPU needed."""

import argparse
import json
import os
from pathlib import Path

from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, Qwen3VLForConditionalGeneration

from src.weights import PLANNER

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--model", type=Path, default=os.getenv("MODEL", PLANNER))
p = cli.parse_args().model
cfg = AutoConfig.from_pretrained(p, local_files_only=True)
with init_empty_weights():
    model = Qwen3VLForConditionalGeneration(cfg)
model.tie_weights()
expected = {k: list(v.shape) for k, v in model.state_dict().items()}
index_path = p / "model.safetensors.index.json"
if index_path.exists():
    index = json.loads(index_path.read_bytes())["weight_map"]
else:
    with safe_open(p / "model.safetensors", framework="pt", device="cpu") as weights:
        index = dict.fromkeys(weights.keys(), "model.safetensors")
# Safetensors can omit a shared output projection when it aliases the input.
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
    sum(v.numel() for v in model.parameters()),
    "parameters",
)
for shard in sorted(set(index.values())):
    with safe_open(p / shard, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if keys != {k for k, v in index.items() if v == shard}:
            raise RuntimeError("tensor index mismatch: " + shard)
        for k in keys:
            if f.get_slice(k).get_shape() != expected[k]:
                raise RuntimeError("shape mismatch: " + k)
        print("shapes OK:", shard)
