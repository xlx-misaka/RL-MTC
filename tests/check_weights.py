"""Compare safetensors metadata with the instantiated architecture, no GPU needed."""

import json
from pathlib import Path

from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, Qwen3VLForConditionalGeneration

p = Path("models/Qwen3-VL-8B-Instruct")
cfg = AutoConfig.from_pretrained(p, local_files_only=True)
with init_empty_weights():
    model = Qwen3VLForConditionalGeneration(cfg)
expected = {k: list(v.shape) for k, v in model.state_dict().items()}
index = json.loads((p / "model.safetensors.index.json").read_bytes())["weight_map"]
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
