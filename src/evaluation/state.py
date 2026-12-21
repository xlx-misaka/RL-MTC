"""Persist evaluation identity and validate ordered JSONL progress before GPU work."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from src.train import vtool
from src.train.checkpoint import adapter_profile


def image_budget(tokens, adapter):
    if tokens is None and adapter:
        tokens = adapter_profile(adapter).get("image_tokens")
    if tokens is not None and tokens < 1:
        raise ValueError("--image-tokens must be positive")
    return tokens if tokens is not None else 896


def evaluation_rows(data, split, limit):
    if split == "table_val":
        rows = vtool.table_validation(data)
        raw = json.dumps(rows, sort_keys=True).encode()
    else:
        raw = (data / f"{split}.jsonl").read_bytes()
        rows = list(map(json.loads, raw.splitlines()))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty split or duplicate IDs")
    if split == "chart_val" and 0 < limit < len(rows):
        groups = defaultdict(list)
        for r in rows:
            groups[r["source"]].append(r)
        # Allocate by largest remainder. Keep source order for full evaluations.
        quotas = {k: limit * len(g) // len(rows) for k, g in groups.items()}
        order = sorted(groups, key=lambda k: (-(limit * len(groups[k]) % len(rows)), k))
        for k in order[:limit - sum(quotas.values())]:
            quotas[k] += 1
        rng = random.Random(42)
        rows = [r for k in sorted(groups) for r in rng.sample(groups[k], quotas[k])]
        rng.shuffle(rows)
    return rows[:limit or None], hashlib.sha256(raw).hexdigest()


def prepare(args, manifest):
    if args.limit < 0 or args.max_new_tokens < 1:
        raise ValueError("Invalid limit or token budget")
    args.image_tokens = image_budget(args.image_tokens, args.adapter)
    rows, digest = evaluation_rows(args.data, args.split, args.limit)
    config = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("resume", "out")
    }
    if args.adapter:
        dependency = adapter_profile(args.adapter).get("sft_identity")
        if dependency:
            config["sft_identity"] = dependency
    config["split_sha256"] = digest
    config["selection_sha256"] = hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()
    config["tools_sha256"] = hashlib.sha256(
        Path(vtool.__file__).read_bytes()
    ).hexdigest()
    for key in ("model", "planner", "reader", "adapter", "data"):
        if config.get(key):
            path = Path(config[key]).resolve()
            config[key] = str(path)
            if key != "data":
                config[key + "_weights"] = {
                    p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                    for p in path.glob("*")
                    if p.suffix in (".safetensors", ".bin", ".json")
                }
    if getattr(args, "resume", False) and manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous != config:
            changed = sorted(
                k
                for k in set(config) | set(previous)
                if previous.get(k) != config.get(k)
            )
            raise ValueError(
                f"Resume configuration mismatch: {changed}. Use a new --out."
            )
    else:
        if args.out.exists():
            raise FileExistsError(
                f"Existing output: {args.out}. Use --resume with its saved config or a new --out."
            )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    return rows


def completed(path, rows):
    if not path.exists():
        return []
    results = []
    with path.open("rb") as f:
        for index, line in enumerate(f):
            if not line.endswith(b"\n"):
                raise ValueError(
                    f"Incomplete record at {path}:{index + 1}. Check the last line before resuming."
                )
            result = json.loads(line)
            if index >= len(rows) or result["id"] != rows[index]["id"]:
                raise ValueError(f"Unexpected ID at {path}:{index + 1}")
            results.append(result)
    return results
