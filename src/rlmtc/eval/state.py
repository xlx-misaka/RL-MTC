"""Persist evaluation identity and validate ordered JSONL progress before GPU work."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from rlmtc.config import DEFAULT_IMAGE_TOKENS
from rlmtc.tools import visual
from rlmtc.train.checkpoint import adapter_profile


def image_budget(tokens: int | None, adapter: str | Path | None) -> int:
    if tokens is None and adapter:
        tokens = adapter_profile(adapter).get("image_tokens")
    if tokens is not None and tokens < 1:
        raise ValueError("--image-tokens must be positive")
    return tokens if tokens is not None else DEFAULT_IMAGE_TOKENS


def evaluation_rows(
    data_dir: Path,
    split: str,
    limit: int,
) -> tuple[list[dict[str, Any]], str]:
    if split == "table_val":
        rows = visual.table_validation(data_dir)
        raw = json.dumps(rows, sort_keys=True).encode()
    else:
        raw = (data_dir / f"{split}.jsonl").read_bytes()
        rows = list(map(json.loads, raw.splitlines()))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty split or duplicate IDs")
    if split == "chart_val" and 0 < limit < len(rows):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[row["source"]].append(row)
        quotas = {key: limit * len(group) // len(rows) for key, group in groups.items()}
        order = sorted(
            groups,
            key=lambda key: (-(limit * len(groups[key]) % len(rows)), key),
        )
        for key in order[: limit - sum(quotas.values())]:
            quotas[key] += 1
        rng = random.Random(42)
        rows = [
            row
            for key in sorted(groups)
            for row in rng.sample(groups[key], quotas[key])
        ]
        rng.shuffle(rows)
    return rows[: limit or None], hashlib.sha256(raw).hexdigest()


def prepare(args: Any, manifest_path: Path) -> list[dict[str, Any]]:
    if args.limit < 0 or args.max_new_tokens < 1:
        raise ValueError("Invalid limit or token budget")
    args.image_tokens = image_budget(args.image_tokens, args.adapter)
    rows, digest = evaluation_rows(args.data, args.split, args.limit)
    config: dict[str, Any] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("resume", "out")
    }
    if args.adapter:
        dependency = adapter_profile(args.adapter).get("sft_identity")
        if dependency:
            config["sft_identity"] = dependency
    config["split_sha256"] = digest
    config["selection_sha256"] = hashlib.sha256(
        json.dumps([row["id"] for row in rows]).encode()
    ).hexdigest()
    config["tools_sha256"] = hashlib.sha256(
        Path(visual.__file__).read_bytes()
    ).hexdigest()
    for key in ("model", "planner", "reader", "adapter", "data"):
        if config.get(key):
            path = Path(config[key]).resolve()
            config[key] = str(path)
            if key != "data":
                config[f"{key}_weights"] = {
                    item.name: [item.stat().st_size, item.stat().st_mtime_ns]
                    for item in path.glob("*")
                    if item.suffix in (".safetensors", ".bin", ".json")
                }
    if getattr(args, "resume", False) and manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != config:
            changed = sorted(
                key
                for key in set(config) | set(previous)
                if previous.get(key) != config.get(key)
            )
            raise ValueError(
                f"Resume configuration mismatch: {changed}. Use a new --out."
            )
    else:
        if args.out.exists():
            raise FileExistsError(
                f"Existing output: {args.out}. Use --resume with its saved config or a new --out."
            )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("x", encoding="utf-8") as dest:
            json.dump(config, dest, ensure_ascii=False, indent=2)
    return rows


def completed(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    results: list[dict[str, Any]] = []
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            if not line.endswith(b"\n"):
                raise ValueError(
                    f"Incomplete record at {path}:{index + 1}. Check the last line before resuming."
                )
            record = json.loads(line)
            if index >= len(rows) or record["id"] != rows[index]["id"]:
                raise ValueError(f"Unexpected ID at {path}:{index + 1}")
            results.append(record)
    return results
