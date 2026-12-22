"""Paired accuracy comparison using an image-grouped bootstrap."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_predictions(path: str | Path, limit: int | None = None) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if limit and len(result) >= limit:
            break
        row = json.loads(line)
        if row["id"] in result:
            raise ValueError(f"Duplicate prediction id: {row['id']}")
        result[row["id"]] = row
    return result


def compare(
    before_path: str | Path,
    after_path: str | Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    before = read_predictions(before_path, limit)
    after = read_predictions(after_path, limit)
    if not before or before.keys() != after.keys():
        raise ValueError("Different or empty sample sets")
    groups: dict[str, list[float]] = defaultdict(list)
    for key in before:
        if before[key]["image"] != after[key]["image"] or before[key]["solution"] != after[key]["solution"]:
            raise ValueError(f"Unmatched example: {key}")
        groups[before[key]["image"]].append(after[key]["correct"] - before[key]["correct"])
    items = [(sum(vals), len(vals)) for vals in groups.values()]
    rng = random.Random(42)
    samples: list[float] = []
    for _ in range(2000):
        diffs, counts = zip(*rng.choices(items, k=len(items)), strict=True)
        samples.append(100 * sum(diffs) / sum(counts))
    samples.sort()
    print(f"{len(before)} questions on {len(groups)} images")
    for label, rows in (("before", before), ("after", after)):
        accuracy = 100 * sum(row["correct"] for row in rows.values()) / len(rows)
        tool_rate = 100 * sum(bool(row["tool"]) for row in rows.values()) / len(rows)
        print(f"{label} accuracy {accuracy:.2f}%, tool calls {tool_rate:.2f}%")
    change_pp = 100 * sum(item[0] for item in items) / len(before)
    print(
        f"change {change_pp:.2f} pp, paired bootstrap 95% CI "
        f"[{samples[49]:.2f}, {samples[1949]:.2f}]"
    )
    return {
        "n": len(before),
        "images": len(groups),
        "change_pp": change_pp,
        "ci95_pp": [samples[49], samples[1949]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    compare(args.before, args.after)


if __name__ == "__main__":
    main()
