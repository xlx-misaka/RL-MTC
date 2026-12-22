"""Extract validated SFT actions from ReFocus teacher trajectories.

Never executes teacher code or copies teacher reasoning into user prompts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rlmtc.tools.visual import parse, question_text, regions, reward

# Accept one literal edit followed by display of that result.
EDIT_PATTERN = re.compile(
    r"(?P<var>\w+)\s*=\s*focus_on_(?P<axis>[xy])_values_with_(?P<op>draw|highlight)"
    r"\(image_1,\s*(?P<labels>\[.*?\]),\s*(?P=axis)_values_bbox\)\s+"
    r"display\((?P=var)\)"
)


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def extract_action(row: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any] | None:
    turns = raw["thoughts"]
    if not turns or "FINAL ANSWER:" not in turns[-1]:
        return None
    if not reward(turns[-1].rsplit("FINAL ANSWER:", 1)[1], row["solution"]):
        return None
    edited = (raw["edited_image"] or {}).get("bytes")
    if len(turns) == 1:
        if not edited and "ACTION 0: No action needed" in turns[0] and "```" not in turns[0]:
            return {"tool": "direct", "ids": []}
        return None
    if len(turns) != 2 or not edited:
        return None
    blocks = re.findall(r"```python\s*(.*?)```", turns[0], re.DOTALL)
    match = EDIT_PATTERN.fullmatch(blocks[0].strip()) if len(blocks) == 1 else None
    if not match:
        return None
    try:
        labels = ast.literal_eval(match["labels"])
    except (ValueError, SyntaxError):
        return None
    if not isinstance(labels, list) or not all(
        isinstance(item, str) and item.strip() for item in labels
    ):
        return None
    boxes = regions(row)
    axis_prefix = match["axis"].upper()
    ids: list[str] = []
    for label in labels:
        keys = [
            key
            for key, (text, _) in boxes.items()
            if key.startswith(axis_prefix) and text == label
        ]
        if len(keys) != 1:
            return None
        ids.append(keys[0])
    focus = raw["focus_areas_bbox"]
    if not focus or any(len(focus[key]) != len(ids) for key in ("x1", "y1", "x2", "y2")):
        return None
    rects = zip(*(focus[key] for key in ("x1", "y1", "x2", "y2")), strict=True)
    if Counter(rects) != Counter(tuple(boxes[key][1]) for key in ids):
        return None
    tool = "box" if match["op"] == "draw" else "highlight"
    return parse(json.dumps({"tool": tool, "ids": ids}), boxes)


def prepare_teacher(
    rows: list[dict[str, Any]],
    parquet_path: Path,
) -> dict[str, dict[str, Any]]:
    import pyarrow.parquet as pq

    pool = {row["id"]: row for row in rows if row["id"].startswith("chart_train-")}
    columns = ["id", "extra_info", "thoughts", "edited_image", "focus_areas_bbox"]
    records: list[dict[str, Any]] = []
    index = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=64, columns=columns):
        for raw in batch.to_pylist():
            row = pool.pop(f"chart_train-{index}", None)
            index += 1
            if row is None:
                continue
            if (
                raw["id"] != row["figure_id"]
                or raw["extra_info"]["question"].strip() != question_text(row)
            ):
                raise ValueError(f"ReFocus row mismatch: {row['id']}")
            call = extract_action(row, raw)
            if call:
                records.append({"id": row["id"], "sha256": row_hash(row), **call})
    if pool or not records:
        raise ValueError("Incomplete ReFocus training data")
    print(f"[DATA ] Teacher | {dict(Counter(item['tool'] for item in records))}")
    return {item["id"]: item for item in records}
