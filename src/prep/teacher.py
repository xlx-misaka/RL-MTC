"""Extract SFT actions only. Never execute teacher code or copy it into prompts."""

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.train.vtool import parse, question_text, regions, reviewed_rows, reward

# Accept one literal edit followed by display of that result.
EDIT = re.compile(
    r"(?P<var>\w+)\s*=\s*focus_on_(?P<axis>[xy])_values_with_(?P<op>draw|highlight)"
    r"\(image_1,\s*(?P<labels>\[.*?\]),\s*(?P=axis)_values_bbox\)\s+"
    r"display\((?P=var)\)"
)


def row_hash(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def extract(row, raw):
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
    blocks = re.findall(r"```python\s*(.*?)```", turns[0], re.S)
    match = EDIT.fullmatch(blocks[0].strip()) if len(blocks) == 1 else None
    if not match:
        return None
    try:
        labels = ast.literal_eval(match["labels"])
    except (ValueError, SyntaxError):
        return None
    if not isinstance(labels, list) or not all(isinstance(s, str) and s.strip() for s in labels):
        return None
    boxes = regions(row)
    ids = []
    for label in labels:
        keys = [k for k, (s, _) in boxes.items() if k.startswith(match["axis"].upper()) and s == label]
        if len(keys) != 1:
            return None
        ids.append(keys[0])
    focus = raw["focus_areas_bbox"]
    if not focus or any(len(focus[k]) != len(ids) for k in ("x1", "y1", "x2", "y2")):
        return None
    rects = zip(*(focus[k] for k in ("x1", "y1", "x2", "y2")))
    if Counter(rects) != Counter(tuple(boxes[k][1]) for k in ids):
        return None
    tool = "box" if match["op"] == "draw" else "highlight"
    return parse(json.dumps({"tool": tool, "ids": ids}), boxes)


def prepare(data: Path, parquet: Path):
    import pyarrow.parquet as pq

    pool = {r["id"]: r for r in reviewed_rows(data / "pilot_5000.jsonl")
            if r["id"].startswith("chart_train-")}
    columns = ["id", "extra_info", "thoughts", "edited_image", "focus_areas_bbox"]
    records = []
    index = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64, columns=columns):
        for raw in batch.to_pylist():
            row = pool.pop(f"chart_train-{index}", None)
            index += 1
            if row is None:
                continue
            if (raw["id"] != row["figure_id"]
                    or raw["extra_info"]["question"].strip() != question_text(row)):
                raise ValueError(f"ReFocus row mismatch: {row['id']}")
            call = extract(row, raw)
            if call:
                records.append({"id": row["id"], "sha256": row_hash(row), **call})
    if pool or not records:
        raise ValueError("Incomplete ReFocus training data")
    path = data / "teacher.jsonl"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    tmp.replace(path)
    print(f"[DATA ] {path} | {dict(Counter(r['tool'] for r in records))}")


if __name__ == "__main__":
    from src.prep.fetch import sources, verify

    path, entry = next((p, e) for p, e, _ in sources() if p.name == "chart-train.parquet")
    verify(path, entry)
    prepare(Path("data/vtool"), path)
