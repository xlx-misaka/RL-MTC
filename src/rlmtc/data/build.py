"""Build portable SFT, GRPO, and evaluation splits from verified upstream files."""

from __future__ import annotations

import hashlib
import io
import json
import random
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from rlmtc.data.demos import build_demos
from rlmtc.data.fetch import RAW_DIR, sources, verify
from rlmtc.data.teacher import prepare_teacher
from rlmtc.tools.visual import TABLE_VAL, convert_to_grpo, reviewed_rows, table_validation

DEFAULT_OUT = Path("data/vtool")


def _ensure_dirs(out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True, parents=True)
    (out_dir / "images").mkdir(exist_ok=True)


def _dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _write_split(out_dir: Path, name: str, rows: list[dict[str, Any]]) -> None:
    _ensure_dirs(out_dir)
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as dest:
        for row in rows:
            print(_dump_json(row), file=dest)
    print(name, len(rows), flush=True)


def _save_image(out_dir: Path, payload: bytes) -> str:
    _ensure_dirs(out_dir)
    digest = hashlib.sha256(payload).hexdigest()
    with Image.open(io.BytesIO(payload)) as image:
        if image.format is None:
            raise ValueError("Cannot identify the image format")
        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[image.format]
        rel_path = f"images/{digest}{ext}"
        if not (out_dir / rel_path).exists():
            image.verify()
            (out_dir / rel_path).write_bytes(payload)
    return rel_path


def _make_sample(
    out_dir: Path,
    tag: str,
    index: int,
    source: str,
    figure_id: Any,
    payload: bytes,
    question: str,
    answer: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if not question or answer is None or not str(answer).strip():
        raise ValueError(f"Empty question or answer for {tag}-{index}")
    return {
        "id": f"{tag}-{index}",
        "source": source,
        "figure_id": str(figure_id),
        "images": [_save_image(out_dir, payload)],
        "messages": [{"role": "user", "content": "<image>" + question}],
        "solution": str(answer),
        "metadata": metadata,
    }


def _build_charts(out_dir: Path, raw_dir: Path, split: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    parquet_path = raw_dir / ("val.parquet" if split == "val" else f"chart-{split}.parquet")
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=64):
        for record in batch.to_pylist():
            if split == "val":
                payload = record["image"]["bytes"]
                question = record["question"]
                answer = record["answer"]
            else:
                payload = record["images"][0]["bytes"]
                question = record["extra_info"]["question"]
                answer = record["reward_model"]["ground_truth"]
            metadata = {
                key: record[key]
                for key in (
                    "x_values",
                    "y_values",
                    "x_values_bbox",
                    "y_values_bbox",
                    "figure_bbox",
                )
            }
            result.append(
                _make_sample(
                    out_dir,
                    f"chart_{split}",
                    len(result),
                    record["source"],
                    record["id"],
                    payload,
                    question,
                    answer,
                    metadata,
                )
            )
    if split != "train":
        _write_split(out_dir, f"chart_{split}", result)
    return result


def _build_tables(out_dir: Path, raw_dir: Path) -> list[dict[str, Any]]:
    _ensure_dirs(out_dir)
    seen: set[str] = set()
    entries: list[tuple[Any, ...]] = []
    with zipfile.ZipFile(raw_dir / "tablevqabench.zip") as archive:
        for source, stem in (
            ("vtabfact", "tablevqa-vtabfact"),
            ("vwtq", "tablevqa"),
            ("vwtq_syn", "tablevqa-vwtq_syn"),
        ):
            payload = json.loads((raw_dir / f"{stem}_wbb.json").read_bytes())
            for key, record in payload.items():
                if key in seen:
                    continue
                seen.add(key)
                img_bytes = archive.read(record["figure_path"].removeprefix("data/"))
                with Image.open(io.BytesIO(img_bytes)) as image:
                    for boxes in (record["rows_bbox"], record["columns_bbox"]):
                        for box in boxes:
                            for coord in ("x1", "x2", "y1", "y2"):
                                box[coord] *= (
                                    image.width if coord[0] == "x" else image.height
                                )
                answer = record["answer"]
                if isinstance(answer, list):
                    answer = "|||".join(map(str, answer))
                metadata = {
                    "type": "table",
                    "figure_bbox": record["table_bbox"],
                    "columns_bbox": dict(
                        zip(map(str, record["column_headers"]), record["columns_bbox"], strict=False)
                    ),
                    "row_starters": dict(
                        zip(map(str, record["row_starters"]), record["rows_bbox"], strict=False)
                    ),
                }
                entries.append(
                    (source, record["figure_id"], img_bytes, record["query"], str(answer), metadata)
                )
    count = len(entries)
    # Match datasets.shuffle(seed=42) followed by train_test_split(test_size=0.3, seed=42).
    indices = np.random.default_rng(42).permutation(count)[
        np.random.default_rng(42).permutation(count)
    ]
    test_count = int(np.ceil(count * 0.3))
    splits: dict[str, list[dict[str, Any]]] = {}
    for split, subset in (("test", indices[:test_count]), ("train", indices[test_count:])):
        rows = [
            _make_sample(out_dir, f"table_{split}", idx, *entries[pos])
            for idx, pos in enumerate(subset)
        ]
        if split == "test":
            _write_split(out_dir, "table_test", rows)
        splits[split] = rows
    return splits["train"]


def has_valid_box(metadata: dict[str, Any]) -> bool:
    if metadata.get("type") == "table":
        for field in ("columns_bbox", "row_starters"):
            items = metadata[field]
            pairs = items.items() if isinstance(items, dict) else items
            for _, box in pairs:
                if box["x1"] < box["x2"] and box["y1"] < box["y2"]:
                    return True
        return False
    for field in ("x_values_bbox", "y_values_bbox"):
        boxes = metadata[field]
        for x1, y1, x2, y2 in zip(*(boxes[key] for key in ("x1", "y1", "x2", "y2")), strict=True):
            if x1 < x2 and y1 < y2:
                return True
    return False


def generate(out_dir: Path = DEFAULT_OUT, raw_dir: Path = RAW_DIR) -> None:
    _ensure_dirs(out_dir)
    for path, entry, _ in sources(raw_dir):
        verify(path, entry)
    train_tables = _build_tables(out_dir, raw_dir)
    val_charts = _build_charts(out_dir, raw_dir, "val")
    test_charts = _build_charts(out_dir, raw_dir, "test")
    train_charts = _build_charts(out_dir, raw_dir, "train")
    with (out_dir / "table_test.jsonl").open(encoding="utf-8") as stream:
        test_tables = [json.loads(line) for line in stream]
    blocked = {row["images"][0] for row in val_charts + test_charts + test_tables}
    valid_tables = [
        row
        for row in train_tables
        if row["images"][0] not in blocked and has_valid_box(row["metadata"])
    ]
    candidates = valid_tables[:5000]
    random.Random(42).shuffle(train_charts)
    for row in train_charts:
        if len(candidates) == 5000:
            break
        if row["images"][0] not in blocked:
            candidates.append(row)
            blocked.add(row["images"][0])
    if len(candidates) != 5000:
        raise ValueError("Not enough training examples")
    random.Random(42).shuffle(candidates)
    _write_split(out_dir, "table_val", [row for row in candidates if row["id"] in TABLE_VAL])
    held = table_validation(out_dir)
    rows = list(reviewed_rows(candidates))
    if len(rows) != 4920 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected reviewed training pool")
    teacher = prepare_teacher(rows, raw_dir / "chart-train.parquet")
    build_demos(out_dir, rows, teacher)
    convert_to_grpo(out_dir, rows)
    keep = {row["images"][0] for row in rows + held + val_charts + test_charts + test_tables}
    for path in (out_dir / "images").iterdir():
        if path.relative_to(out_dir).as_posix() not in keep:
            path.unlink()


def main() -> None:
    target = DEFAULT_OUT
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp)
        generate(staged)
        target.mkdir(exist_ok=True)
        for path in staged.iterdir():
            if path.is_dir():
                (target / path.name).mkdir(exist_ok=True)
                for item in path.iterdir():
                    item.replace(target / path.name / item.name)
            else:
                path.replace(target / path.name)


if __name__ == "__main__":
    main()
