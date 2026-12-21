"""Build portable SFT, GRPO and evaluation splits from verified upstream files."""

import hashlib
import io
import json
import random
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.prep.fetch import raw, sources, verify
from src.prep.teacher import prepare
from src.train.demos import build
from src.train.vtool import TABLE_VAL, convert, reviewed_rows, table_validation

out = Path("data/vtool")


def _ensure_out():
    out.mkdir(exist_ok=True, parents=True)
    (out / "images").mkdir(exist_ok=True)


def js(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write(name, rows):
    _ensure_out()
    with (out / (name + ".jsonl")).open("w", encoding="utf-8") as f:
        for r in rows:
            print(js(r), file=f)
    print(name, len(rows), flush=True)


def image(b):
    _ensure_out()
    h = hashlib.sha256(b).hexdigest()
    with Image.open(io.BytesIO(b)) as im:
        if im.format is None:
            raise ValueError("Cannot identify the image format")
        path = (
            "images/" + h + {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[im.format]
        )
        if not (out / path).exists():
            im.verify()
            (out / path).write_bytes(b)
    return path


def sample(tag, idx, src, uid, b, q, a, meta):
    assert q and a is not None and str(a).strip(), (tag, idx)
    return {
        "id": f"{tag}-{idx}",
        "source": src,
        "figure_id": str(uid),
        "images": [image(b)],
        "messages": [{"role": "user", "content": "<image>" + q}],
        "solution": str(a),
        "metadata": meta,
    }


def charts(split):
    result = []
    p = raw / ("val.parquet" if split == "val" else "chart-" + split + ".parquet")
    for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if split == "val":
                b, q, a = r["image"]["bytes"], r["question"], r["answer"]
            else:
                b, q, a = (
                    r["images"][0]["bytes"],
                    r["extra_info"]["question"],
                    r["reward_model"]["ground_truth"],
                )
            meta = {
                k: r[k]
                for k in (
                    "x_values",
                    "y_values",
                    "x_values_bbox",
                    "y_values_bbox",
                    "figure_bbox",
                )
            }
            result.append(
                sample(
                    "chart_" + split, len(result), r["source"], r["id"], b, q, a, meta
                )
            )
    if split != "train":
        write("chart_" + split, result)
    return result


def tables():
    _ensure_out()
    seen = set()
    entries = []
    with zipfile.ZipFile(raw / "tablevqabench.zip") as z:
        for src, path in [
            ("vtabfact", "tablevqa-vtabfact"),
            ("vwtq", "tablevqa"),
            ("vwtq_syn", "tablevqa-vwtq_syn"),
        ]:
            for k, r in json.loads((raw / (path + "_wbb.json")).read_bytes()).items():
                if k in seen:
                    continue
                seen.add(k)
                b = z.read(r["figure_path"].removeprefix("data/"))
                with Image.open(io.BytesIO(b)) as im:
                    for boxes in (r["rows_bbox"], r["columns_bbox"]):
                        for box in boxes:
                            for coord in ["x1", "x2", "y1", "y2"]:
                                box[coord] *= im.width if coord[0] == "x" else im.height
                ans = r["answer"]
                if isinstance(ans, list):
                    ans = "|||".join(map(str, ans))
                m = {
                    "type": "table",
                    "figure_bbox": r["table_bbox"],
                    # Reproduce the reviewed table IDs and region numbering.
                    "columns_bbox": dict(zip(map(str, r["column_headers"]), r["columns_bbox"])),
                    "row_starters": dict(zip(map(str, r["row_starters"]), r["rows_bbox"])),
                }
                entries.append((src, r["figure_id"], b, r["query"], str(ans), m))
    n = len(entries)
    # datasets.shuffle(seed=42) followed by train_test_split(test_size=.3,seed=42)
    ids = np.random.default_rng(42).permutation(n)[
        np.random.default_rng(42).permutation(n)
    ]
    test_n = int(np.ceil(n * 0.3))
    splits = {}
    for split, indices in [("test", ids[:test_n]), ("train", ids[test_n:])]:
        part = [entries[i] for i in indices]
        rows = [sample("table_" + split, i, *entry) for i, entry in enumerate(part)]
        if split == "test":
            write("table_test", rows)
        splits[split] = rows
    return splits["train"]


def _has_valid_box(meta):
    if meta.get("type") == "table":
        for field in ("columns_bbox", "row_starters"):
            items = meta[field]
            pairs = items.items() if isinstance(items, dict) else items
            for _, box in pairs:
                if box["x1"] < box["x2"] and box["y1"] < box["y2"]:
                    return True
        return False
    for field in ("x_values_bbox", "y_values_bbox"):
        boxes = meta[field]
        for x1, y1, x2, y2 in zip(*(boxes[k] for k in ("x1", "y1", "x2", "y2"))):
            if x1 < x2 and y1 < y2:
                return True
    return False


def generate():
    _ensure_out()
    for path, x, _ in sources():
        verify(path, x)
    train = tables()
    val = charts("val")
    test = charts("test")
    chart = charts("train")
    with (out / "table_test.jsonl").open(encoding="utf-8") as f:
        test_table = [json.loads(line) for line in f]
    blocked = {r["images"][0] for r in val + test + test_table}
    valid_tables = [
        r
        for r in train
        if r["images"][0] not in blocked and _has_valid_box(r["metadata"])
    ]
    pilot = valid_tables[:5000]
    random.Random(42).shuffle(chart)
    for r in chart:
        if len(pilot) == 5000:
            break
        # Keep direct-answer charts even when no edit is available.
        if r["images"][0] not in blocked:
            pilot.append(r)
            blocked.add(r["images"][0])
    if len(pilot) != 5000:
        raise ValueError("Not enough training examples")
    random.Random(42).shuffle(pilot)
    write("table_val", [r for r in pilot if r["id"] in TABLE_VAL])
    held = table_validation(out)
    rows = list(reviewed_rows(pilot))
    if len(rows) != 4920 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected reviewed training pool")
    teacher = prepare(rows, raw / "chart-train.parquet")
    build(out, rows, teacher)
    convert(out, rows)
    keep = {r["images"][0] for r in rows + held + val + test + test_table}
    for path in (out / "images").iterdir():
        if path.relative_to(out).as_posix() not in keep:
            path.unlink()


if __name__ == "__main__":
    target = out
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp)
        generate()
        target.mkdir(exist_ok=True)
        for path in out.iterdir():
            if path.is_dir():
                (target / path.name).mkdir(exist_ok=True)
                for item in path.iterdir():
                    item.replace(target / path.name / item.name)
            else:
                path.replace(target / path.name)
