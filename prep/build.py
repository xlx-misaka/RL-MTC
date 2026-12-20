"""VTool only. Keep all chart rows, reproduce VTool's table key precedence & split."""

import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fetch import raw, sources, verify
from PIL import Image

out = Path("data/vtool")
out.mkdir(exist_ok=True, parents=True)
(out / "images").mkdir(exist_ok=True)


def js(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write(name, rows):
    with (out / (name + ".jsonl")).open("w") as f:
        for r in rows:
            print(js(r), file=f)
    print(name, len(rows), flush=True)


def image(b):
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
    write("chart_" + split, result)
    return result


def tables():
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
                    "columns_bbox": dict(zip(r["column_headers"], r["columns_bbox"])),
                    "row_starters": dict(zip(r["row_starters"], r["rows_bbox"])),
                }
                prompt = f"""<image># USER REQUEST #: {r["query"]}
# USER Bounding Box Info: columns_bbox, where keys are column headers and values are column bounding boxes. rows_bbox, where keys row headers and values are row bounding boxes. The columns in the image are: {r["column_headers"]}. The rows in the image start with: {r["row_starters"]}.
# USER IMAGE stored in image_1, as PIL image."""
                entry = {
                    "metadata": js(m),
                    "figure_id": r["figure_id"],
                    "figure_path": r["figure_path"],
                    "query": r["query"],
                    "prompt": prompt,
                    "answer": str(ans),
                    "images": [b],
                }
                entries.append((src, entry))
    n = len(entries)
    # datasets.shuffle(seed=42) followed by train_test_split(test_size=.3,seed=42)
    ids = np.random.default_rng(42).permutation(n)[
        np.random.default_rng(42).permutation(n)
    ]
    test_n = int(np.ceil(n * 0.3))
    splits = {}
    for split, indices in [("test", ids[:test_n]), ("train", ids[test_n:])]:
        part = [entries[i] for i in indices]
        pq.write_table(
            pa.Table.from_pylist([r for _, r in part]), out / f"table_{split}.parquet"
        )
        rows = [
            sample(
                "table_" + split,
                i,
                src,
                r["figure_id"],
                r["images"][0],
                r["query"],
                r["answer"],
                json.loads(r["metadata"]),
            )
            for i, (src, r) in enumerate(part)
        ]
        write("table_" + split, rows)
        splits[split] = rows
    return splits["train"]


if __name__ == "__main__":
    for path, x, _ in sources():
        verify(path, x)
    train = tables()
    val = charts("val")
    test = charts("test")
    chart = charts("train")
    test_table = [json.loads(l) for l in (out / "table_test.jsonl").open()]
    blocked = {r["images"][0] for r in val + test + test_table}
    train = [
        r
        for r in train
        if r["images"][0] not in blocked
        and (r["metadata"]["columns_bbox"] or r["metadata"]["row_starters"])
    ]
    random.Random(42).shuffle(chart)
    for r in chart:
        m = r["metadata"]
        if not any(m[k]["x1"] for k in ["x_values_bbox", "y_values_bbox"]):
            continue
        if r["images"][0] not in blocked:
            train.append(r)
            blocked.add(r["images"][0])
            if len(train) == 5000:
                break
    random.Random(42).shuffle(train)
    write("pilot_5000", train)
    write("smoke_32", train[:32])
