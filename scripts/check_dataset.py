"""CPU dataset verification. With --swift also exercises the registered plugin."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rlmtc import CONFIG_DIR
from rlmtc.data.demos import QUOTAS, load_annotations
from rlmtc.tools.visual import apply_edit, parse, prompt, regions, reward, table_validation
from rlmtc.train.planner import prepare_data


def check_demos(data_dir: Path, full: bool = False) -> None:
    lines = (data_dir / "grpo.jsonl").read_bytes().splitlines()
    pool = {row["record_id"]: row for row in map(json.loads, lines)}
    assert len(pool) == 4920
    assert pool["chart_train-10043"]["solution"] == "2.28"
    assert "chart_train-13097" not in pool
    assert len(pool) == len(lines)
    rules = json.loads((CONFIG_DIR / "review.json").read_bytes())
    for key, rule in rules.items():
        if rule["corrected"] is None:
            assert key not in pool
        else:
            assert pool[key]["solution"] == rule["corrected"]
    for row in pool.values():
        assert len(row["messages"]) == 1 and row["messages"][0]["role"] == "user"
        assert set(row) == {"record_id", "images", "messages", "solution", "region_map"}
    assert len(
        {(row["images"][0], row["messages"][0]["content"].casefold().strip()) for row in pool.values()}
    ) == len(pool)
    labels = load_annotations()
    held = table_validation(data_dir)
    assert len(held) == 37
    assert not {row["images"][0] for row in held} & {row["images"][0] for row in pool.values()}
    if full:
        def pixels(path: str):
            with Image.open(data_dir / path) as image:
                return image.size, hashlib.sha256(image.convert("RGB").tobytes()).digest()

        evaluation = {row["images"][0] for row in held}
        for split in ("chart_val", "chart_test", "table_test"):
            with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as stream:
                evaluation.update(json.loads(line)["images"][0] for line in stream)
        held_pixels = {pixels(path): path for path in evaluation}
        for path in {row["images"][0] for row in pool.values()}:
            assert held_pixels.get(pixels(path)) is None, (path, held_pixels.get(pixels(path)))
    assert pool["chart_train-11103"]["solution"] == "3836"
    assert pool["chart_train-5944"]["solution"] == "2018"
    assert not pool.keys() & {"chart_train-2894", "chart_train-9462", "chart_train-11985"}
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        size = sum(QUOTAS.values()) if full else 32
        assert prepare_data(data_dir, dest, "grpo", not full) == size
        assert len((dest / "grpo.jsonl").read_bytes().splitlines()) == (4920 if full else 31)
        manifest = (dest / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        examples = (dest / "sft.jsonl").read_text(encoding="utf-8").splitlines()
        rows = list(map(json.loads, manifest))
        assert len({row["image"] for row in rows}) == len(rows) == size
        if full:
            assert labels.keys() <= {row["id"] for row in rows}
            assert Counter(row["action"] for row in rows) == QUOTAS
            assert sum(row["id"].startswith("table_") for row in rows) >= 100
            assert sum(len(row["ids"]) > 1 for row in rows) >= 180
            for tool in ("box", "highlight", "keep"):
                axes = Counter(row["ids"][0][0] for row in rows if row["action"] == tool)
                print(tool, dict(axes))
                assert min(axes["X"], axes["Y"]) >= (axes["X"] + axes["Y"]) / 4 > 0
        for record, example in zip(rows, map(json.loads, examples), strict=True):
            row = pool[record["id"]]
            assert Path(example["images"][0]) == (data_dir / row["images"][0]).resolve()
            if not full or record["id"] in labels:
                label = labels[record["id"]]
                assert record["origin"] == label.get("origin", "reviewed")
                assert (record["action"], record["ids"]) == (label["tool"], label["ids"])
            messages = example["messages"]
            assert messages[0] == row["messages"][0]
            assert reward(messages[-1]["content"], row["solution"]) == 1
            assert [msg["role"] for msg in messages] == ["user", "assistant"] * len(example["images"])
            if record["action"] == "direct":
                assert len(messages) == 2 and len(example["images"]) == 1
                continue
            assert len(messages) == 4 and len(example["images"]) == 2
            boxes = json.loads(row["region_map"])
            call = parse(messages[1]["content"], boxes)
            assert call is not None and call == {"tool": record["action"], "ids": record["ids"]}
            with (
                Image.open(example["images"][0]) as source,
                Image.open(example["images"][1]) as edit,
            ):
                assert edit.tobytes() == apply_edit(source, boxes, call).tobytes()
    print("SFT demonstrations OK")


def check(data_dir: Path, use_swift: bool, full: bool = False) -> None:
    check_demos(data_dir, full)
    assert reward("<answer>1,000</answer>", "1000.0") == 1
    assert reward("1%", "1") == reward("answer 2", "2") == 0
    assert reward('{"tool":"box","ids":["X1"]}', "1") == 0
    assert reward("Step 1: check axis.\n<answer>5</answer>.", "5") == 1
    assert reward("<answer>1,000, 2,000</answer>", "2000|||1000") == 1
    assert reward("<answer>2012 and 2010</answer>", "2010|||2012") == 1
    assert reward("<answer>2010</answer>", "2010|||2012") == 0
    splits: dict[str, set[Path]] = {}
    samples: dict[str, dict] = {}
    for split, expected_count in (
        ("grpo", 4920),
        ("table_val", 37),
        ("chart_val", 813),
        ("chart_test", 826),
        ("table_test", 304),
    ):
        rows = [
            json.loads(line)
            for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == expected_count
        splits[split] = set()
        stats: Counter[str] = Counter()
        for row in rows:
            key = row["record_id"] if split == "grpo" else row["id"]
            stats[key.split("_")[0]] += 1
            path = data_dir / row["images"][0]
            if full and path not in splits[split]:
                assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem
            boxes = json.loads(row["region_map"]) if split == "grpo" else regions(row)
            with Image.open(path) as image:
                for _, (left, top, right, bottom) in boxes.values():
                    assert max(0, left) < min(image.width, right) and max(0, top) < min(
                        image.height, bottom
                    )
                if not boxes:
                    stats["direct_only"] += 1
                elif split != "grpo":
                    samples.setdefault(row["source"], row)
            text = row["messages"][0]["content"] if split == "grpo" else prompt(row)
            assert row["solution"].strip() and text.count("<image>") == 1
            splits[split].add(path)
        print(split, expected_count, dict(stats))
    for split in ("chart_test", "chart_val", "table_test", "table_val"):
        assert splits["grpo"].isdisjoint(splits[split])
    scheduler = None
    if use_swift:
        from rlmtc.train.plugin import ReFocusReward, ReFocusTurn

        scheduler = ReFocusTurn(max_turns=2)
        assert ReFocusReward()(["<answer>4</answer>", "3"], ["4", "4"]) == [1.0, 0.0]
    for src, row in samples.items():
        boxes = regions(row)
        path = data_dir / row["images"][0]
        assert parse('{"tool":"keep","ids":[]}', boxes) is None
        assert parse('{"tool":"invalid","ids":["X1"]}', boxes) is None
        first_id = next(iter(boxes))
        assert parse(f'```json\n{{"tool":"box","ids":["{first_id}"]}}\n```', boxes) == {
            "tool": "box",
            "ids": [first_id],
        }
        for op in ("box", "highlight", "keep"):
            text = json.dumps({"tool": op, "ids": [first_id]})
            with Image.open(path) as image:
                call = parse(text, boxes)
                assert call is not None
                expected = apply_edit(image, boxes, call)
                assert expected.size == image.size
            if scheduler is not None:
                from swift.infer_engine.protocol import (
                    ChatCompletionResponseChoice,
                    ChatMessage,
                    RolloutInferRequest,
                )

                req = RolloutInferRequest(
                    images=[str(path.resolve())],
                    messages=[],
                    data_dict={"region_map": json.dumps(boxes)},
                )
                resp = ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason="stop",
                )
                assert not scheduler.check_finished(req, resp, 1)
                turn = scheduler.step(req, resp, 1)
                assert scheduler.check_finished(req, resp, 2)
                assert len(turn["rollout_infos"]["images"]) == 2
                actual = Image.open(io.BytesIO(base64.b64decode(req.images[1])))
                assert actual.tobytes() == expected.tobytes()
        print("tools OK", src)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/vtool"))
    parser.add_argument("--swift", action="store_true")
    parser.add_argument("--full", action="store_true", help="Replay all SFT edits and verify image hashes")
    args = parser.parse_args()
    check(args.data, args.swift, args.full)


if __name__ == "__main__":
    main()
