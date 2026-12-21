"""CPU checks. With --swift also invoke the real registered scheduler and reward."""

import argparse
import base64
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from src.train.launch import prepare_data
from src.train.demos import QUOTAS, annotations
from src.train.vtool import apply_edit, parse, prompt, regions, reward


def check_demos(data, full=False):
    lines = (data / "grpo.jsonl").read_bytes().splitlines()
    pool = {row["record_id"]: row for row in map(json.loads, lines)}
    assert len(pool) == 4920
    assert pool["chart_train-10043"]["solution"] == "2.28"
    assert "chart_train-13097" not in pool
    assert len(pool) == len(lines)
    rules = json.loads((Path(__file__).parents[1] / "train/review.json").read_bytes())
    for key, rule in rules.items():
        if rule["corrected"] is None:
            assert key not in pool
        else:
            assert pool[key]["solution"] == rule["corrected"]
    for row in pool.values():
        assert len(row["messages"]) == 1 and row["messages"][0]["role"] == "user"
        assert set(row) == {"record_id", "images", "messages", "solution", "region_map"}
    assert len({(r["images"][0], r["messages"][0]["content"].casefold().strip())
                for r in pool.values()}) == len(pool)
    labels = annotations(Path(__file__).parents[1] / "train/visual_review.jsonl")
    from src.train.vtool import table_validation
    held = table_validation(data)
    assert len(held) == 37
    assert not {r["images"][0] for r in held} & {r["images"][0] for r in pool.values()}
    if full:
        # Re-encoded PNGs can have different file hashes but identical pixels.
        def pixels(path):
            with Image.open(data / path) as im:
                return im.size, hashlib.sha256(im.convert("RGB").tobytes()).digest()

        evaluation = {r["images"][0] for r in held}
        for split in ("chart_val", "chart_test", "table_test"):
            with (data / f"{split}.jsonl").open(encoding="utf-8") as stream:
                evaluation.update(json.loads(line)["images"][0] for line in stream)
        held_pixels = {pixels(path): path for path in evaluation}
        for path in {r["images"][0] for r in pool.values()}:
            match = held_pixels.get(pixels(path))
            assert match is None, (path, match)
    assert pool["chart_train-11103"]["solution"] == "3836"
    assert pool["chart_train-5944"]["solution"] == "2018"
    assert not pool.keys() & {"chart_train-2894", "chart_train-9462", "chart_train-11985"}
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        size = sum(QUOTAS.values()) if full else 32
        assert prepare_data(data, dest, "grpo", not full) == size
        assert len((dest / "grpo.jsonl").read_bytes().splitlines()) == (4920 if full else 31)
        manifest = (dest / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        examples = (dest / "sft.jsonl").read_text(encoding="utf-8").splitlines()
        rows = list(map(json.loads, manifest))
        assert len({r["image"] for r in rows}) == len(rows) == size
        if full:
            assert labels.keys() <= {r["id"] for r in rows}
            assert Counter(r["action"] for r in rows) == QUOTAS
            assert sum(r["id"].startswith("table_") for r in rows) >= 100
            assert sum(len(r["ids"]) > 1 for r in rows) >= 180
            for tool in ("box", "highlight", "keep"):
                axes = Counter(r["ids"][0][0] for r in rows if r["action"] == tool)
                print(tool, dict(axes))
                assert min(axes["X"], axes["Y"]) >= (axes["X"] + axes["Y"]) / 4 > 0
        for record, example in zip(
            rows, map(json.loads, examples), strict=True
        ):
            row = pool[record["id"]]
            assert Path(example["images"][0]) == (data / row["images"][0]).resolve()
            if not full or record["id"] in labels:
                label = labels[record["id"]]
                assert record["origin"] == label.get("origin", "reviewed")
                assert (record["action"], record["ids"]) == (label["tool"], label["ids"])
            msgs = example["messages"]
            assert msgs[0] == row["messages"][0]
            assert reward(msgs[-1]["content"], row["solution"]) == 1
            assert [m["role"] for m in msgs] == ["user", "assistant"] * len(
                example["images"]
            )
            if record["action"] == "direct":
                assert len(msgs) == 2 and len(example["images"]) == 1
                continue
            assert len(msgs) == 4 and len(example["images"]) == 2
            boxes = json.loads(row["region_map"])
            call = parse(msgs[1]["content"], boxes)
            assert call == {"tool": record["action"], "ids": record["ids"]}
            with (
                Image.open(example["images"][0]) as source,
                Image.open(example["images"][1]) as edit,
            ):
                assert edit.tobytes() == apply_edit(source, boxes, call).tobytes()
    print("SFT demonstrations OK")


def check(data, swift, full=False):
    check_demos(data, full)
    assert reward("<answer>1,000</answer>", "1000.0") == 1
    assert reward("1%", "1") == reward("answer 2", "2") == 0
    assert reward('{"tool":"box","ids":["X1"]}', "1") == 0
    assert reward("Step 1: check axis.\n<answer>5</answer>.", "5") == 1
    assert reward("<answer>1,000, 2,000</answer>", "2000|||1000") == 1
    assert reward("<answer>2012 and 2010</answer>", "2010|||2012") == 1
    assert reward("<answer>2010</answer>", "2010|||2012") == 0
    splits = {}
    samples = {}
    for split, count in [
        ("grpo", 4920),
        ("table_val", 37),
        ("chart_val", 813),
        ("chart_test", 826),
        ("table_test", 304),
    ]:
        rows = [
            json.loads(l) for l in (data / (split + ".jsonl")).read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == count
        splits[split] = set()
        stats = Counter()
        for r in rows:
            key = r["record_id"] if split == "grpo" else r["id"]
            stats[key.split("_")[0]] += 1
            path = data / r["images"][0]
            if full and path not in splits[split]:
                assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem
            boxes = json.loads(r["region_map"]) if split == "grpo" else regions(r)
            with Image.open(path) as im:
                for _, (x, y, a, b) in boxes.values():
                    assert max(0, x) < min(im.width, a) and max(0, y) < min(
                        im.height, b
                    )
                if not boxes:
                    stats["direct_only"] += 1
                elif split != "grpo":
                    samples.setdefault(r["source"], r)
            text = r["messages"][0]["content"] if split == "grpo" else prompt(r)
            assert r["solution"].strip() and text.count("<image>") == 1
            splits[split].add(path)
        print(split, count, dict(stats))
    for s in ["chart_test", "chart_val", "table_test", "table_val"]:
        assert splits["grpo"].isdisjoint(splits[s])
    scheduler = None
    if swift:
        from src.train.refocus_plugin import ReFocusReward, ReFocusTurn

        scheduler = ReFocusTurn(max_turns=2)
        assert ReFocusReward()(["<answer>4</answer>", "3"], ["4", "4"]) == [1.0, 0.0]
    for src, r in samples.items():
        boxes = regions(r)
        path = data / r["images"][0]
        assert parse('{"tool":"keep","ids":[]}', boxes) is None
        assert parse('{"tool":"invalid","ids":["X1"]}', boxes) is None
        first_id = next(iter(boxes))
        assert parse(
            f'```json\n{{"tool":"box","ids":["{first_id}"]}}\n```',
            boxes,
        ) == {"tool": "box", "ids": [first_id]}
        for op in ("box", "highlight", "keep"):
            text = json.dumps({"tool": op, "ids": [next(iter(boxes))]})
            with Image.open(path) as im:
                expected = apply_edit(im, boxes, parse(text, boxes))
                assert expected.size == im.size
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/vtool"))
    p.add_argument("--swift", action="store_true")
    p.add_argument("--full", action="store_true", help="Replay all SFT edits and verify image hashes")
    a = p.parse_args()
    check(a.data, a.swift, a.full)
