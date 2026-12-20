"""CPU checks. With --swift also invoke the real registered scheduler and reward."""

import argparse
import base64
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from train.vtool import apply_edit, parse, prompt, regions, reward


def check(data, swift):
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
        ("pilot_5000", 5000),
        ("smoke_32", 32),
        ("chart_val", 813),
        ("chart_test", 826),
        ("table_test", 304),
    ]:
        rows = [
            json.loads(l) for l in (data / (split + ".jsonl")).read_text().splitlines()
        ]
        assert len(rows) == count
        splits[split] = set()
        stats = Counter()
        for r in rows:
            stats["table" if r["metadata"].get("type") == "table" else "chart"] += 1
            path = data / r["images"][0]
            boxes = regions(r)
            with Image.open(path) as im:
                for _, (x, y, a, b) in boxes.values():
                    assert max(0, x) < min(im.width, a) and max(0, y) < min(
                        im.height, b
                    )
                if not boxes:
                    stats["direct_only"] += 1
                else:
                    samples.setdefault(r["source"], r)
            assert r["solution"].strip() and prompt(r).count("<image>") == 1
            splits[split].add(path)
        print(split, count, dict(stats))
    for s in ["chart_test", "chart_val", "table_test"]:
        assert splits["pilot_5000"].isdisjoint(splits[s])
    scheduler = None
    if swift:
        from train.refocus_plugin import ReFocusReward, ReFocusTurn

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
    a = p.parse_args()
    check(a.data, a.swift)
