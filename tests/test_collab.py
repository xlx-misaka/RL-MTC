"""Offline paired evaluation and blind-review regression tests."""

import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from train.eval_collab import evaluate
from train.warehouse import blind_prompt, reconcile, totals


class Collaboration(TestCase):
    def test_reader_is_independent(self):
        calls = []

        def loader(model, adapter, tokens, length):
            calls.append((model, adapter))

            def generate(messages, images):
                content = messages[0][0]["content"]
                self.assertEqual(len(content) - 1, len(images[0]))
                text = content[-1]["text"]
                self.assertNotIn("SECRET", text)
                if model == "4B":
                    self.assertIn("When to edit", text)
                    return [
                        '{"tool":"box","ids":["R1"]}'
                        if adapter
                        else "<answer>PRIVATE</answer>"
                    ]
                self.assertNotIn("PRIVATE", text)
                if len(images[0]) == 2:
                    self.assertIn("March", text)
                    self.assertIn("cross-check", text)
                    self.assertNotEqual(images[0][0].tobytes(), images[0][1].tobytes())
                    return ["<answer>SECRET</answer>"]
                self.assertNotIn("March", text)
                return ["<answer>other</answer>"]

            return generate

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            Image.new("RGB", (10, 10), "white").save(data / "i.png")
            row = {
                "id": "one",
                "images": ["i.png"],
                "source": "test",
                "solution": "SECRET",
                "messages": [{"content": "<image>How many?"}],
                "metadata": {
                    "type": "table",
                    "columns_bbox": {},
                    "row_starters": {"March": {"x1": 1, "y1": 1, "x2": 8, "y2": 8}},
                },
            }
            (data / "chart_val.jsonl").write_text(json.dumps(row) + "\n")
            out = data / "results"
            evaluate(
                Namespace(
                    data=data,
                    split="chart_val",
                    limit=0,
                    out=out,
                    planner="4B",
                    reader="8B",
                    adapter="rl",
                    image_tokens=768,
                    max_new_tokens=512,
                ),
                loader,
            )
            self.assertEqual(calls, [("4B", None), ("4B", "rl"), ("8B", None)])
            direct, base, rl = [
                json.loads((out / f"{key}.jsonl").read_text())
                for key in ("direct", "base", "rl")
            ]
            self.assertEqual(direct["final"], base["final"])
            self.assertEqual(rl["correct"], 1)
            self.assertEqual(rl["tool"]["ids"], ["R1"])

    def test_blind(self):
        first = {
            "target": "A",
            "outbound_value": 12,
            "received_value": 10,
            "status": "mismatch",
        }
        audit = {
            "target": "A",
            "outbound_rows": [4, 8],
            "received_rows": [10],
            "outbound_total": 12,
            "received_total": 10,
            "verdict": "mismatch",
        }
        self.assertEqual(reconcile("A", first, audit)["difference"], "-2")
        for patch in (
            {"received_rows": [None]},
            {"outbound_rows": [4, 7]},
            {"verdict": "manual_review"},
            {"target": "B"},
        ):
            self.assertEqual(
                reconcile("A", first, audit | patch)["verdict"], "manual_review"
            )
        self.assertNotIn("12", blind_prompt("A", "数量差异", "crop_sku_rows"))
        self.assertRaises(ValueError, blind_prompt, "A", "数量差异 12", "crop_sku_rows")
        items = [{"sku_code": "A", "spec": "M", "qty": n} for n in (2, None)]
        self.assertIsNone(totals({"items": items})[("A", "M")])
