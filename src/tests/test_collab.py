"""Offline paired evaluation and blind-review regression tests."""

import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from src.evaluation.collab import evaluate
from src.warehouse.checks import blind_prompt, crop_evidence, reconcile, totals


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
            args = Namespace(
                data=data,
                split="chart_val",
                limit=0,
                out=out,
                planner="4B",
                reader="8B",
                adapter="rl",
                image_tokens=768,
                max_new_tokens=512,
            )
            evaluate(args, loader)
            self.assertEqual(calls, [("4B", None), ("4B", "rl"), ("8B", None)])
            direct, base, rl = [
                json.loads((out / f"{key}.jsonl").read_text())
                for key in ("direct", "base", "rl")
            ]
            self.assertEqual(direct["final"], base["final"])
            self.assertEqual(rl["correct"], 1)
            self.assertEqual(rl["tool"]["ids"], ["R1"])

            args.resume = True
            calls.clear()
            (out / "rl.jsonl").write_text("")
            evaluate(args, loader)
            self.assertEqual(calls, [("8B", None)])
            self.assertEqual(
                json.loads((out / "summary.json").read_text())["rl"]["n"], 1
            )
            calls.clear()
            evaluate(args, loader)
            self.assertFalse(calls)
            args.reader = "different"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                evaluate(args, loader)

    def test_crops(self):
        with (
            Image.new("RGB", (12, 12), "red") as left,
            Image.new("RGB", (12, 12), "blue") as right,
        ):
            for tool in (
                "crop_sku_rows",
                "collect_multi_rows",
                "zoom_qty_cell",
                "crop_order_no",
            ):
                boxes = [[0, 0, 4, 2]]
                if tool == "zoom_qty_cell":
                    boxes.append([0, 4, 4, 6])
                region = {
                    "target": "A",
                    "tool": tool,
                    "outbound": boxes,
                    "received": boxes,
                }
                candidates = {"r": region}
                call = {"tool": tool, "ids": ["r"]}
                pair = crop_evidence(left, right, "A", call, candidates)
                self.assertEqual(pair["outbound"].getpixel((0, 0)), (255, 0, 0))
                self.assertEqual(pair["received"].getpixel((0, 0)), (0, 0, 255))
                self.assertEqual(
                    pair["received"].size, (8, 8) if tool == "zoom_qty_cell" else (4, 2)
                )
                self.assertRaises(
                    ValueError, crop_evidence, left, right, "B", call, candidates
                )
                if tool == "collect_multi_rows":
                    candidates["s"] = region
                    self.assertRaises(
                        ValueError, crop_evidence, left, right, "A", call, candidates
                    )
                    call["ids"].append("s")
                    pair = crop_evidence(left, right, "A", call, candidates)
                    self.assertEqual(pair["outbound"].height, 4)
                region["received"] = [[-1, 0, 12, 12]]
                self.assertRaises(
                    ValueError, crop_evidence, left, right, "A", call, candidates
                )

    def test_duplicate_lines(self):
        row = {"sku_code": "A", "spec": "M", "row_index": 1, "qty": 2}
        with self.assertRaisesRegex(ValueError, "manual review"):
            totals({"items": [row, row]})
        self.assertEqual(
            totals({"items": [row, {**row, "row_index": 2}]})[("A", "M")], 4
        )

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

    def test_batched_collab_and_resume(self):
        calls = []

        def loader(model, adapter, tokens, length, batch_size):
            self.assertEqual(batch_size, 2)
            calls.append((model, adapter, batch_size))

            def generate(messages_list, images_list):
                self.assertEqual(len(messages_list), len(images_list))
                outputs = []
                for msgs, imgs in zip(messages_list, images_list):
                    text = msgs[0]["content"][-1]["text"]
                    if model == "4B":
                        if adapter and ("q0" in text or "q2" in text):
                            outputs.append('{"tool":"box","ids":["R1"]}')
                        else:
                            outputs.append("<answer>skip</answer>")
                    else:
                        if len(imgs) == 2:
                            outputs.append("<answer>hit</answer>")
                        else:
                            outputs.append("<answer>miss</answer>")
                return outputs

            return generate

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            Image.new("RGB", (16, 16), "white").save(data / "img.png")
            rows = [
                {
                    "id": f"q{i}",
                    "images": ["img.png"],
                    "source": "test",
                    "solution": "hit",
                    "messages": [{"content": f"<image>Ask q{i}?"}],
                    "metadata": {
                        "type": "table",
                        "columns_bbox": {},
                        "row_starters": [
                            ["Row", {"x1": 1, "y1": 1, "x2": 10, "y2": 10}]
                        ],
                    },
                }
                for i in range(3)
            ]
            (data / "chart_val.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            out = data / "results"
            args = Namespace(
                data=data,
                split="chart_val",
                limit=0,
                out=out,
                planner="4B",
                reader="8B",
                adapter="rl",
                image_tokens=768,
                max_new_tokens=512,
                batch_size=2,
            )
            evaluate(args, loader)
            self.assertEqual(calls, [("4B", None, 2), ("4B", "rl", 2), ("8B", None, 2)])
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["direct"]["accuracy"], 0.0)
            self.assertEqual(summary["base"]["accuracy"], 0.0)
            self.assertAlmostEqual(summary["rl"]["accuracy"], 2 / 3)
            self.assertAlmostEqual(summary["rl"]["tool_rate"], 2 / 3)

            rl_lines = (out / "rl.jsonl").read_text(encoding="utf-8").splitlines()
            (out / "rl.jsonl").write_text(rl_lines[0] + "\n", encoding="utf-8")
            calls.clear()
            args.resume = True
            evaluate(args, loader)
            self.assertEqual(calls, [("8B", None, 2)])
            resumed = [
                json.loads(line)["id"]
                for line in (out / "rl.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(resumed, ["q0", "q1", "q2"])

    def test_text_ablation_and_resume(self):
        calls = []

        def loader(model, adapter, tokens, length, batch_size):
            calls.append((model, adapter, batch_size))

            def generate(messages_list, images_list):
                outputs = []
                for msgs, imgs in zip(messages_list, images_list):
                    text = msgs[0]["content"][-1]["text"]
                    if model == "4B":
                        if adapter and ("q0" in text or "q2" in text):
                            outputs.append('{"tool":"box","ids":["R1"]}')
                        else:
                            outputs.append("<answer>skip</answer>")
                    else:
                        if len(imgs) == 2:
                            outputs.append("<answer>hit</answer>")
                        elif "Focus hint:" in text:
                            self.assertNotIn("Image 2", text)
                            self.assertEqual(len(imgs), 1)
                            outputs.append("<answer>hint</answer>")
                        else:
                            outputs.append("<answer>miss</answer>")
                return outputs

            return generate

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            Image.new("RGB", (16, 16), "white").save(data / "img.png")
            rows = [
                {
                    "id": f"q{i}",
                    "images": ["img.png"],
                    "source": "test",
                    "solution": "hit",
                    "messages": [{"content": f"<image>Ask q{i}?"}],
                    "metadata": {
                        "type": "table",
                        "columns_bbox": {},
                        "row_starters": [
                            ["Row", {"x1": 1, "y1": 1, "x2": 10, "y2": 10}]
                        ],
                    },
                }
                for i in range(3)
            ]
            (data / "chart_val.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            out = data / "results"
            args = Namespace(
                data=data,
                split="chart_val",
                limit=0,
                out=out,
                planner="4B",
                reader="8B",
                adapter="rl",
                image_tokens=768,
                max_new_tokens=512,
                batch_size=2,
                text_ablation=True,
            )
            evaluate(args, loader)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("direct_to_rl_text", summary)
            self.assertIn("rl_text_to_rl", summary)
            rl_text_rows = [
                json.loads(line)
                for line in (out / "rl_text.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [r["final"] for r in rl_text_rows],
                ["<answer>hint</answer>", "<answer>miss</answer>", "<answer>hint</answer>"],
            )
            self.assertEqual(
                [bool(r["tool"]) for r in rl_text_rows], [True, False, True]
            )
            base_text_rows = [
                json.loads(line)
                for line in (out / "base_text.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [r["final"] for r in base_text_rows],
                ["<answer>miss</answer>", "<answer>miss</answer>", "<answer>miss</answer>"],
            )

            rl_text_lines = (out / "rl_text.jsonl").read_text(encoding="utf-8").splitlines()
            (out / "rl_text.jsonl").write_text(
                rl_text_lines[0] + "\n", encoding="utf-8"
            )
            calls.clear()
            args.resume = True
            evaluate(args, loader)
            self.assertEqual(calls, [("8B", None, 2)])
            resumed = [
                json.loads(line)["id"]
                for line in (out / "rl_text.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(resumed, ["q0", "q1", "q2"])
