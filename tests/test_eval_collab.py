"""Offline paired collaborative evaluation regression tests."""

import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from rlmtc.eval.collab import evaluate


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
                self.assertIn("do not add %", text)
                self.assertNotIn("1 to 3 concise sentences", text)
                if len(images[0]) == 2:
                    self.assertIn("March", text)
                    self.assertIn("cross-check", text)
                    self.assertIn('applying "box"', text)
                    self.assertEqual(images[0][0].size, images[0][1].size)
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
                max_new_tokens=1024,
                batch_size=1,
            )
            evaluate(args, loader)
            self.assertEqual(calls, [("4B", "rl"), ("8B", None)])
            self.assertFalse((out / "base.jsonl").exists())
            direct, rl = [
                json.loads((out / f"{key}.jsonl").read_text())
                for key in ("direct", "rl")
            ]
            self.assertEqual(direct["correct"], 0)
            self.assertEqual(rl["correct"], 1)
            self.assertEqual(rl["tool"]["ids"], ["R1"])
            summary = json.loads((out / "summary.json").read_text())
            self.assertIn("direct_to_rl", summary)
            self.assertNotIn("base", summary)
            self.assertNotIn("base_to_rl", summary)

            args.resume = True
            calls.clear()
            (out / "rl.jsonl").write_text("")
            evaluate(args, loader)
            self.assertEqual(calls, [("8B", None)])
            self.assertEqual(json.loads((out / "summary.json").read_text())["rl"]["n"], 1)
            calls.clear()
            evaluate(args, loader)
            self.assertFalse(calls)
            args.reader = "different"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                evaluate(args, loader)

    def test_collab_without_adapter_runs_base_only(self):
        calls = []

        def loader(model, adapter, tokens, length):
            calls.append((model, adapter))

            def generate(messages, images):
                if model == "4B":
                    return ['{"tool":"box","ids":["R1"]}']
                return ["<answer>hit</answer>" if len(images[0]) == 2 else "<answer>miss</answer>"]

            return generate

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            Image.new("RGB", (12, 12), "white").save(data / "i.png")
            row = {
                "id": "one",
                "images": ["i.png"],
                "source": "test",
                "solution": "hit",
                "messages": [{"content": "<image>Value?"}],
                "metadata": {
                    "type": "table",
                    "columns_bbox": {},
                    "row_starters": {"Row": {"x1": 1, "y1": 1, "x2": 10, "y2": 10}},
                },
            }
            (data / "chart_val.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            out = data / "results"
            args = Namespace(
                data=data,
                split="chart_val",
                limit=0,
                out=out,
                planner="4B",
                reader="8B",
                adapter=None,
                image_tokens=768,
                max_new_tokens=1024,
                batch_size=1,
            )
            evaluate(args, loader)
            self.assertEqual(calls, [("4B", None), ("8B", None)])
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("direct_to_base", summary)
            self.assertNotIn("rl", summary)
            self.assertEqual(summary["base"]["accuracy"], 1.0)

    def test_batched_collab_and_resume(self):
        calls = []

        def loader(model, adapter, tokens, length, batch_size):
            self.assertEqual(batch_size, 2)
            calls.append((model, adapter, batch_size))

            def generate(messages_list, images_list):
                self.assertEqual(len(messages_list), len(images_list))
                outputs = []
                for msgs, imgs in zip(messages_list, images_list, strict=True):
                    text = msgs[0]["content"][-1]["text"]
                    if model == "4B":
                        if adapter and ("q0" in text or "q2" in text):
                            outputs.append('{"tool":"box","ids":["R1"]}')
                        else:
                            outputs.append("<answer>skip</answer>")
                    else:
                        outputs.append("<answer>hit</answer>" if len(imgs) == 2 else "<answer>miss</answer>")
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
                        "row_starters": [["Row", {"x1": 1, "y1": 1, "x2": 10, "y2": 10}]],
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
                max_new_tokens=1024,
                batch_size=2,
            )
            evaluate(args, loader)
            self.assertEqual(calls, [("4B", "rl", 2), ("8B", None, 2)])
            self.assertFalse((out / "base.jsonl").exists())
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["direct"]["accuracy"], 0.0)
            self.assertNotIn("base", summary)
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
                for msgs, imgs in zip(messages_list, images_list, strict=True):
                    text = msgs[0]["content"][-1]["text"]
                    if model == "4B":
                        if adapter and ("q0" in text or "q2" in text):
                            outputs.append('{"tool":"box","ids":["R1"]}')
                        else:
                            outputs.append("<answer>skip</answer>")
                    else:
                        self.assertIn("do not add %", text)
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
                        "row_starters": [["Row", {"x1": 1, "y1": 1, "x2": 10, "y2": 10}]],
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
                max_new_tokens=1024,
                batch_size=2,
                text_ablation=True,
            )
            evaluate(args, loader)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("direct_to_rl_text", summary)
            self.assertIn("rl_text_to_rl", summary)
            self.assertNotIn("base_text", summary)
            self.assertFalse((out / "base_text.jsonl").exists())
            rl_text_rows = [
                json.loads(line)
                for line in (out / "rl_text.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [r["final"] for r in rl_text_rows],
                ["<answer>hint</answer>", "<answer>miss</answer>", "<answer>hint</answer>"],
            )
            self.assertEqual([bool(r["tool"]) for r in rl_text_rows], [True, False, True])

            rl_text_lines = (out / "rl_text.jsonl").read_text(encoding="utf-8").splitlines()
            (out / "rl_text.jsonl").write_text(rl_text_lines[0] + "\n", encoding="utf-8")
            calls.clear()
            args.resume = True
            evaluate(args, loader)
            self.assertEqual(calls, [("8B", None, 2)])
            resumed = [
                json.loads(line)["id"]
                for line in (out / "rl_text.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(resumed, ["q0", "q1", "q2"])

    def test_zoom_edit_mode(self):
        def loader(model, adapter, tokens, length):
            def generate(messages, images):
                text = messages[0][0]["content"][-1]["text"]
                if model == "4B":
                    return ['{"tool":"box","ids":["R1"]}']
                if len(images[0]) == 2:
                    self.assertIn("zoomed visual evidence crop", text)
                    self.assertNotEqual(images[0][0].size, images[0][1].size)
                    return ["<answer>hit</answer>"]
                return ["<answer>miss</answer>"]

            return generate

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            Image.new("RGB", (10, 10), "white").save(data / "i.png")
            row = {
                "id": "one",
                "images": ["i.png"],
                "source": "test",
                "solution": "hit",
                "messages": [{"content": "<image>Value?"}],
                "metadata": {
                    "type": "table",
                    "columns_bbox": {},
                    "row_starters": {"Row": {"x1": 1, "y1": 1, "x2": 8, "y2": 8}},
                },
            }
            (data / "chart_val.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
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
                max_new_tokens=1024,
                batch_size=1,
                edit_mode="zoom",
            )
            evaluate(args, loader)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["rl"]["accuracy"], 1.0)
