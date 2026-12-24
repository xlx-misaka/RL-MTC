"""Offline unit tests for visual tool protocol v2, compare, merge, and plugin grouping."""

import io
import json
import os
import subprocess
import sys
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from rlmtc.data.build import has_valid_box
from rlmtc.data.demos import format_answer
from rlmtc.eval.compare import compare
from rlmtc.eval.inference import resolve_base_and_sft
from rlmtc.tools.visual import (
    apply_crop_zoom,
    apply_edit,
    classify_action,
    is_tool_attempt,
    parse,
    prompt,
    reader_prompt,
    regions,
    reward,
)
from rlmtc.train.planner import CONFIG, build_plan
from rlmtc.train.runner import merge_sft, run_pipeline


def _stub_module(name, **members):
    module = types.ModuleType(name)
    vars(module).update(members)
    return module


def _load_plugin_module():
    names = (
        "swift",
        "swift.callbacks",
        "swift.rewards",
        "swift.rollout",
        "swift.trainers",
        "swift.trainers.patcher",
        "swift.utils",
        "transformers",
        "rlmtc.train.monitor",
        "rlmtc.train.plugin",
    )
    saved = {name: sys.modules.get(name) for name in names}
    restore = False
    try:
        try:
            import rlmtc.train.plugin as plugin

            return plugin, {}
        except ImportError:
            restore = True
            sys.modules.update(
                {
                    "swift": _stub_module("swift"),
                    "swift.callbacks": _stub_module("swift.callbacks", callbacks_map={}),
                    "swift.rewards": _stub_module("swift.rewards", ORM=object, orms={}),
                    "swift.rollout": _stub_module(
                        "swift.rollout", MultiTurnScheduler=object, multi_turns={}
                    ),
                    "swift.trainers": _stub_module("swift.trainers"),
                    "swift.trainers.patcher": _stub_module(
                        "swift.trainers.patcher",
                        PrinterCallbackNew=object,
                        add_train_message=lambda *a, **k: None,
                    ),
                    "swift.utils": _stub_module(
                        "swift.utils", append_to_jsonl=lambda *a, **k: None
                    ),
                    "transformers": _stub_module("transformers", TrainerCallback=object),
                }
            )
            sys.modules.pop("rlmtc.train.monitor", None)
            sys.modules.pop("rlmtc.train.plugin", None)
            import importlib

            plugin = importlib.import_module("rlmtc.train.plugin")
            return plugin, saved
    except Exception:
        if restore:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod
        raise


class VisualTools(TestCase):
    def test_reward_single_and_cot(self):
        self.assertEqual(reward("<answer>1,000</answer>", "1000.0"), 1.0)
        self.assertEqual(reward("1%", "1"), 0.0)
        self.assertEqual(reward("answer 2", "2"), 0.0)
        self.assertEqual(reward('{"tool":"box","ids":["X1"]}', "1"), 0.0)
        self.assertEqual(
            reward("Bar A is 12 and Bar B is 7, difference is 5.\n<answer>5</answer>.", "5"),
            1.0,
        )
        self.assertEqual(
            reward("First guess <answer>3</answer>, actually <ANSWER> 4 </ANSWER>!", "4"),
            1.0,
        )
        self.assertEqual(reward("<answer><5%</answer>", "<5%"), 1.0)
        self.assertEqual(reward("<answer>foo <answer>4</answer>", "4"), 1.0)
        self.assertEqual(reward("<answer>$1,000</answer>", "$1000.0"), 1.0)
        self.assertEqual(reward("<answer>-$1,000</answer>", "$-1000.0"), 1.0)
        self.assertEqual(reward("<answer>$1000</answer>", "1000"), 0.0)
        self.assertEqual(reward("<answer>$1000</answer>", "€1000"), 0.0)
        self.assertEqual(reward("<answer>50 %</answer>", "50%"), 1.0)
        self.assertEqual(reward("<answer>Yes.</answer>", "Yes"), 1.0)
        self.assertEqual(reward("<answer>U.S.</answer>", "U.S"), 1.0)
        self.assertEqual(reward("<answer>10%.</answer>", "10%"), 1.0)
        self.assertEqual(reward("<answer>+-5</answer>", "5"), 0.0)
        self.assertEqual(reward("<answer>$50%</answer>", "50%"), 0.0)
        self.assertEqual(reward("<answer>4", "4"), 0.0)
        self.assertEqual(reward("4</answer>", "4"), 0.0)
        self.assertEqual(reward("", "4"), 0.0)
        self.assertEqual(reward(None, "4"), 0.0)

    def test_reward_multi_answer(self):
        self.assertEqual(reward("<answer>1,000, 2,000</answer>", "2000|||1000"), 1.0)
        self.assertEqual(
            reward(
                "<answer>Trinidad and Tobago, Jamaica</answer>",
                "Jamaica|||Trinidad and Tobago",
            ),
            1.0,
        )
        self.assertEqual(reward("<answer>2010,2012</answer>", "2010|||2012"), 1.0)
        self.assertEqual(reward("<answer>2012 and 2010</answer>", "2010|||2012"), 1.0)
        self.assertEqual(reward("<answer>2010; 2012</answer>", "2010|||2012"), 1.0)
        self.assertEqual(reward("<answer>2010 ||| 2012</answer>", "2012|||2010"), 1.0)
        self.assertEqual(reward("<answer>2010\n2012</answer>", "2010|||2012"), 1.0)
        self.assertEqual(reward("<answer>2010, 2012, 2014</answer>", "2010|||2012"), 0.0)
        self.assertEqual(reward("<answer>2010</answer>", "2010|||2012"), 0.0)
        self.assertEqual(reward("<answer>1,000</answer>", "1|||000"), 0.0)
        self.assertEqual(reward("<answer>$1,000</answer>", "$1|||000"), 0.0)
        self.assertEqual(reward("<answer>$1,000, $2,000</answer>", "$2000|||$1000"), 1.0)

    def test_parse_and_v2_table_row_col_rules(self):
        table_boxes = {
            "R1": ["Row A", [0, 0, 50, 20]],
            "R2": ["Row B", [0, 20, 50, 40]],
            "C1": ["Col 1", [0, 0, 25, 40]],
        }
        chart_boxes = {
            "X1": ["2020", [0, 0, 20, 40]],
            "Y1": ["10", [0, 0, 40, 20]],
        }
        self.assertEqual(
            parse('{"tool":"box","ids":["R1","R2"]}', table_boxes),
            {"tool": "box", "ids": ["R1", "R2"]},
        )
        self.assertEqual(
            parse('```json\n{"tool":"highlight","ids":["R1"]}\n```', table_boxes),
            {"tool": "highlight", "ids": ["R1"]},
        )
        self.assertEqual(
            parse('Let me zoom in:\n{"tool":"keep","ids":["R2"]}', table_boxes),
            {"tool": "keep", "ids": ["R2"]},
        )
        self.assertIsNone(parse('{"tool":"box","ids":["R1"]} <answer>5</answer>', table_boxes))
        self.assertEqual(
            parse(
                'Oops {"tool":"box","ids":["R1"]}\nActually {"tool":"keep","ids":["R2"]}',
                table_boxes,
            ),
            {"tool": "keep", "ids": ["R2"]},
        )
        self.assertEqual(
            parse(
                '```json\n{"tool":"box","ids":["R1"]}\n```\n{"tool":"highlight","ids":["R2"]}',
                table_boxes,
            ),
            {"tool": "highlight", "ids": ["R2"]},
        )
        # Protocol v2: tables allow R+C for box and highlight, not for keep.
        self.assertEqual(
            parse('{"tool":"box","ids":["R1","C1"]}', table_boxes),
            {"tool": "box", "ids": ["R1", "C1"]},
        )
        self.assertEqual(
            parse('{"tool":"highlight","ids":["C1","R2","R1"]}', table_boxes),
            {"tool": "highlight", "ids": ["C1", "R2", "R1"]},
        )
        self.assertIsNone(parse('{"tool":"keep","ids":["R1","C1"]}', table_boxes))
        # Charts still forbid mixing X and Y axes.
        self.assertIsNone(parse('{"tool":"box","ids":["X1","Y1"]}', chart_boxes))
        self.assertIsNone(parse('{"tool":"highlight","ids":["X1","Y1"]}', chart_boxes))
        self.assertIsNone(parse('{"tool":"keep","ids":[]}', table_boxes))
        self.assertIsNone(parse('{"tool":"invalid","ids":["R1"]}', table_boxes))
        # Protocol v2.1: deduplicate repeated IDs preserving first-seen order.
        self.assertEqual(
            parse('{"tool":"box","ids":["R1","R1"]}', table_boxes),
            {"tool": "box", "ids": ["R1"]},
        )
        self.assertEqual(
            parse('{"tool":"highlight","ids":["R1","C1","R2","C1"]}', table_boxes),
            {"tool": "highlight", "ids": ["R1", "C1", "R2"]},
        )
        many_boxes = {f"X{i}": [str(i), [i, 0, i + 1, 10]] for i in range(1, 25)}
        self.assertEqual(
            parse(json.dumps({"tool": "keep", "ids": [f"X{i}" for i in range(1, 9)]}), many_boxes),
            {"tool": "keep", "ids": [f"X{i}" for i in range(1, 9)]},
        )
        self.assertIsNone(
            parse(json.dumps({"tool": "keep", "ids": [f"X{i}" for i in range(1, 10)]}), many_boxes)
        )
        self.assertEqual(
            parse(json.dumps({"tool": "highlight", "ids": [f"X{i}" for i in range(1, 21)]}), many_boxes),
            {"tool": "highlight", "ids": [f"X{i}" for i in range(1, 21)]},
        )
        self.assertIsNone(
            parse(json.dumps({"tool": "box", "ids": [f"X{i}" for i in range(1, 22)]}), many_boxes)
        )
        self.assertIsNone(parse('{"tool":"box","ids":["R1"]}', {}))

    def test_regions_and_has_valid_box(self):
        legacy_table = {
            "metadata": {
                "type": "table",
                "row_starters": {
                    "Total": {"x1": 0, "y1": 0, "x2": 100, "y2": 20},
                    "Bad": {"x1": 10, "y1": 10, "x2": 10, "y2": 20},
                },
                "columns_bbox": {"Val": {"x1": 50, "y1": 0, "x2": 100, "y2": 40}},
            },
            "messages": [{"role": "user", "content": "<image>What is total?"}],
        }
        self.assertEqual(list(regions(legacy_table)), ["R1", "C1"])
        self.assertTrue(has_valid_box(legacy_table["metadata"]))
        self.assertEqual(prompt(legacy_table).count("<image>"), 1)

        list_table = {
            "metadata": {
                "type": "table",
                "row_starters": [
                    ["Total", {"x1": 0, "y1": 0, "x2": 100, "y2": 20}],
                    ["Total", {"x1": 0, "y1": 20, "x2": 100, "y2": 40}],
                    ["Zero", {"x1": 0, "y1": 40, "x2": 0, "y2": 50}],
                ],
                "columns_bbox": [["Val", {"x1": 50, "y1": 0, "x2": 100, "y2": 40}]],
            },
            "messages": [{"role": "user", "content": "<image>Compare totals"}],
        }
        reg_list = regions(list_table)
        self.assertEqual(list(reg_list), ["R1", "R2", "C1"])
        self.assertEqual(reg_list["R1"][0], "Total")
        self.assertNotEqual(reg_list["R1"][1], reg_list["R2"][1])
        self.assertTrue(has_valid_box(list_table["metadata"]))

        chart = {
            "metadata": {
                "x_values": ["A", "B"],
                "y_values": [],
                "x_values_bbox": {
                    "x1": [0.0, 20.0],
                    "y1": [0.0, 0.0],
                    "x2": [0.0, 40.0],
                    "y2": [10.0, 30.0],
                },
                "y_values_bbox": {"x1": [], "y1": [], "x2": [], "y2": []},
            }
        }
        self.assertEqual(list(regions(chart)), ["X2"])
        self.assertTrue(has_valid_box(chart["metadata"]))

        empty_chart = {
            "metadata": {
                "x_values_bbox": {"x1": [0.0], "y1": [0.0], "x2": [0.0], "y2": [10.0]},
                "y_values_bbox": {"x1": [], "y1": [], "x2": [], "y2": []},
            }
        }
        self.assertFalse(has_valid_box(empty_chart["metadata"]))

    def test_apply_edit_clamping_and_table_intersection(self):
        image = Image.new("RGB", (100, 60), (20, 40, 60))
        boxes = {
            "R1": ["Keep", [-5.2, -3.1, 40.4, 25.6]],
            "R2": ["Mask", [40.0, 0.0, 120.5, 70.9]],
            "C1": ["Col", [10.0, 0.0, 30.0, 60.0]],
        }
        kept = apply_edit(image, boxes, {"tool": "keep", "ids": ["R1"]})
        self.assertEqual(kept.size, image.size)
        self.assertEqual(kept.getpixel((10, 10)), (20, 40, 60))
        self.assertEqual(kept.getpixel((60, 10)), (255, 255, 255))

        boxed = apply_edit(image, boxes, {"tool": "box", "ids": ["R1", "C1"]})
        self.assertEqual(boxed.size, image.size)
        self.assertNotEqual(boxed.getpixel((0, 0)), (20, 40, 60))
        self.assertNotEqual(boxed.getpixel((10, 50)), (20, 40, 60))

        highlighted = apply_edit(image, boxes, {"tool": "highlight", "ids": ["R1", "C1"]})
        self.assertEqual(highlighted.size, image.size)
        self.assertNotEqual(highlighted.getpixel((20, 10)), (20, 40, 60))

    def test_compare_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            before = tmp_path / "before.jsonl"
            after = tmp_path / "after.jsonl"
            rows_b = [
                {"id": "1", "image": "a.png", "solution": "1", "correct": 0.0, "tool": None},
                {"id": "2", "image": "a.png", "solution": "2", "correct": 1.0, "tool": None},
                {"id": "3", "image": "b.png", "solution": "3", "correct": 0.0, "tool": None},
            ]
            rows_a = [
                {
                    "id": "1",
                    "image": "a.png",
                    "solution": "1",
                    "correct": 1.0,
                    "tool": {"tool": "box", "ids": ["X1"]},
                },
                {"id": "2", "image": "a.png", "solution": "2", "correct": 1.0, "tool": None},
                {
                    "id": "3",
                    "image": "b.png",
                    "solution": "3",
                    "correct": 1.0,
                    "tool": {"tool": "keep", "ids": ["X1"]},
                },
            ]
            before.write_text("\n".join(json.dumps(r) for r in rows_b))
            after.write_text("\n".join(json.dumps(r) for r in rows_a))
            buf = io.StringIO()
            with redirect_stdout(buf):
                compare(str(before), str(after))
            out = buf.getvalue()
            self.assertIn("3 questions on 2 images", out)
            self.assertIn("change 66.67 pp", out)

    def test_launch_4b(self):
        self.assertEqual(set(CONFIG["hardware"]), {"40", "48"})
        for tier in CONFIG["hardware"]:
            for phase in ("sft", "grpo"):
                args, meta = build_plan(
                    "full",
                    tier,
                    Path("models/Qwen3-VL-4B-Instruct"),
                    Path("outputs"),
                    phase,
                )
                self.assertEqual(args["lora_rank"], 32)
                self.assertEqual(meta["steps"], 125 if phase == "sft" else 615)

    def test_resolve_base_and_sft(self):
        self.assertEqual(CONFIG["sft"]["learning_rate"], "1e-5")
        self.assertEqual(CONFIG["grpo"]["num_generations"], 8)
        self.assertEqual(CONFIG["generation_batch_by_micro"]["4"], 16)
        self.assertEqual(CONFIG["grpo"]["beta"], "0.005")
        self.assertEqual(CONFIG["grpo"]["temperature"], "1.1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(resolve_base_and_sft("base_4b", None), ("base_4b", None))
            sft_dir = root / "sft"
            sft_ckpt = sft_dir / "checkpoint-63"
            sft_ckpt.mkdir(parents=True)
            (sft_dir / "profile.json").write_text(json.dumps({"phase": "sft"}))
            self.assertEqual(resolve_base_and_sft("base_4b", str(sft_ckpt)), ("base_4b", None))

            legacy_dir = root / "legacy_grpo"
            legacy_ckpt = legacy_dir / "checkpoint-50"
            legacy_ckpt.mkdir(parents=True)
            (legacy_dir / "profile.json").write_text(json.dumps({"phase": "grpo"}))
            self.assertEqual(resolve_base_and_sft("base_4b", str(legacy_ckpt)), ("base_4b", None))

            from rlmtc.train.checkpoint import (
                merged_inventory,
                merged_ready,
                model_identity,
                sft_weights,
                write_adapter_manifest,
            )

            raw = root / "base"
            raw.mkdir()
            (raw / "model.safetensors").write_bytes(b"base")
            merged_dir = sft_dir / "merged"
            merged_dir.mkdir()
            for name in (
                "config.json",
                "tokenizer.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
            ):
                (merged_dir / name).write_text("{}")
            (merged_dir / "model.safetensors.index.json").write_text(
                '{"weight_map":{"x":"a.safetensors","y":"b.safetensors"}}'
            )
            for name in ("a.safetensors", "b.safetensors"):
                (merged_dir / name).write_bytes(b"shard")
            (sft_ckpt / "adapter_config.json").write_text("{}")
            (sft_ckpt / "adapter_model.safetensors").write_bytes(b"sft")
            expected = dict(base_model=model_identity(raw), sft_identity=sft_weights(sft_ckpt))
            (merged_dir / ".merged.json").write_text(
                json.dumps(dict(**expected, files=merged_inventory(merged_dir)))
            )
            grpo_ckpt = root / "grpo/checkpoint-50"
            grpo_ckpt.mkdir(parents=True)
            (grpo_ckpt / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": str(merged_dir)})
            )
            with self.assertRaises(ValueError):
                resolve_base_and_sft(str(raw), grpo_ckpt)
            profile = dict(
                **expected,
                phase="grpo",
                sft_merged=str(merged_dir),
                sft_checkpoint=str(sft_ckpt),
                image_tokens=768,
            )
            write_adapter_manifest(grpo_ckpt, profile)
            self.assertEqual(resolve_base_and_sft(str(raw), grpo_ckpt), (str(merged_dir), None))
            (merged_dir / "a.safetensors").write_bytes(b"x")
            self.assertFalse(merged_ready(merged_dir, expected))
            (merged_dir / "a.safetensors").unlink()
            self.assertEqual(resolve_base_and_sft(str(raw), grpo_ckpt), (str(raw), str(sft_ckpt)))
            (sft_ckpt / "adapter_model.safetensors").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                resolve_base_and_sft(str(raw), grpo_ckpt)

    def test_classify_action_and_format_answer(self):
        for bad in (
            "{'tool':'box','ids':['X1']}",
            '{"Tool":"box","ids":["X1"]}',
            '{"ids":["X1"]}',
            '{"action":"box","ids":["X1"]}',
            '{"to',
            'Let me inspect:\n{"to',
            '```json\n{"bad": 1}\n```',
            '{"tool":"box","ids":["R1"]} <answer>5</answer>',
        ):
            self.assertTrue(is_tool_attempt(bad), bad)
            self.assertEqual(classify_action(bad), "invalid", bad)
        for direct in (
            "<answer>5</answer>",
            "The set is {1, 2}.\n<answer>2</answer>",
            "Based on the chart, the answer is clear.",
            "",
        ):
            self.assertFalse(is_tool_attempt(direct), direct)
            self.assertEqual(classify_action(direct), "direct", direct)
        self.assertEqual(classify_action("<answer>5</answer>", {"action": "box"}), "box")
        self.assertEqual(format_answer("2010|||2012"), "2010, 2012")
        self.assertEqual(format_answer("1,000|||2,000"), "1,000; 2,000")
        self.assertEqual(format_answer("Smith, John|||Doe, Jane"), "Smith, John; Doe, Jane")

    def test_build_import_no_side_effect(self):
        repo = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(repo / "src"))
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, "-c", "import rlmtc.data.build"],
                cwd=tmp,
                env=env,
                check=True,
            )
            self.assertFalse((Path(tmp) / "data").exists())

    def test_plugin_grouping_and_first_turn(self):
        plugin, saved = _load_plugin_module()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                img_path = Path(tmp) / "chart.png"
                Image.new("RGB", (20, 20), "white").save(img_path)
                boxes = {"X1": ["A", [1, 1, 10, 10]]}
                raw_call = '{"tool":"box","ids":["X1"]}'
                req = SimpleNamespace(
                    images=[str(img_path)],
                    messages=[{"role": "user", "content": "<image>Q?"}],
                    data_dict={"region_map": json.dumps(boxes)},
                )
                resp = SimpleNamespace(message=SimpleNamespace(content=raw_call))
                turn = plugin.ReFocusTurn().step(req, resp, 1)
                self.assertEqual(turn["rollout_infos"]["first_turn"], raw_call)

                scorer = plugin.ReFocusReward()
                p1_direct = [{"role": "user", "content": "Q1"}]
                p1_edit = [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": raw_call},
                ]
                p2 = [{"role": "user", "content": "Q2"}]
                p2_bad = [{"role": "user", "content": "Q2"}]
                scores = scorer(
                    ["<answer>1</answer>", "<answer>0</answer>", "<answer>1</answer>", '{"to'],
                    ["1", "1", "1", "1"],
                    messages=[p1_direct, p1_edit, p2, p2_bad],
                    rollout_infos=[
                        {},
                        {"action": "box", "region_ids": ["X1"], "first_turn": raw_call},
                        {},
                        {},
                    ],
                )
                self.assertEqual(scores, [1.0, 0.0, 1.0, 0.0])
                groups = list(scorer.groups)
                self.assertEqual(len(groups), 2)
                self.assertEqual(groups[0][1]["first_turn"], raw_call)
                self.assertEqual(groups[1][1]["action"], "invalid")
                metrics = scorer.pop_tool_metrics(None)
                self.assertEqual(metrics["group/count"], 2)
                self.assertEqual(metrics["tool/invalid_rate"], 0.25)
                self.assertEqual(metrics["tool/direct_accuracy"], 1.0)
                self.assertEqual(metrics["tool/paired_gain"], -1.0)
        finally:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod

    def test_merge_sft_cleanup_and_reuse(self):
        from rlmtc.train.checkpoint import model_identity, sft_weights

        def _write_merged(folder):
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            for name in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "preprocessor_config.json",
            ):
                (folder / name).write_text("{}", encoding="utf-8")
            (folder / "model.safetensors").write_bytes(b"weights")

        calls = []

        class _FakeBase:
            @classmethod
            def from_pretrained(cls, *a, **k):
                calls.append("base")
                return cls()

        class _FakeProcessor:
            @classmethod
            def from_pretrained(cls, *a, **k):
                return cls()

            def save_pretrained(self, dest):
                return None

        class _FakePeft(_FakeBase):
            @classmethod
            def from_pretrained(cls, base, adapter):
                calls.append("peft")
                return cls()

            def merge_and_unload(self):
                return self

            def save_pretrained(self, dest, safe_serialization=True):
                _write_merged(dest)

        with patch.dict(
            sys.modules,
            {
                "torch": _stub_module("torch", bfloat16="bf16"),
                "peft": _stub_module("peft", PeftModel=_FakePeft),
                "transformers": _stub_module(
                    "transformers",
                    Qwen3VLForConditionalGeneration=_FakeBase,
                    AutoProcessor=_FakeProcessor,
                ),
            },
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model = root / "model"
                model.mkdir()
                (model / "config.json").write_text(
                    '{"model_type":"qwen3_vl","text_config":{"hidden_size":2560,"num_hidden_layers":36}}',
                    encoding="utf-8",
                )
                (model / "model.safetensors").write_bytes(b"base")
                sft_ckpt = root / "first/sft/checkpoint-2"
                sft_ckpt.mkdir(parents=True)
                (sft_ckpt / "adapter_config.json").write_text(
                    '{"r":32,"lora_alpha":64}', encoding="utf-8"
                )
                (sft_ckpt / "adapter_model.safetensors").write_bytes(b"lora")
                (sft_ckpt / "trainer_state.json").write_text(
                    '{"global_step":2,"max_steps":2}', encoding="utf-8"
                )
                expected = {
                    "base_model": model_identity(model),
                    "sft_identity": sft_weights(sft_ckpt),
                }
                target = root / "first/sft/merged"
                _write_merged(target)
                (target / ".merged.json").write_text("{bad", encoding="utf-8")
                merge_sft(model, sft_ckpt, target, expected)
                self.assertEqual(calls, ["base", "peft"])
                self.assertFalse(list(target.parent.glob(".invalid-merged-*")))

                calls.clear()
                merge_sft(model, sft_ckpt, target, expected)
                self.assertEqual(calls, [])

                unsafe = root / "unsafe/sft/merged"
                unsafe.mkdir(parents=True)
                (unsafe / "notes.txt").write_text("keep", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-merge"):
                    merge_sft(model, sft_ckpt, unsafe, expected)
                self.assertEqual((unsafe / "notes.txt").read_text(encoding="utf-8"), "keep")

                (root / "grpo.jsonl").write_text(
                    "".join(
                        json.dumps({"images": ["images/a.png"], "record_id": i}) + "\n"
                        for i in range(31)
                    )
                )
                _, sm = build_plan("smoke", "48", model, root / "first", "sft", 32)
                sm["base_model"] = expected["base_model"]
                sm["demo_sha256"] = "demo"
                (sft_ckpt.parent / "profile.json").write_text(json.dumps(sm), encoding="utf-8")
                grpo_calls = []

                def fake_launch(phase, args, meta, preview):
                    grpo_calls.append((phase, args["model"]))

                with patch("rlmtc.train.runner.launch_phase", fake_launch):
                    run_pipeline("smoke", "48", model, root / "reuse", root, init_from_sft=sft_ckpt)
                    self.assertEqual(grpo_calls[-1], ("grpo", target))
                    self.assertFalse((root / "reuse/sft/merged").exists())

    def test_apply_crop_zoom_and_reader_prompt(self):
        # Tall table: R1 header + R10 should be cropped (much shorter than 400px) and upscaled.
        table_img = Image.new("RGB", (600, 400), "white")
        table_boxes = {
            f"R{i}": [f"Row {i}", [10, (i - 1) * 35, 590, i * 35 - 5]]
            for i in range(1, 12)
        }
        table_boxes["C1"] = ["Header", [10, 0, 120, 390]]
        table_boxes["C2"] = ["Metric", [350, 0, 500, 390]]
        with apply_crop_zoom(table_img, table_boxes, {"tool": "box", "ids": ["R10"]}) as zoomed:
            self.assertEqual(zoomed.width, 1200)
            self.assertLess(zoomed.height, 400)
        with apply_crop_zoom(
            table_img, table_boxes, {"tool": "highlight", "ids": ["R10", "C2"]}
        ) as rc_zoom:
            self.assertLess(rc_zoom.width, 1200)
            self.assertLess(rc_zoom.height, 400)

        # Vertical bar chart: preserves Y-axis margin on the left + selected X bar.
        vbar_img = Image.new("RGB", (800, 500), "white")
        vbar_boxes = {
            f"X{i}": [str(2010 + i), [100 + i * 50, 40, 140 + i * 50, 460]]
            for i in range(12)
        }
        with apply_crop_zoom(vbar_img, vbar_boxes, {"tool": "box", "ids": ["X8"]}) as vx:
            self.assertGreater(vx.width, 200)
            self.assertLess(vx.width, 1000)

        # Horizontal bar chart: preserves top/bottom axis strips + selected Y bar.
        hbar_img = Image.new("RGB", (800, 600), "white")
        hbar_boxes = {
            f"Y{i}": [f"Item {i}", [20, 60 + i * 40, 760, 92 + i * 40]]
            for i in range(12)
        }
        with apply_crop_zoom(hbar_img, hbar_boxes, {"tool": "highlight", "ids": ["Y6"]}) as hy:
            self.assertGreater(hy.height, 200)
            self.assertLess(hy.height, 900)

        # Symmetric format constraint across direct, text-only, overlay, and zoom prompts.
        row = {
            "id": "r1",
            "messages": [{"role": "user", "content": "<image>Share?"}],
            "metadata": {
                "type": "table",
                "row_starters": [["Row1", {"x1": 1, "y1": 1, "x2": 100, "y2": 20}]],
                "columns_bbox": [],
            },
        }
        call = {"tool": "box", "ids": ["R1"]}
        direct_p = reader_prompt(row, None)
        text_p = reader_prompt(row, call, include_edit=False)
        overlay_p = reader_prompt(row, call, include_edit=True, edit_mode="overlay")
        zoom_p = reader_prompt(row, call, include_edit=True, edit_mode="zoom")
        for text in (direct_p, text_p, overlay_p, zoom_p):
            self.assertIn("do not add % or extra units", text)
            self.assertNotIn("1 to 3 concise sentences", text)
        self.assertIn("zoomed visual evidence crop", zoom_p)
        self.assertIn('applying "box"', overlay_p)
