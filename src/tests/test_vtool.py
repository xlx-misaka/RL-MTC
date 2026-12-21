"""Offline unit tests for vtool, compare, and kit POSIX paths (no GPU or dataset needed)."""

import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from src.prep.build import _has_valid_box
from src.evaluation.compare import compare
from src.evaluation.single import resolve_base_and_sft
from src.train.launch import CONFIG, plan
from src.train.vtool import apply_edit, parse, prompt, regions, reward


def test_reward_single_and_cot():
    assert reward("<answer>1,000</answer>", "1000.0") == 1.0
    assert reward("1%", "1") == 0.0
    assert reward("answer 2", "2") == 0.0
    assert reward('{"tool":"box","ids":["X1"]}', "1") == 0.0
    assert (
        reward("Bar A is 12 and Bar B is 7, difference is 5.\n<answer>5</answer>.", "5")
        == 1.0
    )
    assert (
        reward("First guess <answer>3</answer>, actually <ANSWER> 4 </ANSWER>!", "4")
        == 1.0
    )
    assert reward("<answer>4", "4") == 0.0
    assert reward("4</answer>", "4") == 0.0
    assert reward("", "4") == 0.0
    assert reward(None, "4") == 0.0


def test_reward_multi_answer():
    assert reward("<answer>1,000, 2,000</answer>", "2000|||1000") == 1.0
    assert (
        reward(
            "<answer>Trinidad and Tobago, Jamaica</answer>",
            "Jamaica|||Trinidad and Tobago",
        )
        == 1.0
    )
    assert reward("<answer>2010,2012</answer>", "2010|||2012") == 1.0
    assert reward("<answer>2012 and 2010</answer>", "2010|||2012") == 1.0
    assert reward("<answer>2010; 2012</answer>", "2010|||2012") == 1.0
    assert reward("<answer>2010 ||| 2012</answer>", "2012|||2010") == 1.0
    assert reward("<answer>2010\n2012</answer>", "2010|||2012") == 1.0
    assert reward("<answer>2010, 2012, 2014</answer>", "2010|||2012") == 0.0
    assert reward("<answer>2010</answer>", "2010|||2012") == 0.0
    assert reward("<answer>1,000</answer>", "1|||000") == 0.0


def test_parse():
    boxes = {
        "R1": ["Row A", [0, 0, 50, 20]],
        "R2": ["Row A", [0, 20, 50, 40]],
        "C1": ["Col 1", [0, 0, 25, 40]],
    }
    assert parse('{"tool":"box","ids":["R1","R2"]}', boxes) == {
        "tool": "box",
        "ids": ["R1", "R2"],
    }
    assert parse('```json\n{"tool":"highlight","ids":["R1"]}\n```', boxes) == {
        "tool": "highlight",
        "ids": ["R1"],
    }
    assert parse('Let me zoom in:\n{"tool":"keep","ids":["R2"]}', boxes) == {
        "tool": "keep",
        "ids": ["R2"],
    }
    assert parse('{"tool":"box","ids":["R1"]} <answer>5</answer>', boxes) is None
    assert parse('{"tool":"keep","ids":[]}', boxes) is None
    assert parse('{"tool":"invalid","ids":["R1"]}', boxes) is None
    assert parse('{"tool":"box","ids":["R1","C1"]}', boxes) is None
    assert parse('{"tool":"box","ids":["R1","R1"]}', boxes) is None
    assert parse('{"tool":"box","ids":["R1"]}', {}) is None


def test_regions_and_has_valid_box():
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
    reg_legacy = regions(legacy_table)
    assert list(reg_legacy) == ["R1", "C1"]
    assert _has_valid_box(legacy_table["metadata"])
    assert prompt(legacy_table).count("<image>") == 1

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
    assert list(reg_list) == ["R1", "R2", "C1"]
    assert reg_list["R1"][0] == "Total" and reg_list["R2"][0] == "Total"
    assert reg_list["R1"][1] != reg_list["R2"][1]
    assert _has_valid_box(list_table["metadata"])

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
    assert list(regions(chart)) == ["X2"]
    assert _has_valid_box(chart["metadata"])

    empty_chart = {
        "metadata": {
            "x_values_bbox": {"x1": [0.0], "y1": [0.0], "x2": [0.0], "y2": [10.0]},
            "y_values_bbox": {"x1": [], "y1": [], "x2": [], "y2": []},
        }
    }
    assert not _has_valid_box(empty_chart["metadata"])


def test_apply_edit_clamping():
    im = Image.new("RGB", (100, 60), (20, 40, 60))
    boxes = {
        "R1": ["Keep", [-5.2, -3.1, 40.4, 25.6]],
        "R2": ["Mask", [40.0, 0.0, 120.5, 70.9]],
        "R3": ["Offscreen", [150.0, 0.0, 180.0, 20.0]],
    }
    kept = apply_edit(im, boxes, {"tool": "keep", "ids": ["R1"]})
    assert kept.size == im.size
    assert kept.getpixel((10, 10)) == (20, 40, 60)
    assert kept.getpixel((60, 10)) == (255, 255, 255)

    boxed = apply_edit(im, boxes, {"tool": "box", "ids": ["R1"]})
    assert boxed.size == im.size
    assert boxed.getpixel((0, 0)) != (20, 40, 60)

    hi = apply_edit(im, boxes, {"tool": "highlight", "ids": ["R1"]})
    assert hi.size == im.size
    assert hi.getpixel((10, 10)) != (20, 40, 60)


def test_compare_bootstrap():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        before = tmp_path / "before.jsonl"
        after = tmp_path / "after.jsonl"
        rows_b = [
            {
                "id": "1",
                "image": "a.png",
                "solution": "1",
                "correct": 0.0,
                "tool": None,
            },
            {
                "id": "2",
                "image": "a.png",
                "solution": "2",
                "correct": 1.0,
                "tool": None,
            },
            {
                "id": "3",
                "image": "b.png",
                "solution": "3",
                "correct": 0.0,
                "tool": None,
            },
        ]
        rows_a = [
            {
                "id": "1",
                "image": "a.png",
                "solution": "1",
                "correct": 1.0,
                "tool": {"tool": "box", "ids": ["X1"]},
            },
            {
                "id": "2",
                "image": "a.png",
                "solution": "2",
                "correct": 1.0,
                "tool": None,
            },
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
        assert "3 questions on 2 images" in out
        assert "change 66.67 pp" in out


def test_posix_arcname():
    assert Path("src/train/vtool.py").as_posix() == "src/train/vtool.py"
    assert Path("src", "prep", "kit.py").as_posix() == "src/prep/kit.py"


def test_launch_4b():
    assert set(CONFIG["hardware"]) == {"40", "48"}
    for tier in CONFIG["hardware"]:
        for phase in ("sft", "grpo"):
            args, meta = plan(
                "full",
                tier,
                Path("models/Qwen3-VL-4B-Instruct"),
                Path("outputs"),
                phase,
            )
            assert args["lora_rank"] == 32
            assert meta["steps"] == (63 if phase == "sft" else 625)


def test_resolve_base_and_sft():
    assert CONFIG["sft"]["learning_rate"] == "1e-5"
    assert CONFIG["grpo"]["num_generations"] == 8
    assert CONFIG["grpo"]["generation_batch_size"] == 8
    assert CONFIG["grpo"]["beta"] == "0.005"
    assert CONFIG["grpo"]["temperature"] == "1.1"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert resolve_base_and_sft("base_4b", None) == ("base_4b", None)
        sft_dir = root / "sft"
        sft_ckpt = sft_dir / "checkpoint-63"
        sft_ckpt.mkdir(parents=True)
        (sft_dir / "profile.json").write_text(json.dumps({"phase": "sft"}))
        assert resolve_base_and_sft("base_4b", str(sft_ckpt)) == ("base_4b", None)

        legacy_dir = root / "legacy_grpo"
        legacy_ckpt = legacy_dir / "checkpoint-50"
        legacy_ckpt.mkdir(parents=True)
        (legacy_dir / "profile.json").write_text(json.dumps({"phase": "grpo"}))
        assert resolve_base_and_sft("base_4b", str(legacy_ckpt)) == ("base_4b", None)

        from src.train.checkpoint import (
            merged_inventory, merged_ready, model_identity, sft_weights, write_adapter_manifest,
        )
        raw = root / "base"
        raw.mkdir()
        (raw / "model.safetensors").write_bytes(b"base")
        merged_dir = sft_dir / "merged"
        merged_dir.mkdir()
        for name in ("config.json", "tokenizer.json", "preprocessor_config.json", "tokenizer_config.json"):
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
        def expect_failure():
            try:
                resolve_base_and_sft(str(raw), grpo_ckpt)
            except ValueError:
                return
            raise AssertionError("Unverified GRPO dependencies")
        expect_failure()
        profile = dict(**expected, phase="grpo", sft_merged=str(merged_dir),
                       sft_checkpoint=str(sft_ckpt), image_tokens=768)
        write_adapter_manifest(grpo_ckpt, profile)
        assert resolve_base_and_sft(str(raw), grpo_ckpt) == (str(merged_dir), None)
        (merged_dir / "a.safetensors").write_bytes(b"x")
        assert not merged_ready(merged_dir, expected)
        (merged_dir / "a.safetensors").unlink()
        assert resolve_base_and_sft(str(raw), grpo_ckpt) == (str(raw), str(sft_ckpt))
        (sft_ckpt / "adapter_model.safetensors").write_bytes(b"wrong")
        expect_failure()


def main():
    tests = [
        test_reward_single_and_cot,
        test_reward_multi_answer,
        test_parse,
        test_regions_and_has_valid_box,
        test_apply_edit_clamping,
        test_compare_bootstrap,
        test_posix_arcname,
        test_launch_4b,
        test_resolve_base_and_sft,
    ]
    for fn in tests:
        fn()
        print("OK", fn.__name__)
    print(f"All {len(tests)} offline unit tests passed.")


if __name__ == "__main__":
    main()
