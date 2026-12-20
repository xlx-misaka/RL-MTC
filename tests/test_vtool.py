"""Offline unit tests for vtool, compare, and kit POSIX paths (no GPU or dataset needed)."""

import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from prep.build import _has_valid_box
from train.compare import compare
from train.launch import CONFIG, plan
from train.vtool import apply_edit, parse, prompt, regions, reward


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
    assert Path("train/vtool.py").as_posix() == "train/vtool.py"
    assert Path("prep", "kit.py").as_posix() == "prep/kit.py"


def test_launch_4b_vllm_and_grpo8():
    assert CONFIG["base"]["save_total_limit"] == "12"
    args, meta = plan(
        "full",
        "grpo8",
        "48",
        1,
        "vllm",
        {"MODEL": "models/Qwen3-VL-4B-Instruct", "IMAGE_MAX_TOKEN_NUM": "1152"},
    )
    assert args["use_vllm"] == "true"
    assert args["vllm_mode"] == "colocate"
    assert args["num_generations"] == 8
    assert args["gradient_accumulation_steps"] == 64
    assert meta["image_tokens"] == 1152
    for tier in ("40", "48", "80", "96"):
        for count in (1, 2, 4, 8):
            a, m = plan("smoke", "grpo8", tier, count, "auto", {})
            assert (
                a["gradient_accumulation_steps"] * count == m["trajectories_per_step"]
            )
            assert m["num_generations"] == 8
    try:
        plan("smoke", "grpo", "40", 2, "auto", {"SEQS": "2"})
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError for SEQS on auto transformers profile"
        )


def main():
    tests = [
        test_reward_single_and_cot,
        test_reward_multi_answer,
        test_parse,
        test_regions_and_has_valid_box,
        test_apply_edit_clamping,
        test_compare_bootstrap,
        test_posix_arcname,
        test_launch_4b_vllm_and_grpo8,
    ]
    for fn in tests:
        fn()
        print("OK", fn.__name__)
    print(f"All {len(tests)} offline unit tests passed.")


if __name__ == "__main__":
    main()
