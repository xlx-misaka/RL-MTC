"""Offline unit tests for CoT-SFT rejection-sampling data generation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rlmtc.data.cot import (
    build_cot_messages,
    generate_cot_sft,
    select_best_cot,
    validate_cot_candidate,
)
from rlmtc.tools.visual import reward


class CotSftTests(TestCase):
    def test_build_cot_messages_direct_and_tool(self) -> None:
        direct_row = {
            "messages": [
                {"role": "user", "content": "<image>Rules here\nQuestion: What is A+B?"},
                {"role": "assistant", "content": "<answer>5</answer>"},
            ]
        }
        msgs = build_cot_messages(direct_row)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")
        text = msgs[0]["content"][-1]["text"]
        self.assertIn("Question: What is A+B?", text)
        self.assertIn("1 to 3 concise sentences", text)

        tool_row = {
            "messages": [
                {"role": "user", "content": "<image>Rules here\nQuestion: Value of X2?"},
                {"role": "assistant", "content": '{"tool":"box","ids":["X2"]}'},
                {"role": "user", "content": "<image>Edited view (box on {\"X2\": \"2020\"})."},
                {"role": "assistant", "content": "<answer>42</answer>"},
            ]
        }
        tmsgs = build_cot_messages(tool_row)
        self.assertEqual([m["role"] for m in tmsgs], ["user", "assistant", "user"])
        self.assertEqual(tmsgs[1]["content"], '{"tool":"box","ids":["X2"]}')
        self.assertIn("Edited view", tmsgs[2]["content"][-1]["text"])

    def test_validate_and_select_cot_candidate(self) -> None:
        valid = "Bar A is 12 and Bar B is 7, so 12 - 7 = 5. <answer>5</answer>."
        out = validate_cot_candidate(valid, "5")
        self.assertEqual(out, "Bar A is 12 and Bar B is 7, so 12 - 7 = 5.\n<answer>5</answer>")

        # %-only mismatch gets normalized to gold without %.
        pct = "The 2020 value shown on the bar is 36.2%. <answer>36.2%</answer>"
        fixed = validate_cot_candidate(pct, "36.2")
        self.assertEqual(fixed, "The 2020 value shown on the bar is 36.2%.\n<answer>36.2</answer>")

        # Wrong value stays rejected even with %.
        self.assertIsNone(validate_cot_candidate("Value is 35.1%. <answer>35.1%</answer>", "36.2"))
        # Bare answer, duplicate tag, tool JSON, and overly long text are rejected.
        self.assertIsNone(validate_cot_candidate("<answer>5</answer>", "5"))
        self.assertIsNone(validate_cot_candidate("Check A <answer>4</answer> <answer>5</answer>", "5"))
        self.assertIsNone(validate_cot_candidate('{"tool":"box","ids":["X1"]} <answer>5</answer>', "5"))
        self.assertIsNone(validate_cot_candidate("x" * 520 + " <answer>5</answer>", "5"))

        chosen = select_best_cot(
            [
                "A" * 260 + " <answer>5</answer>",
                "Bar A is 2 and Bar B is 3, so their sum is 5. <answer>5</answer>",
                "wrong reasoning <answer>9</answer>",
            ],
            "5",
        )
        self.assertEqual(
            chosen,
            "Bar A is 2 and Bar B is 3, so their sum is 5.\n<answer>5</answer>",
        )

    def test_generate_cot_sft_with_mock_runner(self) -> None:
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            sft_rows = [
                {
                    "images": ["images/a.png"],
                    "messages": [
                        {"role": "user", "content": "<image>Rule\nQuestion: Q1?"},
                        {"role": "assistant", "content": "<answer>10</answer>"},
                    ],
                },
                {
                    "images": ["images/b.png", "edits/b.png"],
                    "messages": [
                        {"role": "user", "content": "<image>Rule\nQuestion: Q2?"},
                        {"role": "assistant", "content": '{"tool":"box","ids":["X1"]}'},
                        {"role": "user", "content": "<image>Edited view."},
                        {"role": "assistant", "content": "<answer>25.4</answer>"},
                    ],
                },
                {
                    "images": ["images/c.png"],
                    "messages": [
                        {"role": "user", "content": "<image>Rule\nQuestion: Q3?"},
                        {"role": "assistant", "content": "<answer>China</answer>"},
                    ],
                },
            ]
            manifest_rows = [
                {"id": "chart_train-1", "action": "direct", "image": "images/a.png"},
                {"id": "table_train-2", "action": "box", "image": "images/b.png"},
                {"id": "chart_train-3", "action": "direct", "image": "images/c.png"},
            ]
            grpo_rows = [
                {"record_id": "chart_train-1", "solution": "10"},
                {"record_id": "table_train-2", "solution": "25.4"},
                {"record_id": "chart_train-3", "solution": "China"},
            ]
            (data / "sft.jsonl").write_text(
                "\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8"
            )
            (data / "manifest.jsonl").write_text(
                "\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8"
            )
            (data / "grpo.jsonl").write_text(
                "\n".join(json.dumps(r) for r in grpo_rows) + "\n", encoding="utf-8"
            )

            calls: list[int] = []

            def fake_runner(rows, _data_dir, *, n, temperature, top_p, max_tokens):
                calls.append(len(rows))
                if n == 1:
                    return [
                        ["The two bars are 4 and 6, sum is 10. <answer>10</answer>"],
                        ["Too short <answer>99</answer>"],
                        ["Guessing wrong country here. <answer>Japan</answer>"],
                    ]
                # Pass 2 only sees the 2 misses.
                return [
                    [
                        "In the boxed row X1, the value reads 25.4%. <answer>25.4%</answer>",
                        "bad <answer>0</answer>",
                    ],
                    ["Still wrong reasoning here. <answer>USA</answer>"],
                ]

            report = generate_cot_sft(data, data, n_resample=2, runner=fake_runner)
            self.assertEqual(calls, [3, 2])
            self.assertEqual(report["pass1"], 1)
            self.assertEqual(report["pass2"], 1)
            self.assertEqual(report["fallback"], 1)
            self.assertTrue((data / "sft_short.jsonl").is_file())
            self.assertTrue((data / "sft_cot_report.json").is_file())

            updated = [json.loads(line) for line in (data / "sft.jsonl").read_text().splitlines()]
            self.assertEqual(len(updated), 3)
            self.assertEqual(reward(updated[0]["messages"][-1]["content"], "10"), 1.0)
            self.assertEqual(updated[1]["messages"][1]["content"], '{"tool":"box","ids":["X1"]}')
            self.assertEqual(
                updated[1]["messages"][-1]["content"],
                "In the boxed row X1, the value reads 25.4%.\n<answer>25.4</answer>",
            )
            self.assertEqual(updated[2]["messages"][-1]["content"], "<answer>China</answer>")
