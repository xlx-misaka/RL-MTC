"""Offline smoke test using scripted replies and real ms-swift rollout classes."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from accelerate import Accelerator
from swift.infer_engine.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    RequestConfig,
    RolloutOutput,
    UsageInfo,
)
from swift.rl_core.data import OnPolicySample
from swift.rollout import run_multi_turn
from transformers import AutoProcessor

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rlmtc.config import PLANNER
from rlmtc.train.plugin import ReFocusReward, ReFocusTurn


def main() -> None:
    data_dir = Path("data/vtool")
    processor = AutoProcessor.from_pretrained(
        os.getenv("MODEL", PLANNER), local_files_only=True
    )
    tokenizer = processor.tokenizer
    scheduler = ReFocusTurn(max_turns=2, tokenizer=tokenizer)
    row = json.loads((data_dir / "grpo.jsonl").read_text(encoding="utf-8").splitlines()[0])
    boxes = json.loads(row["region_map"])

    def make_sample() -> OnPolicySample:
        return OnPolicySample.from_row(
            {
                "messages": [{"role": "user", "content": row["messages"][0]["content"]}],
                "images": [str((data_dir / row["images"][0]).resolve())],
                "region_map": json.dumps(boxes),
                "solution": row["solution"],
            }
        )

    def scripted(text: str) -> RolloutOutput:
        ids = tokenizer.encode(text, add_special_tokens=False)
        choice = ChatCompletionResponseChoice(
            0, ChatMessage("assistant", text), "stop", token_ids=ids
        )
        return RolloutOutput(
            response=ChatCompletionResponse(
                "scripted", [choice], UsageInfo(0, len(ids), len(ids))
            )
        )

    reply = f"<answer>{row['solution']}</answer>"
    call = json.dumps({"tool": "box", "ids": [next(iter(boxes))]})
    samples = [make_sample(), make_sample()]

    def followup(batch, config):
        for req in batch:
            assert len(req.images) == 2 and req.messages[-1]["content"].startswith("<image>")
        return [scripted(reply) for _ in batch]

    outputs = run_multi_turn(
        [sample.to_infer_request(include_extra=True) for sample in samples],
        [scripted(call), scripted(reply)],
        scheduler,
        followup,
        RequestConfig(),
        2,
    )
    for sample, output, turns in zip(samples, outputs, (2, 1), strict=True):
        sample.apply_rollout_output(rollout_output=output)
        assert len(sample.images) == len(sample.response_token_ids) == turns
        assert sample.rollout_infos["num_turns"] == turns
        assert len(sample.messages) == turns * 2

    scorer = ReFocusReward()
    scores = scorer(
        [sample.messages[-1]["content"] for sample in samples],
        [row["solution"]] * 2,
        rollout_infos=[sample.rollout_infos for sample in samples],
    )
    assert scores == [1, 1]
    metrics = scorer.pop_tool_metrics(Accelerator(cpu=True))
    assert metrics["tool/box_rate"] == 0.5
    assert metrics["tool/direct_accuracy"] == metrics["tool/edited_accuracy"] == 1
    print("ms-swift scripted direct and 2-turn rollout OK")


if __name__ == "__main__":
    main()
