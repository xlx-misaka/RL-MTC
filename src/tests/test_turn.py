"""Offline smoke test using scripted replies and real ms-swift rollout classes."""

import json
import os
from pathlib import Path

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

from src.weights import PLANNER
from src.train.refocus_plugin import ReFocusReward, ReFocusTurn
from src.train.vtool import prompt, regions


def main():
    data = Path("data/vtool")
    processor = AutoProcessor.from_pretrained(
        os.getenv("MODEL", PLANNER), local_files_only=True
    )
    tok = processor.tokenizer
    scheduler = ReFocusTurn(max_turns=2, tokenizer=tok)
    row = json.loads((data / "smoke_32.jsonl").read_text(encoding="utf-8").splitlines()[0])
    boxes = regions(row)

    def sample():
        return OnPolicySample.from_row(
            {
                "messages": [{"role": "user", "content": prompt(row)}],
                "images": [str((data / row["images"][0]).resolve())],
                "region_map": json.dumps(boxes),
                "solution": row["solution"],
            }
        )

    def scripted(text):
        ids = tok.encode(text, add_special_tokens=False)
        choice = ChatCompletionResponseChoice(
            0, ChatMessage("assistant", text), "stop", token_ids=ids
        )
        return RolloutOutput(
            response=ChatCompletionResponse(
                "scripted", [choice], UsageInfo(0, len(ids), len(ids))
            )
        )

    reply = "<answer>" + row["solution"] + "</answer>"
    call = json.dumps({"tool": "box", "ids": [next(iter(boxes))]})
    samples = [sample(), sample()]

    def followup(batch, config):
        for req in batch:
            assert len(req.images) == 2 and req.messages[-1]["content"].startswith(
                "<image>"
            )
        return [scripted(reply) for _ in batch]

    outputs = run_multi_turn(
        [s.to_infer_request(include_extra=True) for s in samples],
        [scripted(call), scripted(reply)],
        scheduler,
        followup,
        RequestConfig(),
        2,
    )
    for s, o, n in zip(samples, outputs, [2, 1]):
        s.apply_rollout_output(rollout_output=o)
        assert len(s.images) == len(s.response_token_ids) == n
        assert s.rollout_infos["num_turns"] == n
        assert len(s.messages) == n * 2
    from accelerate import Accelerator

    scorer = ReFocusReward()
    scores = scorer(
        [s.messages[-1]["content"] for s in samples],
        [row["solution"]] * 2,
        rollout_infos=[s.rollout_infos for s in samples],
    )
    assert scores == [1, 1]
    metrics = scorer.pop_tool_metrics(Accelerator(cpu=True))
    assert metrics["tool/box_rate"] == 0.5
    assert metrics["tool/direct_accuracy"] == metrics["tool/edited_accuracy"] == 1
    print("ms-swift scripted direct and 2-turn rollout OK")


if __name__ == "__main__":
    main()
