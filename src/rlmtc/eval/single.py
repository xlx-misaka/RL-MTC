"""Deterministic single-model evaluation with batching and resume support."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from rlmtc.config import (
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_MAX_NEW_TOKENS,
    PLANNER,
    validate_batch_boundary,
)
from rlmtc.eval.inference import build_user_message, load_generator
from rlmtc.eval.state import completed, prepare
from rlmtc.tools.visual import apply_edit, edited_prompt, parse, prompt, regions, reward


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not results:
        print({"n": 0})
        return None
    summary: dict[str, Any] = {
        "n": len(results),
        "accuracy": statistics.mean(row["correct"] for row in results),
        "tool_rate": statistics.mean(bool(row["tool"]) for row in results),
        "seconds": statistics.mean(row["seconds"] for row in results),
    }
    by_source: dict[str, list[float]] = defaultdict(list)
    for row in results:
        by_source[row["source"]].append(row["correct"])
    if len(by_source) > 1:
        summary["per_source_accuracy"] = {
            src: statistics.mean(vals) for src, vals in sorted(by_source.items())
        }
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=PLANNER)
    parser.add_argument("--adapter")
    parser.add_argument("--system", choices=[""], default="", help="No system prompt")
    parser.add_argument("--data", type=Path, default=Path("data/vtool"))
    parser.add_argument("--split", default="chart_val")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the full split")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument(
        "--image-tokens",
        type=int,
        default=os.getenv("IMAGE_MAX_TOKEN_NUM"),
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, default=0)
    args = parser.parse_args()
    # Keep stop_after outside the prediction identity manifest so partial runs can resume.
    stop_after = vars(args).pop("stop_after")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    rows = prepare(args, args.out.with_suffix(args.out.suffix + ".config.json"))
    results = completed(args.out, rows)
    validate_batch_boundary(stop_after, len(rows), args.batch_size)
    rows = rows[: stop_after or None]
    results = results[: len(rows)]
    pending = rows[len(results) :]
    print(f"[CACHE] {args.out.name} saved={len(results)} pending={len(pending)}", flush=True)
    if not pending:
        summarize_results(results)
        return

    generate_batch = load_generator(
        args.model, args.adapter, args.image_tokens, args.max_new_tokens, args.batch_size
    )
    started = time.perf_counter()
    mode = "a" if args.resume else "x"
    with args.out.open(mode, encoding="utf-8") as dest:
        for start_idx in range(0, len(pending), args.batch_size):
            batch = pending[start_idx : start_idx + args.batch_size]
            batch_start = time.perf_counter()
            images: list[Image.Image] = []
            edited_images: list[Image.Image] = []
            try:
                for row in batch:
                    with Image.open(args.data / row["images"][0]) as image:
                        images.append(image.convert("RGB"))
                messages_list = [
                    [build_user_message(prompt(row, not args.direct).removeprefix("<image>"))]
                    for row in batch
                ]
                first_start = time.perf_counter()
                first_outputs = generate_batch(messages_list, [[im] for im in images])
                first_end = time.perf_counter()
                first_per_item = (first_end - first_start) / len(batch)

                finals = list(first_outputs)
                calls: list[dict[str, Any] | None] = []
                followup_indices: list[int] = []
                followup_messages: list[list[dict[str, Any]]] = []
                followup_images: list[list[Image.Image]] = []
                for idx, (row, im, first) in enumerate(zip(batch, images, first_outputs, strict=True)):
                    boxes = regions(row)
                    call = None if args.direct else parse(first, boxes)
                    calls.append(call)
                    if call is not None:
                        edited = apply_edit(im, boxes, call)
                        edited_images.append(edited)
                        msgs = messages_list[idx] + [
                            {"role": "assistant", "content": first},
                            build_user_message(edited_prompt(call, boxes)),
                        ]
                        followup_indices.append(idx)
                        followup_messages.append(msgs)
                        followup_images.append([im, edited])

                edit_end = time.perf_counter()
                second_per_item = 0.0
                if followup_indices:
                    second_start = time.perf_counter()
                    followup_outputs = generate_batch(followup_messages, followup_images)
                    second_per_item = (time.perf_counter() - second_start) / len(
                        followup_indices
                    )
                    for idx, final in zip(followup_indices, followup_outputs, strict=True):
                        finals[idx] = final

                for row, first, final, call in zip(batch, first_outputs, finals, calls, strict=True):
                    elapsed = first_per_item + (second_per_item if call is not None else 0.0)
                    record = {
                        "id": row["id"],
                        "image": row["images"][0],
                        "source": row["source"],
                        "first": first,
                        "final": final,
                        "tool": call,
                        "solution": row["solution"],
                        "correct": reward(final, row["solution"]),
                        "seconds": elapsed,
                    }
                    results.append(record)
                    print(json.dumps(record, ensure_ascii=False), file=dest, flush=True)
                elapsed = time.perf_counter() - started
                eta = elapsed * (len(rows) - len(results)) / (start_idx + len(batch))
                print(
                    f"[EVAL ] {len(results)}/{len(rows)} {args.out.stem} "
                    f"| read={first_start - batch_start:.2f}s first={first_end - first_start:.2f}s "
                    f"edit={edit_end - first_end:.2f}s "
                    f"second={second_per_item * len(followup_indices):.2f}s "
                    f"| model ETA={eta / 60:.1f}min",
                    flush=True,
                )
            finally:
                for im in images:
                    im.close()
                for im in edited_images:
                    im.close()

    summarize_results(results)


if __name__ == "__main__":
    main()
