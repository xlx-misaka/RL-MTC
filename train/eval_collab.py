"""Paired 8B direct / 4B base + 8B / 4B LoRA + 8B evaluation on one GPU."""

import argparse
import gc
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import PLANNER, READER
from train.compare import compare
from train.eval import _print_summary, load_generator, user
from train.eval_state import completed, prepare
from train.vtool import apply_edit, parse, prompt, reader_prompt, regions, reward


def predict(generate, text, images):
    return generate([[user(text, len(images))]], [images])[0]


def plan_rows(rows, data, generate, dest, batch_size=1):
    for start_idx in range(0, len(rows), batch_size):
        chunk = rows[start_idx : start_idx + batch_size]
        with ExitStack() as stack:
            images = [
                stack.enter_context(
                    stack.enter_context(Image.open(data / row["images"][0])).convert(
                        "RGB"
                    )
                )
                for row in chunk
            ]
            messages_list = [
                [user(prompt(row).removeprefix("<image>"))] for row in chunk
            ]
            start = time.perf_counter()
            firsts = generate(messages_list, [[image] for image in images])
            elapsed = (time.perf_counter() - start) / len(chunk)
        for row, first in zip(chunk, firsts):
            call = parse(first, regions(row))
            record = {
                "id": row["id"],
                "first": first,
                "tool": call,
                "seconds": elapsed,
            }
            print(json.dumps(record, ensure_ascii=False), file=dest, flush=True)
            yield record


def read_row(row, image, generate, plan=None, direct=None):
    first, call, elapsed = plan or (None, None, 0)
    start = time.perf_counter()
    if call:
        with apply_edit(image, regions(row), call) as edited:
            final = predict(generate, reader_prompt(row, call), [image, edited])
    elif direct is not None:
        # Charge the same reader latency even though its deterministic output is reused.
        return {**direct, "first": first, "seconds": elapsed + direct["seconds"]}
    else:
        final = predict(generate, reader_prompt(row, None), [image])
    return {
        "id": row["id"],
        "image": row["images"][0],
        "source": row["source"],
        "first": first if plan else final,
        "final": final,
        "tool": call,
        "correct": reward(final, row["solution"]),
        "solution": row["solution"],
        "seconds": elapsed + (time.perf_counter() - start),
    }


def evaluate(a, loader=load_generator):
    batch_size = getattr(a, "batch_size", 1)
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    def _load(model, adapter):
        if batch_size > 1:
            return loader(model, adapter, a.image_tokens, a.max_new_tokens, batch_size)
        return loader(model, adapter, a.image_tokens, a.max_new_tokens)

    rows = prepare(a, a.out / "config.json")
    groups = {"base": None}
    if a.adapter:
        groups["rl"] = a.adapter
    results = {k: completed(a.out / f"{k}.jsonl", rows) for k in ("direct", *groups)}
    plans = {}
    for group, adapter in groups.items():
        if len(results[group]) == len(rows):
            continue
        cache = a.out / f"{group}.plans.jsonl"
        plans[group] = completed(cache, rows)
        pending = rows[len(plans[group]) :]
        if not pending:
            continue
        print(f"[PLAN ] {group} | {len(pending)} remaining", flush=True)
        generate = _load(a.planner, adapter)
        with cache.open("a", encoding="utf-8") as dest:
            plans[group].extend(plan_rows(pending, a.data, generate, dest, batch_size))
        del generate
        gc.collect()
        if loader is load_generator:
            import torch

            torch.cuda.empty_cache()

    start = min(map(len, results.values()))
    if start < len(rows):
        print(f"[READ ] {a.reader} | {len(rows) - start} remaining", flush=True)
        reader = _load(a.reader, None)
        with ExitStack() as stack:
            files = {
                k: stack.enter_context(
                    (a.out / f"{k}.jsonl").open("a", encoding="utf-8")
                )
                for k in results
            }
            for chunk_start in range(start, len(rows), batch_size):
                chunk_indices = list(
                    range(chunk_start, min(chunk_start + batch_size, len(rows)))
                )
                with ExitStack() as img_stack:
                    images = [
                        img_stack.enter_context(
                            img_stack.enter_context(
                                Image.open(a.data / rows[i]["images"][0])
                            ).convert("RGB")
                        )
                        for i in chunk_indices
                    ]
                    missing_direct = [
                        pos
                        for pos, i in enumerate(chunk_indices)
                        if i >= len(results["direct"])
                    ]
                    if missing_direct:
                        t0 = time.perf_counter()
                        direct_outputs = reader(
                            [
                                [user(reader_prompt(rows[chunk_indices[pos]], None), 1)]
                                for pos in missing_direct
                            ],
                            [[images[pos]] for pos in missing_direct],
                        )
                        direct_elapsed = (time.perf_counter() - t0) / len(
                            missing_direct
                        )
                        for pos, final in zip(missing_direct, direct_outputs):
                            row = rows[chunk_indices[pos]]
                            result = {
                                "id": row["id"],
                                "image": row["images"][0],
                                "source": row["source"],
                                "first": final,
                                "final": final,
                                "tool": None,
                                "correct": reward(final, row["solution"]),
                                "solution": row["solution"],
                                "seconds": direct_elapsed,
                            }
                            results["direct"].append(result)
                            print(
                                json.dumps(result, ensure_ascii=False),
                                file=files["direct"],
                                flush=True,
                            )

                    for key in groups:
                        missing = [
                            pos
                            for pos, i in enumerate(chunk_indices)
                            if i >= len(results[key])
                        ]
                        if not missing:
                            continue
                        pending_records = {}
                        edit_items = []
                        with ExitStack() as edit_stack:
                            for pos in missing:
                                i = chunk_indices[pos]
                                row = rows[i]
                                plan = plans[key][i]
                                call = plan["tool"]
                                if call:
                                    edited = edit_stack.enter_context(
                                        apply_edit(images[pos], regions(row), call)
                                    )
                                    edit_items.append((pos, i, row, plan, edited))
                                else:
                                    direct = results["direct"][i]
                                    pending_records[pos] = {
                                        **direct,
                                        "first": plan["first"],
                                        "seconds": plan["seconds"] + direct["seconds"],
                                    }
                            if edit_items:
                                t0 = time.perf_counter()
                                edited_outputs = reader(
                                    [
                                        [
                                            user(
                                                reader_prompt(row, plan["tool"]),
                                                2,
                                            )
                                        ]
                                        for _, _, row, plan, _ in edit_items
                                    ],
                                    [
                                        [images[pos], edited]
                                        for pos, _, _, _, edited in edit_items
                                    ],
                                )
                                read_elapsed = (time.perf_counter() - t0) / len(
                                    edit_items
                                )
                                for (pos, i, row, plan, _), final in zip(
                                    edit_items, edited_outputs
                                ):
                                    pending_records[pos] = {
                                        "id": row["id"],
                                        "image": row["images"][0],
                                        "source": row["source"],
                                        "first": plan["first"],
                                        "final": final,
                                        "tool": plan["tool"],
                                        "correct": reward(final, row["solution"]),
                                        "solution": row["solution"],
                                        "seconds": plan["seconds"] + read_elapsed,
                                    }
                        for pos in missing:
                            result = pending_records[pos]
                            results[key].append(result)
                            print(
                                json.dumps(result, ensure_ascii=False),
                                file=files[key],
                                flush=True,
                            )
                done = chunk_indices[-1] + 1
                if done // 25 > chunk_start // 25 or done == len(rows):
                    print(f"[READ ] {done}/{len(rows)}", flush=True)
    summary = {}
    for key, values in results.items():
        print(f"[{key}] ", end="")
        summary[key] = _print_summary(values)
    for before, after in [("direct", "base"), ("base", "rl"), ("direct", "rl")]:
        if after in results:
            print(f"[PAIR ] {before} -> {after}")
            summary[f"{before}_to_{after}"] = compare(
                a.out / f"{before}.jsonl", a.out / f"{after}.jsonl"
            )

    (a.out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--planner", default=PLANNER)
    cli.add_argument("--reader", default=READER)
    cli.add_argument(
        "--adapter", help="4B checkpoint; omit for the two baseline groups"
    )
    cli.add_argument("--split", default="chart_val")
    cli.add_argument("--data", type=Path, default=Path("data/vtool"))
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument(
        "--out", type=Path, required=True, help="New directory for paired JSONL files"
    )
    cli.add_argument(
        "--image-tokens", type=int, default=os.getenv("IMAGE_MAX_TOKEN_NUM")
    )
    cli.add_argument("--max-new-tokens", type=int, default=512)
    cli.add_argument("--batch-size", type=int, default=1)
    cli.add_argument("--system", choices=[""], default="", help="No system prompt")
    cli.add_argument(
        "--resume",
        action="store_true",
        help="Continue interrupted planning and reading",
    )
    evaluate(cli.parse_args())


if __name__ == "__main__":
    main()
