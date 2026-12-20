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

from train.compare import compare
from train.eval import _print_summary, load_generator, user
from train.eval_state import completed, prepare
from train.vtool import apply_edit, parse, prompt, reader_prompt, regions, reward


def predict(generate, text, images):
    return generate([[user(text, len(images))]], [images])[0]


def plan_rows(rows, data, generate, dest):
    for row in rows:
        with Image.open(data / row["images"][0]) as src, src.convert("RGB") as image:
            start = time.perf_counter()
            first = predict(generate, prompt(row).removeprefix("<image>"), [image])
            call = parse(first, regions(row))
            record = {
                "id": row["id"],
                "first": first,
                "tool": call,
                "seconds": time.perf_counter() - start,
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
        generate = loader(a.planner, adapter, a.image_tokens, a.max_new_tokens)
        with cache.open("a") as dest:
            plans[group].extend(plan_rows(pending, a.data, generate, dest))
        del generate
        gc.collect()
        if loader is load_generator:
            import torch

            torch.cuda.empty_cache()

    start = min(map(len, results.values()))
    if start < len(rows):
        print(f"[READ ] {a.reader} | {len(rows) - start} remaining", flush=True)
        reader = loader(a.reader, None, a.image_tokens, a.max_new_tokens)
        with ExitStack() as stack:
            files = {
                k: stack.enter_context((a.out / f"{k}.jsonl").open("a"))
                for k in results
            }
            for i in range(start, len(rows)):
                row = rows[i]
                with (
                    Image.open(a.data / row["images"][0]) as src,
                    src.convert("RGB") as image,
                ):
                    for key, dest in files.items():
                        if i < len(results[key]):
                            continue
                        if key == "direct":
                            result = read_row(row, image, reader)
                        else:
                            plan = plans[key][i]
                            result = read_row(
                                row,
                                image,
                                reader,
                                (plan["first"], plan["tool"], plan["seconds"]),
                                results["direct"][i],
                            )
                        results[key].append(result)
                        print(
                            json.dumps(result, ensure_ascii=False),
                            file=dest,
                            flush=True,
                        )
                if (i + 1) % 25 == 0 or i + 1 == len(rows):
                    print(f"[READ ] {i + 1}/{len(rows)}", flush=True)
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

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--planner", default="models/Qwen3-VL-4B-Instruct")
    cli.add_argument("--reader", default="models/Qwen3-VL-8B-Instruct")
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
    cli.add_argument("--system", choices=[""], default="", help="No system prompt")
    cli.add_argument(
        "--resume",
        action="store_true",
        help="Continue interrupted planning and reading",
    )
    evaluate(cli.parse_args())


if __name__ == "__main__":
    main()
