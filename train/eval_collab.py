"""Paired 8B direct / 4B base + 8B / 4B LoRA + 8B evaluation on one GPU."""

import argparse
import gc
import json
import os
import sys
import time
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.compare import compare
from train.eval import _print_summary, load_generator, user
from train.vtool import apply_edit, parse, prompt, reader_prompt, regions, reward


def predict(generate, text, images):
    return generate([[user(text, len(images))]], [images])[0]


def plan_rows(rows, data, generate):
    plans = {}
    for row in rows:
        with Image.open(data / row["images"][0]) as src, src.convert("RGB") as image:
            start = time.perf_counter()
            first = predict(generate, prompt(row).removeprefix("<image>"), [image])
            call = parse(first, regions(row))
            plans[row["id"]] = (first, call, time.perf_counter() - start)
    return plans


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
    with (a.data / f"{a.split}.jsonl").open() as src:
        rows = [json.loads(line) for line in islice(src, a.limit or None)]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty split or duplicate record IDs")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "config.json").write_text(
        json.dumps(vars(a), default=str, indent=2) + "\n"
    )
    plans = {}
    for group, adapter in [("base", None), ("rl", a.adapter)]:
        if group == "rl" and not adapter:
            continue
        print(f"[PLAN ] {group} | {len(rows)} questions", flush=True)
        generate = loader(a.planner, adapter, a.image_tokens, a.max_new_tokens)
        plans[group] = plan_rows(rows, a.data, generate)
        del generate
        gc.collect()
        if loader is load_generator:
            import torch

            torch.cuda.empty_cache()

    print(f"[READ ] {a.reader}", flush=True)
    reader = loader(a.reader, None, a.image_tokens, a.max_new_tokens)
    results = {key: [] for key in ("direct", *plans)}
    with ExitStack() as stack:
        files = {
            k: stack.enter_context((a.out / f"{k}.jsonl").open("x")) for k in results
        }
        for i, row in enumerate(rows, 1):
            with (
                Image.open(a.data / row["images"][0]) as src,
                src.convert("RGB") as image,
            ):
                direct = read_row(row, image, reader)
                for key, dest in files.items():
                    result = (
                        direct
                        if key == "direct"
                        else read_row(row, image, reader, plans[key][row["id"]], direct)
                    )
                    results[key].append(result)
                    print(json.dumps(result, ensure_ascii=False), file=dest, flush=True)
            if i % 25 == 0 or i == len(rows):
                print(f"[READ ] {i}/{len(rows)}", flush=True)
    for key, values in results.items():
        print(f"[{key}] ", end="")
        _print_summary(values)
    for before, after in [("direct", "base"), ("base", "rl"), ("direct", "rl")]:
        if after in results:
            print(f"[PAIR ] {before} -> {after}")
            compare(a.out / f"{before}.jsonl", a.out / f"{after}.jsonl")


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
    a = cli.parse_args()
    if a.adapter:
        profile = Path(a.adapter).parent / "profile.json"
        if a.image_tokens is None and profile.exists():
            a.image_tokens = json.loads(profile.read_text()).get("image_tokens")
    if a.image_tokens is None:
        a.image_tokens = 1152
    if a.limit < 0 or a.image_tokens < 1 or a.max_new_tokens < 1:
        cli.error("limit must be nonnegative and token budgets positive")
    evaluate(a)


if __name__ == "__main__":
    main()
