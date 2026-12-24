"""Paired 8B direct / 4B LoRA + 8B collaborative evaluation on one GPU."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from PIL import Image

from rlmtc.config import (
    COLLAB_EDIT_MODES,
    DEFAULT_COLLAB_BATCH_SIZE,
    DEFAULT_COLLAB_EDIT_MODE,
    DEFAULT_COLLAB_MAX_NEW_TOKENS,
    PLANNER,
    READER,
)
from rlmtc.eval.compare import compare
from rlmtc.eval.inference import build_user_message, load_generator
from rlmtc.eval.single import summarize_results
from rlmtc.eval.state import completed, prepare
from rlmtc.tools.visual import (
    apply_crop_zoom,
    apply_edit,
    parse,
    prompt,
    reader_prompt,
    regions,
    reward,
)


def predict(generate: Any, text: str, images: list[Image.Image]) -> str:
    return generate([[build_user_message(text, len(images))]], [images])[0]


def _write_record(dest: Any, record: dict[str, Any]) -> None:
    print(json.dumps(record, ensure_ascii=False), file=dest, flush=True)


def _make_record(
    row: dict[str, Any],
    first: str,
    final: str,
    call: dict[str, Any] | None,
    seconds: float,
) -> dict[str, Any]:
    return {
        "id": row["id"],
        "image": row["images"][0],
        "source": row["source"],
        "first": first,
        "final": final,
        "tool": call,
        "correct": reward(final, row["solution"]),
        "solution": row["solution"],
        "seconds": seconds,
    }


def plan_rows(
    rows: list[dict[str, Any]],
    data_dir: Path,
    generate: Any,
    dest: Any,
    batch_size: int = DEFAULT_COLLAB_BATCH_SIZE,
):
    for start_idx in range(0, len(rows), batch_size):
        chunk = rows[start_idx : start_idx + batch_size]
        with ExitStack() as stack:
            images = [
                stack.enter_context(
                    stack.enter_context(Image.open(data_dir / row["images"][0])).convert("RGB")
                )
                for row in chunk
            ]
            messages_list = [
                [build_user_message(prompt(row).removeprefix("<image>"))]
                for row in chunk
            ]
            start = time.perf_counter()
            first_outputs = generate(messages_list, [[image] for image in images])
            elapsed = (time.perf_counter() - start) / len(chunk)
        for row, first in zip(chunk, first_outputs, strict=True):
            call = parse(first, regions(row))
            record = {"id": row["id"], "first": first, "tool": call, "seconds": elapsed}
            _write_record(dest, record)
            yield record


def read_row(
    row: dict[str, Any],
    image: Image.Image,
    generate: Any,
    plan: tuple[str, dict[str, Any] | None, float] | None = None,
    direct: dict[str, Any] | None = None,
    *,
    edit_mode: str = DEFAULT_COLLAB_EDIT_MODE,
) -> dict[str, Any]:
    if edit_mode not in COLLAB_EDIT_MODES:
        raise ValueError(f"Unsupported edit_mode: {edit_mode}")
    if plan is not None:
        first, call, elapsed = plan
    else:
        first, call, elapsed = None, None, 0.0
    start = time.perf_counter()
    if call:
        edit_fn = apply_crop_zoom if edit_mode == "zoom" else apply_edit
        with edit_fn(image, regions(row), call) as edited:
            final = predict(
                generate,
                reader_prompt(row, call, edit_mode=edit_mode),
                [image, edited],
            )
    elif direct is not None:
        return {**direct, "first": first, "seconds": elapsed + direct["seconds"]}
    else:
        final = predict(generate, reader_prompt(row, None), [image])
    return _make_record(
        row,
        first if first is not None else final,
        final,
        call,
        elapsed + (time.perf_counter() - start),
    )


def _run_direct_chunk(
    reader: Any,
    rows: list[dict[str, Any]],
    chunk_indices: list[int],
    images: list[Image.Image],
    results: dict[str, list[dict[str, Any]]],
    dest: Any,
) -> None:
    missing = [pos for pos, idx in enumerate(chunk_indices) if idx >= len(results["direct"])]
    if not missing:
        return
    start = time.perf_counter()
    outputs = reader(
        [[build_user_message(reader_prompt(rows[chunk_indices[pos]], None), 1)] for pos in missing],
        [[images[pos]] for pos in missing],
    )
    elapsed = (time.perf_counter() - start) / len(missing)
    for pos, final in zip(missing, outputs, strict=True):
        row = rows[chunk_indices[pos]]
        record = _make_record(row, final, final, None, elapsed)
        results["direct"].append(record)
        _write_record(dest, record)


def _run_group_chunk(
    reader: Any,
    key: str,
    rows: list[dict[str, Any]],
    plans: list[dict[str, Any]],
    chunk_indices: list[int],
    images: list[Image.Image],
    results: dict[str, list[dict[str, Any]]],
    dest: Any,
    *,
    include_edit: bool,
    edit_mode: str = DEFAULT_COLLAB_EDIT_MODE,
) -> None:
    result_key = key if include_edit else f"{key}_text"
    missing = [pos for pos, idx in enumerate(chunk_indices) if idx >= len(results[result_key])]
    if not missing:
        return
    pending: dict[int, dict[str, Any]] = {}
    items: list[tuple[int, dict[str, Any], dict[str, Any], Image.Image | None]] = []
    edit_fn = apply_crop_zoom if edit_mode == "zoom" else apply_edit
    with ExitStack() as edit_stack:
        for pos in missing:
            idx = chunk_indices[pos]
            row = rows[idx]
            plan = plans[idx]
            call = plan["tool"]
            if call:
                edited = (
                    edit_stack.enter_context(edit_fn(images[pos], regions(row), call))
                    if include_edit
                    else None
                )
                items.append((pos, row, plan, edited))
            else:
                direct = results["direct"][idx]
                pending[pos] = {
                    **direct,
                    "first": plan["first"],
                    "seconds": plan["seconds"] + direct["seconds"],
                }
        if items:
            start = time.perf_counter()
            messages = [
                [
                    build_user_message(
                        reader_prompt(
                            row,
                            plan["tool"],
                            include_edit=include_edit,
                            edit_mode=edit_mode,
                        ),
                        2 if include_edit else 1,
                    )
                ]
                for _, row, plan, _ in items
            ]
            img_batches = [
                [images[pos], edited] if include_edit else [images[pos]]
                for pos, _, _, edited in items
            ]
            outputs = reader(messages, img_batches)
            elapsed = (time.perf_counter() - start) / len(items)
            for (pos, row, plan, _), final in zip(items, outputs, strict=True):
                pending[pos] = _make_record(
                    row,
                    plan["first"],
                    final,
                    plan["tool"],
                    plan["seconds"] + elapsed,
                )
    for pos in missing:
        record = pending[pos]
        results[result_key].append(record)
        _write_record(dest, record)


def evaluate(args: Any, loader=load_generator) -> None:
    batch_size = getattr(args, "batch_size", DEFAULT_COLLAB_BATCH_SIZE)
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    edit_mode = getattr(args, "edit_mode", DEFAULT_COLLAB_EDIT_MODE)
    if edit_mode not in COLLAB_EDIT_MODES:
        raise ValueError(f"--edit-mode must be one of {COLLAB_EDIT_MODES}")

    def _load(model: str, adapter: str | None):
        if batch_size > 1:
            return loader(model, adapter, args.image_tokens, args.max_new_tokens, batch_size)
        return loader(model, adapter, args.image_tokens, args.max_new_tokens)

    rows = prepare(args, args.out / "config.json")
    text_ablation = bool(getattr(args, "text_ablation", False))
    groups: dict[str, str | None] = (
        {"rl": args.adapter} if args.adapter else {"base": None}
    )
    result_keys = ["direct", *groups] + (
        [f"{key}_text" for key in groups] if text_ablation else []
    )
    results = {key: completed(args.out / f"{key}.jsonl", rows) for key in result_keys}
    plans: dict[str, list[dict[str, Any]]] = {}

    for group, adapter in groups.items():
        needed = (group, f"{group}_text") if text_ablation else (group,)
        if all(len(results[key]) == len(rows) for key in needed):
            continue
        cache = args.out / f"{group}.plans.jsonl"
        plans[group] = completed(cache, rows)
        pending = rows[len(plans[group]) :]
        if not pending:
            continue
        print(f"[PLAN ] {group} | {len(pending)} remaining", flush=True)
        generate = _load(args.planner, adapter)
        with cache.open("a", encoding="utf-8") as dest:
            plans[group].extend(plan_rows(pending, args.data, generate, dest, batch_size))
        del generate
        gc.collect()
        if loader is load_generator:
            import torch

            torch.cuda.empty_cache()

    start_idx = min(map(len, results.values()))
    if start_idx < len(rows):
        print(f"[READ ] {args.reader} | {len(rows) - start_idx} remaining", flush=True)
        reader = _load(args.reader, None)
        with ExitStack() as stack:
            files = {
                key: stack.enter_context((args.out / f"{key}.jsonl").open("a", encoding="utf-8"))
                for key in results
            }
            for chunk_start in range(start_idx, len(rows), batch_size):
                chunk_indices = list(range(chunk_start, min(chunk_start + batch_size, len(rows))))
                with ExitStack() as img_stack:
                    images = [
                        img_stack.enter_context(
                            img_stack.enter_context(
                                Image.open(args.data / rows[idx]["images"][0])
                            ).convert("RGB")
                        )
                        for idx in chunk_indices
                    ]
                    _run_direct_chunk(reader, rows, chunk_indices, images, results, files["direct"])
                    for key in groups:
                        if len(results[key]) < len(rows):
                            _run_group_chunk(
                                reader, key, rows, plans[key], chunk_indices, images,
                                results, files[key], include_edit=True, edit_mode=edit_mode,
                            )
                        if text_ablation and len(results[f"{key}_text"]) < len(rows):
                            _run_group_chunk(
                                reader, key, rows, plans[key], chunk_indices, images,
                                results, files[f"{key}_text"], include_edit=False,
                                edit_mode=edit_mode,
                            )
                done = chunk_indices[-1] + 1
                if done // 25 > chunk_start // 25 or done == len(rows):
                    print(f"[READ ] {done}/{len(rows)}", flush=True)

    summary: dict[str, Any] = {}
    for key, values in results.items():
        print(f"[{key}] ", end="")
        summary[key] = summarize_results(values)
    pairs = [("direct", "base"), ("base", "rl"), ("direct", "rl")]
    if text_ablation:
        for key in groups:
            pairs.extend([("direct", f"{key}_text"), (f"{key}_text", key)])
    for before, after in pairs:
        if before in results and after in results:
            print(f"[PAIR ] {before} -> {after}")
            summary[f"{before}_to_{after}"] = compare(
                args.out / f"{before}.jsonl",
                args.out / f"{after}.jsonl",
            )
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", default=PLANNER)
    parser.add_argument("--reader", default=READER)
    parser.add_argument("--adapter", help="4B checkpoint; omit for baseline groups only")
    parser.add_argument("--split", default="chart_val")
    parser.add_argument("--data", type=Path, default=Path("data/vtool"))
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the full split")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--image-tokens", type=int, default=os.getenv("IMAGE_MAX_TOKEN_NUM"))
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_COLLAB_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_COLLAB_BATCH_SIZE)
    parser.add_argument(
        "--edit-mode",
        choices=COLLAB_EDIT_MODES,
        default=DEFAULT_COLLAB_EDIT_MODE,
        help="Image 2 construction: zoom (crop+2x upscale with context) or overlay",
    )
    parser.add_argument(
        "--text-ablation",
        action="store_true",
        help="Also evaluate focus labels without edited images",
    )
    parser.add_argument("--system", choices=[""], default="", help="No system prompt")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
