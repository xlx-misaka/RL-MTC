"""Deterministic paired evaluation with optional batching and resume."""

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

try:
    from train.vtool import apply_edit, edited_prompt, parse, prompt, regions, reward
except ImportError:
    from vtool import apply_edit, edited_prompt, parse, prompt, regions, reward


def _load_completed(path):
    rows = []
    done_ids = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in done_ids:
            raise ValueError(f"duplicate id in existing output: {row['id']}")
        done_ids.add(row["id"])
        rows.append(row)
    return rows, done_ids


def _print_summary(results):
    if not results:
        print({"n": 0})
        return
    summary = {
        "n": len(results),
        "accuracy": statistics.mean(r["correct"] for r in results),
        "tool_rate": statistics.mean(bool(r["tool"]) for r in results),
        "seconds": statistics.mean(r["seconds"] for r in results),
    }
    by_source = defaultdict(list)
    for r in results:
        by_source[r["source"]].append(r["correct"])
    if len(by_source) > 1:
        summary["per_source_accuracy"] = {
            src: statistics.mean(vals) for src, vals in sorted(by_source.items())
        }
    print(summary)


def load_generator(model_path, adapter, image_tokens, max_new_tokens, batch_size=1):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": 0}
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path)
    profile = Path(adapter).parent / "profile.json" if adapter else None
    tokens = image_tokens
    if tokens is None and profile and profile.exists():
        tokens = json.loads(profile.read_text()).get("image_tokens")
    processor.image_processor.size["longest_edge"] = (tokens or 1152) * 32**2
    if batch_size > 1:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    @torch.inference_mode()
    def generate_batch(messages_list, images_list):
        texts = [
            processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            for messages in messages_list
        ]
        images = images_list[0] if len(texts) == 1 else images_list
        x = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=len(texts) > 1,
        ).to("cuda")
        y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
        prompt_len = x.input_ids.shape[1]
        return [
            processor.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            for seq in y
        ]

    return generate_batch


def user(text, count=1):
    return {
        "role": "user",
        "content": [{"type": "image"} for _ in range(count)]
        + [{"type": "text", "text": text}],
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default="models/Qwen3-VL-8B-Instruct")
    cli.add_argument("--adapter")
    cli.add_argument("--system", choices=[""], default="", help="No system prompt")
    cli.add_argument("--data", type=Path, default=Path("data/vtool"))
    cli.add_argument("--split", default="chart_val")
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--direct", action="store_true")
    cli.add_argument(
        "--image-tokens",
        "--image-max-tokens",
        dest="image_tokens",
        type=int,
        default=os.getenv("IMAGE_MAX_TOKEN_NUM"),
    )
    cli.add_argument("--max-new-tokens", type=int, default=512)
    cli.add_argument("--batch-size", type=int, default=1)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()

    if a.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if a.image_tokens is not None and a.image_tokens < 1:
        raise ValueError("--image-tokens must be >= 1")
    if a.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    resuming = a.resume and a.out.exists()
    if resuming:
        results, done_ids = _load_completed(a.out)
    else:
        results, done_ids = [], set()

    pending = []
    with (a.data / (a.split + ".jsonl")).open() as src:
        for i, line in enumerate(src):
            if a.limit and i >= a.limit:
                break
            r = json.loads(line)
            if r["id"] not in done_ids:
                pending.append(r)

    if not pending:
        _print_summary(results)
        return

    generate_batch = load_generator(
        a.model, a.adapter, a.image_tokens, a.max_new_tokens, a.batch_size
    )
    mode = "a" if resuming else "x"
    with a.out.open(mode) as dest:
        for start_idx in range(0, len(pending), a.batch_size):
            batch = pending[start_idx : start_idx + a.batch_size]
            images = []
            edited_images = []
            try:
                for r in batch:
                    with Image.open(a.data / r["images"][0]) as image:
                        images.append(image.convert("RGB"))
                messages_list = [
                    [user(prompt(r, not a.direct).removeprefix("<image>"))]
                    for r in batch
                ]
                t0 = time.perf_counter()
                firsts = generate_batch(messages_list, [[im] for im in images])
                t1_per_item = (time.perf_counter() - t0) / len(batch)

                finals = list(firsts)
                calls = []
                followup_indices = []
                followup_messages = []
                followup_images = []
                for idx, (r, im, first) in enumerate(zip(batch, images, firsts)):
                    boxes = regions(r)
                    call = None if a.direct else parse(first, boxes)
                    calls.append(call)
                    if call is not None:
                        edited = apply_edit(im, boxes, call)
                        edited_images.append(edited)
                        msgs = messages_list[idx] + [
                            {"role": "assistant", "content": first},
                            user(edited_prompt(call, boxes)),
                        ]
                        followup_indices.append(idx)
                        followup_messages.append(msgs)
                        followup_images.append([im, edited])

                t2_per_item = 0.0
                if followup_indices:
                    t2_start = time.perf_counter()
                    followup_outputs = generate_batch(
                        followup_messages, followup_images
                    )
                    t2_per_item = (time.perf_counter() - t2_start) / len(
                        followup_indices
                    )
                    for idx, final in zip(followup_indices, followup_outputs):
                        finals[idx] = final

                for r, first, final, call in zip(batch, firsts, finals, calls):
                    elapsed = t1_per_item + (t2_per_item if call is not None else 0.0)
                    row = {
                        "id": r["id"],
                        "image": r["images"][0],
                        "source": r["source"],
                        "first": first,
                        "final": final,
                        "tool": call,
                        "solution": r["solution"],
                        "correct": reward(final, r["solution"]),
                        "seconds": elapsed,
                    }
                    results.append(row)
                    print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
            finally:
                for im in images:
                    im.close()
                for im in edited_images:
                    im.close()

    _print_summary(results)


if __name__ == "__main__":
    main()
