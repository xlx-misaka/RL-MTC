"""Deterministic paired evaluation. Use fresh process per model/setting."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from PIL import Image
from vtool import ANSWER, apply_edit, parse, prompt, regions, reward


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default="models/Qwen3-VL-8B-Instruct")
    cli.add_argument("--adapter")
    cli.add_argument("--data", type=Path, default=Path("data/vtool"))
    cli.add_argument("--split", default="chart_val")
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--direct", action="store_true")
    cli.add_argument(
        "--image-tokens", type=int, default=os.getenv("IMAGE_MAX_TOKEN_NUM")
    )
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(a.model)
    profile = Path(a.adapter).parent / "profile.json" if a.adapter else None
    tokens = a.image_tokens
    if tokens is None and profile and profile.exists():
        tokens = json.loads(profile.read_text()).get("image_tokens")
    processor.image_processor.size["longest_edge"] = (tokens or 1152) * 32**2

    @torch.inference_mode()
    def generate(messages, images):
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        x = processor(text=[text], images=images, return_tensors="pt").to("cuda")
        y = model.generate(**x, max_new_tokens=256, do_sample=False)
        return processor.decode(
            y[0, x.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()

    def user(text):
        return {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": text}],
        }

    results = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with (a.data / (a.split + ".jsonl")).open() as src, a.out.open("x") as dest:
        for i, line in enumerate(src):
            if a.limit and i >= a.limit:
                break
            r = json.loads(line)
            with Image.open(a.data / r["images"][0]) as image:
                im = image.convert("RGB")
            messages = [user(prompt(r, not a.direct).removeprefix("<image>"))]
            start = time.perf_counter()
            first = final = generate(messages, [im])
            boxes = regions(r)
            call = None if a.direct else parse(first, boxes)
            if call:
                messages.extend(
                    [
                        {"role": "assistant", "content": first},
                        user("Edited view. " + ANSWER),
                    ]
                )
                final = generate(messages, [im, apply_edit(im, boxes, call)])
            row = {
                "id": r["id"],
                "image": r["images"][0],
                "source": r["source"],
                "first": first,
                "final": final,
                "tool": call,
                "solution": r["solution"],
                "correct": reward(final, r["solution"]),
                "seconds": time.perf_counter() - start,
            }
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
    print(
        {
            "n": len(results),
            "accuracy": statistics.mean(r["correct"] for r in results),
            "tool_rate": statistics.mean(bool(r["tool"]) for r in results),
            "seconds": statistics.mean(r["seconds"] for r in results),
        }
    )


if __name__ == "__main__":
    main()
