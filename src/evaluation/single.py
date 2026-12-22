"""Deterministic paired evaluation with optional batching and resume."""

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.weights import PLANNER
from src.train.checkpoint import adapter_profile, merge_adapter, merged_ready, model_identity, sft_weights
from src.evaluation.state import completed, prepare
from src.train.vtool import apply_edit, edited_prompt, parse, prompt, regions, reward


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
    return summary


def resolve_base_and_sft(model_path, adapter):
    """Locate the merged SFT base (or SFT adapter fallback) for a GRPO checkpoint."""
    if not adapter:
        return model_path, None
    profile = adapter_profile(adapter)
    if not profile.get("sft_merged"):
        return model_path, None  # Legacy adapters include their SFT updates.
    expected = {key: profile[key] for key in ("base_model", "sft_identity")}
    root = Path(adapter).parent.parent
    for merged in (root / "sft/merged", Path(profile["sft_merged"]), Path(model_path)):
        if merged_ready(merged, expected):
            return str(merged), None
    # A copied run can have different local paths. Never attach a delta to an
    # unrelated base just because a directory with the right name exists.
    source = Path(profile["sft_checkpoint"])
    for sft in (root / "sft" / source.name, source):
        if not (sft / "adapter_config.json").is_file() or not (sft / "adapter_model.safetensors").is_file():
            continue
        if sft_weights(sft) != profile["sft_identity"]:
            continue
        if model_identity(Path(model_path))["sha256"] != profile["base_model"]["sha256"]:
            raise ValueError("Wrong base model for SFT adapter")
        return model_path, str(sft)
    raise ValueError(f"GRPO adapter {adapter} requires verified SFT merged weights or {source}.")


def patch_vision_conv3d(model):
    """Replace patch-embed Conv3d with an equivalent linear projection.

    PyTorch 2.9.x hits a severe cuDNN Conv3d slowdown when Qwen3-VL passes
    thousands of patches as the batch dimension. ms-swift applies the same
    workaround during training; standalone evaluation does not import swift.
    """
    import types
    import torch.nn as nn
    import torch.nn.functional as F

    patched = 0
    for module in model.modules():
        if not isinstance(module, nn.Conv3d):
            continue
        if (
            module.stride != module.kernel_size
            or any(p != 0 for p in module.padding)
            or any(d != 1 for d in module.dilation)
            or module.groups != 1
        ):
            continue
        if hasattr(module, "_orig_conv3d_forward"):
            continue
        orig_forward = module.forward
        module._orig_conv3d_forward = orig_forward

        def _linear_forward(self, x, _orig=orig_forward):
            if tuple(x.shape[2:]) == self.kernel_size:
                y = F.linear(
                    x.reshape(x.shape[0], -1),
                    self.weight.reshape(self.out_channels, -1),
                    self.bias,
                )
                return y.view(x.shape[0], self.out_channels, 1, 1, 1)
            return _orig(x)

        module.forward = types.MethodType(_linear_forward, module)
        patched += 1
    return patched


def load_generator(model_path, adapter, image_tokens, max_new_tokens, batch_size=1):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    base_path, sft_adapter = resolve_base_and_sft(model_path, adapter)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_path, dtype=torch.bfloat16, device_map={"": 0}
    )
    if sft_adapter:
        model = merge_adapter(model, sft_adapter)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    patched = patch_vision_conv3d(model)
    processor = AutoProcessor.from_pretrained(base_path)
    processor.image_processor.size["longest_edge"] = image_tokens * 32**2
    if batch_size > 1:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    print(f"[DEVICE] {torch.cuda.get_device_name()} | threads={torch.get_num_threads()} "
          f"| dtype={model.dtype} | attention={model.config._attn_implementation} "
          f"| conv3d_patched={patched}", flush=True)

    @torch.inference_mode()
    def generate_batch(messages_list, images_list):
        start = time.perf_counter()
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
        )
        prepared = time.perf_counter()
        x = x.to("cuda")
        torch.cuda.synchronize()
        ready = time.perf_counter()
        y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        prompt_len = x.input_ids.shape[1]
        tokens = y[:, prompt_len:].cpu()
        elapsed = time.perf_counter() - ready
        print(f"[DECODE] batch={len(texts)} prompt_width={prompt_len} generated_width={tokens.shape[1]} "
              f"prep={prepared-start:.3f}s transfer={ready-prepared:.3f}s generate={elapsed:.3f}s",
              flush=True)
        return [s.strip() for s in processor.batch_decode(tokens, skip_special_tokens=True)]

    return generate_batch


def user(text, count=1):
    return {
        "role": "user",
        "content": [{"type": "image"} for _ in range(count)]
        + [{"type": "text", "text": text}],
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default=PLANNER)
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
    cli.add_argument("--stop-after", type=int, default=0)
    a = cli.parse_args()
    # This is a work limit, not part of the prediction identity. Keep old manifests valid.
    stop_after = vars(a).pop("stop_after")

    if a.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    rows = prepare(a, a.out.with_suffix(a.out.suffix + ".config.json"))
    results = completed(a.out, rows)
    if stop_after < 0 or (0 < stop_after < len(rows) and stop_after % a.batch_size):
        raise ValueError("--stop-after must end on a batch boundary")
    rows = rows[:stop_after or None]
    results = results[:len(rows)]
    pending = rows[len(results) :]
    print(f"[CACHE] {a.out.name} saved={len(results)} pending={len(pending)}", flush=True)
    if not pending:
        _print_summary(results)
        return

    generate_batch = load_generator(
        a.model, a.adapter, a.image_tokens, a.max_new_tokens, a.batch_size
    )
    started = time.perf_counter()
    mode = "a" if a.resume else "x"
    with a.out.open(mode, encoding="utf-8") as dest:
        for start_idx in range(0, len(pending), a.batch_size):
            batch = pending[start_idx : start_idx + a.batch_size]
            batch_start = time.perf_counter()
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
                first_end = time.perf_counter()
                t1_per_item = (first_end - t0) / len(batch)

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

                edit_end = time.perf_counter()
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
                elapsed = time.perf_counter() - started
                eta = elapsed * (len(rows) - len(results)) / (start_idx + len(batch))
                print(
                    f"[EVAL ] {len(results)}/{len(rows)} {a.out.stem} | read={t0-batch_start:.2f}s "
                    f"first={first_end-t0:.2f}s edit={edit_end-first_end:.2f}s "
                    f"second={t2_per_item*len(followup_indices):.2f}s | model ETA={eta/60:.1f}min",
                    flush=True,
                )
            finally:
                for im in images:
                    im.close()
                for im in edited_images:
                    im.close()

    _print_summary(results)


if __name__ == "__main__":
    main()
