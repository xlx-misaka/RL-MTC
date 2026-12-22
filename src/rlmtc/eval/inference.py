"""Shared Qwen3-VL inference loader with PyTorch 2.9.x Conv3d speedup."""

from __future__ import annotations

import time
import types
from pathlib import Path
from typing import Any, cast

from rlmtc.config import DEFAULT_EVAL_BATCH_SIZE
from rlmtc.train.checkpoint import (
    adapter_profile,
    merge_adapter,
    merged_ready,
    model_identity,
    sft_weights,
)


def resolve_base_and_sft(
    model_path: str | Path,
    adapter: str | Path | None,
) -> tuple[str, str | None]:
    """Locate the verified merged SFT base (or SFT adapter fallback) for a GRPO checkpoint."""
    if not adapter:
        return str(model_path), None
    profile = adapter_profile(adapter)
    if not profile.get("sft_merged"):
        return str(model_path), None
    expected = {key: profile[key] for key in ("base_model", "sft_identity")}
    root = Path(adapter).parent.parent
    for merged in (root / "sft/merged", Path(profile["sft_merged"]), Path(model_path)):
        if merged_ready(merged, expected):
            return str(merged), None
    source = Path(profile["sft_checkpoint"])
    for sft_dir in (root / "sft" / source.name, source):
        if (
            not (sft_dir / "adapter_config.json").is_file()
            or not (sft_dir / "adapter_model.safetensors").is_file()
        ):
            continue
        if sft_weights(sft_dir) != profile["sft_identity"]:
            continue
        if model_identity(Path(model_path))["sha256"] != profile["base_model"]["sha256"]:
            raise ValueError("Wrong base model for SFT adapter")
        return str(model_path), str(sft_dir)
    raise ValueError(
        f"GRPO adapter {adapter} requires verified SFT merged weights or {source}."
    )


def patch_vision_conv3d(model: Any) -> int:
    """Replace patch-embed Conv3d with an equivalent linear projection.

    PyTorch 2.9.x hits a severe cuDNN Conv3d slowdown when Qwen3-VL passes
    thousands of patches as the batch dimension. ms-swift applies the same
    workaround during training; standalone evaluation does not import swift.
    """
    import torch.nn as nn
    import torch.nn.functional as F

    patched = 0
    for module in model.modules():
        if not isinstance(module, nn.Conv3d):
            continue
        if (
            module.stride != module.kernel_size
            or any(pad != 0 for pad in module.padding)
            or any(dil != 1 for dil in module.dilation)
            or module.groups != 1
        ):
            continue
        if hasattr(module, "_orig_conv3d_forward"):
            continue
        module_any = cast(Any, module)
        orig_forward = module.forward
        module_any._orig_conv3d_forward = orig_forward

        def _linear_forward(self, x, _orig=orig_forward):
            if tuple(x.shape[2:]) == self.kernel_size:
                out = F.linear(
                    x.reshape(x.shape[0], -1),
                    self.weight.reshape(self.out_channels, -1),
                    self.bias,
                )
                return out.view(x.shape[0], self.out_channels, 1, 1, 1)
            return _orig(x)

        module_any.forward = types.MethodType(_linear_forward, module)
        patched += 1
    return patched


def load_generator(
    model_path: str | Path,
    adapter: str | Path | None,
    image_tokens: int,
    max_new_tokens: int,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
):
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

    print(
        f"[DEVICE] {torch.cuda.get_device_name()} | threads={torch.get_num_threads()} "
        f"| dtype={model.dtype} | attention={getattr(model.config, '_attn_implementation', 'unknown')} "
        f"| conv3d_patched={patched}",
        flush=True,
    )

    @torch.inference_mode()
    def generate_batch(
        messages_list: list[list[dict[str, Any]]],
        images_list: list[list[Any]],
    ) -> list[str]:
        start = time.perf_counter()
        texts = [
            processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            for messages in messages_list
        ]
        images = images_list[0] if len(texts) == 1 else images_list
        inputs = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=len(texts) > 1,
        )
        prepared = time.perf_counter()
        inputs = inputs.to("cuda")
        torch.cuda.synchronize()
        ready = time.perf_counter()
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        prompt_len = inputs.input_ids.shape[1]
        tokens = outputs[:, prompt_len:].cpu()
        elapsed = time.perf_counter() - ready
        print(
            f"[DECODE] batch={len(texts)} prompt_width={prompt_len} "
            f"generated_width={tokens.shape[1]} prep={prepared - start:.3f}s "
            f"transfer={ready - prepared:.3f}s generate={elapsed:.3f}s",
            flush=True,
        )
        return [
            text.strip()
            for text in processor.batch_decode(tokens, skip_special_tokens=True)
        ]

    return generate_batch


def build_user_message(text: str, image_count: int = 1) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "image"} for _ in range(image_count)]
        + [{"type": "text", "text": text}],
    }
