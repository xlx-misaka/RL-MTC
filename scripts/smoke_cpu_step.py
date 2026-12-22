"""Verify PEFT/backprop on a tiny random Qwen3-VL with two scripted trajectories."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rlmtc.config import PLANNER
from rlmtc.eval.inference import build_user_message
from rlmtc.tools.visual import apply_edit, edited_prompt, reward


def main() -> None:
    base = os.getenv("MODEL", PLANNER)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    cfg = AutoConfig.from_pretrained(base, local_files_only=True)
    cfg.text_config.update(
        {
            "hidden_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 2,
            "intermediate_size": 96,
            "head_dim": 32,
            "rope_scaling": {
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [6, 5, 5],
            },
        }
    )
    cfg.vision_config.update(
        {
            "hidden_size": 64,
            "depth": 2,
            "intermediate_size": 96,
            "num_heads": 2,
            "out_hidden_size": 64,
            "deepstack_visual_indexes": [0],
        }
    )
    model = Qwen3VLForConditionalGeneration(cfg).float()
    model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=r"model.language_model.layers.\d+.(self_attn|mlp).(q|k|v|o|up|gate|down)_proj",
        ),
    )
    params = [param for param in model.parameters() if param.requires_grad]
    before = [param.detach().clone() for param in params]
    assert all(
        "lora_" in key and "visual" not in key
        for key, param in model.named_parameters()
        if param.requires_grad
    )
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    data_dir = Path("data/vtool")
    row = json.loads((data_dir / "grpo.jsonl").read_text(encoding="utf-8").splitlines()[0])
    with Image.open(data_dir / row["images"][0]) as source:
        image = source.convert("RGB")
    boxes = json.loads(row["region_map"])
    action = {"tool": "box", "ids": [next(iter(boxes))]}
    edited = apply_edit(image, boxes, action)
    for img in (image, edited):
        img.thumbnail((224, 224))

    messages = [
        build_user_message(row["messages"][0]["content"].removeprefix("<image>")),
        {"role": "assistant", "content": json.dumps(action)},
        build_user_message(edited_prompt(action, boxes)),
    ]
    question = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[question], images=[image, edited], return_tensors="pt")
    replies = [f"<answer>{row['solution']}</answer>", "<answer>unrelated</answer>"]
    scores = torch.tensor([reward(text, row["solution"]) for text in replies])
    assert scores.tolist() == [1, 0]
    advantage = (scores - scores.mean()) / scores.std(unbiased=False)
    for reply, adv in zip(replies, advantage, strict=True):
        ids = processor.tokenizer(
            reply, add_special_tokens=False, return_tensors="pt"
        ).input_ids
        tokens = torch.cat((inputs.input_ids, ids), dim=1)
        logits = model(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            pixel_values=inputs.pixel_values,
            image_grid_thw=inputs.image_grid_thw,
            use_cache=False,
            logits_to_keep=ids.shape[1] + 1,
        ).logits[:, :-1]
        log_probs = logits.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
        ratio = (log_probs - log_probs.detach()).exp()
        loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean() / 2
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    optimizer.step()
    changed = sum(not torch.equal(prev, curr) for prev, curr in zip(before, params, strict=True))
    assert norm > 0 and changed > 0
    print(
        f"Tiny CPU only: two images, rewards {scores.tolist()}, "
        f"grad norm {norm:.5f}, {changed} LoRA tensors updated"
    )


if __name__ == "__main__":
    main()
