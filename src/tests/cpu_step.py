"""Verify PEFT/backprop on a tiny random Qwen3-VL with two scripted trajectories.
Not a benchmark or substitute for ms-swift SFT and GRPO on the actual checkpoint.
"""

import json
import os
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

from src.weights import PLANNER
from src.train.vtool import apply_edit, edited_prompt, reward

base = os.getenv("MODEL", PLANNER)


def main():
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
    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    assert all(
        "lora_" in k and "visual" not in k
        for k, p in model.named_parameters()
        if p.requires_grad
    )
    optim = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    data = Path("data/vtool")
    row = json.loads((data / "grpo.jsonl").read_text(encoding="utf-8").splitlines()[0])
    with Image.open(data / row["images"][0]) as src:
        im = src.convert("RGB")
    boxes = json.loads(row["region_map"])
    action = {"tool": "box", "ids": [next(iter(boxes))]}
    edited = apply_edit(im, boxes, action)
    for i in [im, edited]:
        i.thumbnail((224, 224))

    def user(text):
        return {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": text}],
        }

    msgs = [
        user(row["messages"][0]["content"].removeprefix("<image>")),
        {"role": "assistant", "content": json.dumps(action)},
        user(edited_prompt(action, boxes)),
    ]
    question = processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    x = processor(text=[question], images=[im, edited], return_tensors="pt")
    replies = ["<answer>" + row["solution"] + "</answer>", "<answer>unrelated</answer>"]
    scores = torch.tensor([reward(t, row["solution"]) for t in replies])
    assert scores.tolist() == [1, 0]
    advantage = (scores - scores.mean()) / scores.std(unbiased=False)
    for reply, adv in zip(replies, advantage):
        ids = processor.tokenizer(
            reply, add_special_tokens=False, return_tensors="pt"
        ).input_ids
        tokens = torch.cat((x.input_ids, ids), dim=1)
        logits = model(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            pixel_values=x.pixel_values,
            image_grid_thw=x.image_grid_thw,
            use_cache=False,
            logits_to_keep=ids.shape[1] + 1,
        ).logits[:, :-1]
        lp = logits.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
        ratio = (lp - lp.detach()).exp()
        loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean() / 2
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    optim.step()
    changed = sum(not torch.equal(a, b) for a, b in zip(before, params))
    assert norm > 0 and changed > 0
    print(
        f"Tiny CPU only: two images, rewards {scores.tolist()}, grad norm {norm:.5f}, {changed} LoRA tensors updated"
    )


if __name__ == "__main__":
    main()
