"""Run single-GPU Qwen3-VL-4B SFT followed by GRPO."""

import argparse
import json
import math
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from train import PLANNER, check_planner_path
from train.checkpoint import (
    fingerprint,
    model_identity,
    record_settings,
    validate_resume,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "train/profiles.json").read_text(encoding="utf-8"))


def gpu_ids(value):
    ids = [item.strip() for item in value.split(",")]
    if (
        len(ids) != 1
        or len(set(ids)) != len(ids)
        or not all(
            (i.isascii() and i.isdecimal() and str(int(i)) == i)
            or i.startswith(("GPU-", "MIG-"))
            for i in ids
        )
    ):
        raise ValueError("Select one GPU, e.g. --gpus 0")
    return ids


def detect(ids):
    import torch

    if torch.cuda.device_count() != len(ids):
        raise ValueError(
            "Selected GPUs unavailable. Check CUDA_VISIBLE_DEVICES and the CUDA driver."
        )
    sizes = []
    for index, gpu in enumerate(ids):
        with torch.cuda.device(index):
            device = torch.cuda.get_device_properties(index)
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(f"GPU {gpu} needs native BF16 support")
            sizes.append(device.total_memory / 2**30)
            print(f"[GPU  ] {gpu} | {device.name} | {sizes[-1]:.1f} GiB | BF16")
    return min(sizes)


def tier_for(size):
    # Allow for reserved memory on nominal 40/48 GB cards.
    for tier in sorted(CONFIG["hardware"], key=int, reverse=True):
        if size >= int(tier) * 0.94:
            return tier
    raise ValueError("No BF16 training preset below the 40 GB class")


def plan(stage, tier, model, run, phase, examples=1000):
    model = Path(model).resolve()
    check_planner_path(model)
    cfg = model / "config.json"
    if cfg.exists():
        data = json.loads(cfg.read_bytes())
        text = data.get("text_config", {})
        if data.get("model_type") != "qwen3_vl" or (
            text.get("hidden_size"),
            text.get("num_hidden_layers"),
        ) != (2560, 36):
            raise ValueError("Expected Qwen3-VL-4B-Instruct. 8B is inference-only.")
    split, steps, save = CONFIG["stages"][stage]
    args = dict(CONFIG["base"], **CONFIG[phase])
    if phase == "sft":
        steps = math.ceil(examples / args["gradient_accumulation_steps"])
        args["save_steps"] = math.ceil(steps / 2)
    else:
        args.update(max_steps=steps, save_steps=save)
    args.update(
        model=model,
        external_plugins=ROOT / "train/refocus_plugin.py",
        dataset=run / "prepared" / f"{phase}.jsonl",
        output_dir=run / phase,
    )
    tokens = int(os.getenv("IMAGE_MAX_TOKEN_NUM", CONFIG["hardware"][tier]))
    if not 1 <= tokens <= CONFIG["hardware"][tier]:
        raise ValueError(
            f"IMAGE_MAX_TOKEN_NUM must be in 1..{CONFIG['hardware'][tier]}"
        )
    meta: dict = {
        "profile": f"sft-grpo-1x{tier}",
        "phase": phase,
        "stage": stage,
        "split": split,
        "gpus": 1,
        "memory_tier": int(tier),
        "image_tokens": tokens,
        "steps": steps,
        "sft_examples": examples,
        "engine": "transformers",
    }
    record_settings(args, meta)
    return args, meta


def command(phase, args):
    return [
        "swift",
        "sft" if phase == "sft" else "rlhf",
        *[item for k, v in args.items() for item in ("--" + k, str(v))],
    ]


def adapter_identity(path, step):
    state = json.loads((path / "trainer_state.json").read_bytes())
    config = json.loads((path / "adapter_config.json").read_bytes())
    weights = path / "adapter_model.safetensors"
    if (
        state["global_step"] != step
        or state["max_steps"] != step
        or config.get("r") != CONFIG["base"]["lora_rank"]
        or config.get("lora_alpha") != CONFIG["base"]["lora_alpha"]
        or not weights.stat().st_size
    ):
        raise ValueError(f"Invalid SFT checkpoint: {path}")
    return {
        "weights": fingerprint(weights),
        "config": fingerprint(path / "adapter_config.json"),
    }


def launch(phase, args, meta, preview):
    cmd = command(phase, args)
    label = f"{meta['stage']}-{phase}"
    print(
        f"[{phase.upper():5}] {meta['profile']} | steps={meta['steps']} | accum={args['gradient_accumulation_steps']} | image tokens={meta['image_tokens']} | {args['output_dir']}",
        flush=True,
    )
    env = dict(
        os.environ,
        IMAGE_MAX_TOKEN_NUM=str(meta["image_tokens"]),
        RLMTC_PROFILE=json.dumps(meta),
        RLMTC_STAGE=label,
        RLMTC_MODEL=args["model"].name,
        RLMTC_RANK=str(args["lora_rank"]),
        RLMTC_ALPHA=str(args["lora_alpha"]),
    )
    env.pop("NPROC_PER_NODE", None)
    if preview:
        print(
            shlex.join(
                [
                    f"{k}={env[k]}"
                    for k in ("CUDA_VISIBLE_DEVICES", "IMAGE_MAX_TOKEN_NUM")
                ]
                + cmd
            )
        )
        return
    if env.get("SWANLAB_EXPERIMENT_NAME"):
        env["SWANLAB_EXPERIMENT_NAME"] += f"-{phase}"
    if "resume_from_checkpoint" not in args:
        for key in ("SWANLAB_RUN_ID", "SWANLAB_RUN_RESUME"):
            env.pop(key, None)
    subprocess.run(cmd, env=env, check=True)


def pipeline(stage, tier, model, run, data, resume=None, preview=False):
    split = CONFIG["stages"][stage][0]
    prepared = run / "prepared"
    examples = 32 if stage == "smoke" else 1000
    identity = {}
    phase = None
    step = 0
    profile = {}
    if resume:
        profile = json.loads((resume.parent / "profile.json").read_bytes())
        phase = profile.get("phase")
        if phase not in ("sft", "grpo"):
            raise ValueError(
                "Only checkpoints from this SFT + GRPO pipeline are supported"
            )
        state = json.loads((resume / "trainer_state.json").read_bytes())
        step = state["global_step"]
        if resume.name != f"checkpoint-{step}" or not 0 < step <= state["max_steps"]:
            raise ValueError(f"Invalid checkpoint step in {resume}")
        if phase == "grpo" and step == state["max_steps"]:
            raise ValueError(
                "GRPO already completed. Use train.validate to evaluate the run."
            )
        if preview:
            examples = profile["sft_examples"]
            # Command previews can check settings without reading the training data.
            identity = {
                k: v
                for k, v in profile.items()
                if k.endswith("_sha256") or k == "base_model"
            }
    if not preview:
        from train.demos import build
        from train.vtool import convert

        if not (model / "config.json").is_file():
            raise ValueError(f"Missing model config in {model}")
        index = model / "model.safetensors.index.json"
        shards = (
            set(json.loads(index.read_bytes())["weight_map"].values())
            if index.exists()
            else {"model.safetensors"}
        )
        if not shards or not all((model / s).is_file() for s in shards):
            raise ValueError("Missing model weights")
        plan(stage, tier, model, run, "sft")
        examples = build(data, prepared, stage == "smoke")
        convert(data, split, prepared / "grpo.jsonl")
        identity = {
            "base_model": model_identity(model),
            "data_sha256": fingerprint(data / f"{split}.jsonl"),
            "tools_sha256": fingerprint(ROOT / "train/vtool.py"),
            "demo_code_sha256": fingerprint(ROOT / "train/demos.py"),
            "demo_sha256": fingerprint(prepared / "manifest.jsonl"),
            "pool_sha256": fingerprint(data / "pilot_5000.jsonl"),
        }
    sft, sm = plan(stage, tier, model, run, "sft", examples)
    grpo, gm = plan(stage, tier, model, run, "grpo", examples)
    sm.update(identity)
    gm.update(identity, sft_training=sm["training"])
    parent = sft["output_dir"] / f"checkpoint-{sm['steps']}"
    if resume:
        if phase == "grpo":
            parent = Path(profile["sft_checkpoint"])
        else:
            validate_resume(resume, sm)
            if step == sm["steps"]:
                parent = resume
            else:
                sft["resume_from_checkpoint"] = resume
    if phase != "grpo" and parent != resume:
        launch("sft", sft, sm, preview)
    if not preview or phase == "grpo":
        validate_resume(parent, sm)
        gm.update(
            sft_checkpoint=str(parent),
            sft_identity=adapter_identity(parent, sm["steps"]),
        )
    if phase == "grpo":
        validate_resume(resume, gm)
        grpo["resume_from_checkpoint"] = resume
    else:
        grpo["adapters"] = parent
    if not preview:
        print(f"[SFT  ] verified | {parent}", flush=True)
    launch("grpo", grpo, gm, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", nargs="?", default="smoke", choices=CONFIG["stages"])
    parser.add_argument(
        "--gpus",
        default=os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
        help="One GPU ID",
    )
    parser.add_argument(
        "--memory", choices=["auto", *CONFIG["hardware"]], default="auto"
    )
    parser.add_argument("--model", default=os.getenv("MODEL", PLANNER), type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path, default=os.getenv("RESUME"))
    cli = parser.parse_args()
    try:
        ids = gpu_ids(cli.gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        available = "48" if cli.dry_run else tier_for(detect(ids))
        tier = available if cli.memory == "auto" else cli.memory
        if int(tier) > int(available):
            raise ValueError(f"GPU only supports the {available} GB profile")
        base = ROOT / "outputs" / cli.stage
        if cli.dry_run:
            run = base / "preview"
        else:
            base.mkdir(exist_ok=True, parents=True)
            run = Path(tempfile.mkdtemp(prefix=f"4b-1x{tier}-", dir=base)).resolve()
        print(
            f"[INIT ] 4B SFT → GRPO | {cli.stage} | SwanLab={os.getenv('SWANLAB_MODE', 'disabled')} | {run}",
            flush=True,
        )
        pipeline(
            cli.stage,
            tier,
            cli.model.resolve(),
            run,
            Path(os.getenv("DATA", "data/vtool")).resolve(),
            cli.resume.resolve() if cli.resume else None,
            cli.dry_run,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
