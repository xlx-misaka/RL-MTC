"""Resolve one single-node Swift job before starting any workers."""

import argparse
import hashlib
import json
import os
import shlex
from pathlib import Path

from train import PLANNER, check_planner_path
from train.checkpoint import model_identity, record_settings, validate_resume

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "train/profiles.json").read_text(encoding="utf-8"))


def gpu_ids(value):
    ids = [item.strip() for item in value.split(",")]
    if (
        len(ids) not in (1, 2, 4, 8)
        or len(set(ids)) != len(ids)
        or not all(
            (i.isascii() and i.isdecimal() and str(int(i)) == i)
            or i.startswith(("GPU-", "MIG-"))
            for i in ids
        )
    ):
        raise ValueError("Select 1, 2, 4 or 8 distinct GPUs, e.g. --gpus 0,1")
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
    # Allow for reserved memory on nominal 40/48/80/96 GB cards.
    for tier in sorted(CONFIG["hardware"], key=int, reverse=True):
        if size >= int(tier) * 0.94:
            return tier
    raise ValueError("No BF16 training preset below the 40 GB class")


def plan(stage, strategy, tier, count, engine, env):
    hardware = CONFIG["hardware"][tier]
    policy = CONFIG["strategies"][strategy]
    split, steps, save = CONFIG["stages"][stage]
    backend = hardware["engine"] if engine == "auto" else engine
    fast = backend == "vllm"
    if fast and "memory" not in hardware:
        raise ValueError("Use transformers on 40/48 GB profiles")
    if not fast and ("SEQS" in env or "VLLM_MEM" in env):
        raise ValueError("Unset SEQS and VLLM_MEM for transformers")
    generations = policy["num_generations"]
    batch = 8 * generations
    micro = count * int(CONFIG["base"]["per_device_train_batch_size"])
    default_gen = max(micro, generations, 8 if fast else 0)
    gen = int(env.get("GEN_BATCH", default_gen))
    tokens = int(env.get("IMAGE_MAX_TOKEN_NUM", hardware["image_tokens"]))
    if gen <= 0 or gen % generations or gen % micro or batch % gen:
        raise ValueError(
            f"GEN_BATCH must be a positive multiple of {generations} and {micro}, dividing {batch}"
        )
    if not 1 <= tokens <= 1152:
        raise ValueError(
            "IMAGE_MAX_TOKEN_NUM must be in 1..1152 for the two-image preset"
        )
    name = f"{strategy}-{count}x{tier}-{backend}"
    model = Path(env.get("MODEL", ROOT / PLANNER)).resolve()
    check_planner_path(model)
    config = model / "config.json"
    if config.is_file():
        # Also catch the 8B reader copied into a custom directory.
        cfg = json.loads(config.read_bytes())
        if (
            cfg.get("model_type") == "qwen3_vl"
            and cfg.get("text_config", {}).get("hidden_size") == 4096
        ):
            raise ValueError("8B is inference-only. Check the planner directory.")
    name = f"{model.name}-{name}"
    args = dict(CONFIG["base"], **policy)
    args.update(
        model=model,
        external_plugins=ROOT / "train/refocus_plugin.py",
        dataset=ROOT / f"outputs/prepared/{split}.jsonl",
        output_dir=ROOT / "outputs" / stage / name,
        gradient_accumulation_steps=batch // micro,
        generation_batch_size=gen,
        max_steps=steps,
        save_steps=save,
        use_vllm=str(fast).lower(),
    )
    if fast:
        memory = float(env.get("VLLM_MEM", hardware["memory"]))
        seqs = int(env.get("SEQS", hardware["sequences"]))
        if not 0 < memory < 1 or seqs < 1:
            raise ValueError("Require 0 < VLLM_MEM < 1 and SEQS >= 1")
        args.update(
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=memory,
            vllm_max_model_len=args["max_length"],
            vllm_max_num_seqs=seqs,
            vllm_limit_mm_per_prompt='{"image":2,"video":0}',
        )
    if env.get("RESUME"):
        args["resume_from_checkpoint"] = Path(env["RESUME"]).resolve()
    meta = {
        "profile": name,
        "strategy": strategy,
        "gpus": count,
        "memory_tier": int(tier),
        "engine": backend,
        "image_tokens": tokens,
        "trajectories_per_step": batch,
        "num_generations": generations,
        "gradient_accumulation_steps": args["gradient_accumulation_steps"],
        "loss_type": policy["loss_type"],
        "scale_rewards": policy.get("scale_rewards", "group"),
        "generation_batch_size": gen,
        "lora_rank": policy["lora_rank"],
        "lora_alpha": policy["lora_alpha"],
        "stage": stage,
        "split": split,
    }
    record_settings(args, meta)
    return args, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="smoke", choices=CONFIG["stages"])
    parser.add_argument(
        "--gpus",
        default=os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
        help="GPU IDs, e.g. 0,1 (default: first visible GPU)",
    )
    parser.add_argument(
        "--memory",
        choices=["auto", *CONFIG["hardware"]],
        help="per GPU, GB (default: up to 48 for one GPU, auto for multiple)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL", PLANNER),
        help="Local Qwen3-VL-4B planner directory (overrides MODEL)",
    )
    parser.add_argument("--strategy", default="grpo", choices=CONFIG["strategies"])
    parser.add_argument(
        "--engine", default="auto", choices=["auto", "vllm", "transformers"]
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="preview without CUDA or training"
    )
    parser.add_argument(
        "--allow-legacy-resume",
        action="store_true",
        help="Allow missing legacy profile fields after manual verification",
    )
    cli = parser.parse_args()
    try:
        ids = gpu_ids(cli.gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
        tier = cli.memory or ("48" if len(ids) == 1 else "auto")
        if cli.dry_run:
            if tier == "auto":
                parser.error("Specify --memory for a hardware-free preview")
        else:
            available = tier_for(detect(ids))
            if tier == "auto" or (cli.memory is None and int(available) < int(tier)):
                tier = available
            elif int(tier) > int(available):
                parser.error(f"Smallest GPU only supports the {available} GB profile")
        args, meta = plan(
            cli.stage,
            cli.strategy,
            tier,
            len(ids),
            cli.engine,
            {**os.environ, "MODEL": cli.model},
        )
    except ValueError as exc:
        parser.error(str(exc))
    data = Path(os.getenv("DATA", "data/vtool")).resolve()
    source = data / (meta["split"] + ".jsonl")
    if not source.is_file() and not cli.dry_run:
        parser.error(f"Missing training data: {source}")
    if source.is_file():
        meta["data_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        meta["tools_sha256"] = hashlib.sha256(
            (ROOT / "train/vtool.py").read_bytes()
        ).hexdigest()
        identity = meta["data_sha256"] + meta["tools_sha256"] + str(data)
        suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
        args["dataset"] = args["dataset"].with_stem(f"{meta['split']}-{suffix}")
    os.environ.update(
        NPROC_PER_NODE=str(len(ids)),
        IMAGE_MAX_TOKEN_NUM=str(meta["image_tokens"]),
        RLMTC_STAGE=cli.stage,
        RLMTC_MODEL=args["model"].name,
        RLMTC_RANK=str(args["lora_rank"]),
        RLMTC_ALPHA=str(args["lora_alpha"]),
    )
    print("=" * 72)
    print(f"  RL-MTC  /  ReFocus LoRA  /  {cli.stage}  /  {meta['profile']}")
    print("=" * 72)
    print(
        f"[INIT ] {args['model'].name} | steps={args['max_steps']} | save={args['save_steps']} | W&B={os.getenv('WANDB_MODE', 'disabled')}"
    )
    print(
        f"[BATCH] GPUs={cli.gpus} | accum={args['gradient_accumulation_steps']} | trajectories={meta['trajectories_per_step']} | samples/question={args['num_generations']}"
    )
    print(
        f"[GEN  ] {meta['engine']} | batch={args['generation_batch_size']} | image tokens={meta['image_tokens']}"
    )
    command = ["swift", "rlhf"]
    for key, value in args.items():
        command.extend(["--" + key, str(value)])
    if cli.dry_run:
        print(
            shlex.join(
                [
                    f"{k}={os.environ[k]}"
                    for k in (
                        "CUDA_VISIBLE_DEVICES",
                        "NPROC_PER_NODE",
                        "IMAGE_MAX_TOKEN_NUM",
                    )
                ]
                + command
            )
        )
        return
    model = args["model"]
    index = model / "model.safetensors.index.json"
    if not (model / "config.json").is_file():
        parser.error(f"Missing model config in {model}")
    if not (model / "model.safetensors").is_file() and (
        not index.is_file()
        or any(
            not (model / s).is_file()
            for s in set(json.loads(index.read_bytes())["weight_map"].values())
        )
    ):
        parser.error(
            f"Missing model index or shards in {model}. See README for model setup."
        )
    print("[CHECK] Verifying base model identity", flush=True)
    meta["base_model"] = model_identity(model)
    os.environ["RLMTC_PROFILE"] = json.dumps(meta)
    if "resume_from_checkpoint" in args:
        try:
            validate_resume(
                args["resume_from_checkpoint"], meta, cli.allow_legacy_resume
            )
        except ValueError as exc:
            parser.error(str(exc))
    from train.vtool import convert

    dest = args["dataset"]
    temporary = dest.with_suffix(f".{os.getpid()}.tmp")
    try:
        convert(data, meta["split"], temporary)
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
