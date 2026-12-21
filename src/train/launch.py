"""Run single-GPU Qwen3-VL-4B SFT followed by GRPO."""

import argparse
import gc
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.weights import PLANNER, check_planner_path
from src.train.checkpoint import (
    fingerprint,
    latest_saved,
    model_identity,
    record_settings,
    validate_resume,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "src/train/profiles.json").read_text(encoding="utf-8"))


def gpu_id(value):
    gpu = value.strip()
    numeric = gpu.isascii() and gpu.isdecimal() and str(int(gpu)) == gpu
    if "," in gpu or not (numeric or gpu.startswith(("GPU-", "MIG-"))):
        raise ValueError("Select one GPU, e.g. --gpus 0")
    return gpu


def detect(gpu):
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError(
            "Selected GPU unavailable. Check CUDA_VISIBLE_DEVICES and the CUDA driver."
        )
    device = torch.cuda.get_device_properties(0)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(f"GPU {gpu} needs native BF16 support")
    size = device.total_memory / 2**30
    print(f"[GPU  ] {gpu} | {device.name} | {size:.1f} GiB | BF16")
    return size


def tier_for(size):
    # Allow for reserved memory on nominal 40/48 GB cards.
    for tier in sorted(CONFIG["hardware"], key=int, reverse=True):
        if size >= int(tier) * 0.94:
            return tier
    raise ValueError("No BF16 training preset below the 40 GB class")


def check_model(model, preview):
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
    if not preview:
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


def plan(stage, tier, model, run, phase, examples=1000):
    model = Path(model).resolve()
    check_planner_path(model)
    split, steps, save = CONFIG["stages"][stage]
    args = dict(CONFIG["base"], **CONFIG[phase])
    if phase == "sft":
        steps = math.ceil(examples / args["gradient_accumulation_steps"])
        args["save_steps"] = math.ceil(steps / 2)
    else:
        args.update(max_steps=steps, save_steps=save)
    args.update(
        model=model,
        external_plugins=ROOT / "src/train/refocus_plugin.py",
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


def experiment_name(run, stage, phase):
    custom = os.getenv("SWANLAB_EXPERIMENT_NAME", "").strip()
    if custom:
        return f"{custom}-{phase}"
    # Both legacy and dated directories end in the short attempt ID.
    return f"{stage}-4b-{phase}-{run.name.rsplit('-', 1)[-1]}"


def create_run(base, tier, job, resume):
    now = datetime.now(timezone(timedelta(hours=8)))
    label = os.getenv("SWANLAB_EXPERIMENT_NAME", "")
    tag = re.sub(r"[^\w-]+", "-", label)[:32].strip("-_")
    prefix = f"{now:%Y%m%d-%H%M}-4b-{tier}gb-"
    if tag:
        prefix += tag + "-"
    base.mkdir(exist_ok=True, parents=True)
    run = Path(tempfile.mkdtemp(prefix=prefix, dir=base)).resolve()
    info = {
        "started_at": now.isoformat(timespec="seconds"),
        "stage": base.name,
        "model": "4b",
        "memory_tier": int(tier),
        "job_id": job or None,
        "resume_from": str(resume) if resume else None,
        "experiment_names": {
            phase: experiment_name(run, base.name, phase) for phase in ("sft", "grpo")
        },
    }
    temp = run / "run.json.tmp"
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(run / "run.json")
    return run


def merge_sft(base_model, adapter, target, expected):
    target = Path(target)
    marker = target / ".merged.json"
    if marker.is_file() and (target / "config.json").is_file():
        try:
            if json.loads(marker.read_text(encoding="utf-8")) == expected:
                print(f"[MERGE] reusing | {target}", flush=True)
                return
        except (OSError, ValueError):
            pass
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print(f"[MERGE] {adapter} -> {target}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".merge-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="cpu"
        )
        merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
        merged.save_pretrained(tmp, safe_serialization=True)
        AutoProcessor.from_pretrained(base_model).save_pretrained(tmp)
        gen_cfg = Path(base_model) / "generation_config.json"
        if gen_cfg.is_file() and not (tmp / "generation_config.json").is_file():
            shutil.copy2(gen_cfg, tmp / "generation_config.json")
        (tmp / ".merged.json").write_text(
            json.dumps(expected, indent=2) + "\n", encoding="utf-8"
        )
        if target.exists():
            shutil.rmtree(target)
        tmp.replace(target)
        del merged, base
        gc.collect()
        if signal := os.getenv("RLMTC_COMMIT_FILE"):
            Path(signal).touch()
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def launch(phase, args, meta, preview):
    cmd = command(phase, args)
    print(
        f"[{phase.upper():5}] {meta['profile']} | steps={meta['steps']} | accum={args['gradient_accumulation_steps']} | image tokens={meta['image_tokens']} | {args['output_dir']}",
        flush=True,
    )
    env = dict(
        os.environ,
        IMAGE_MAX_TOKEN_NUM=str(meta["image_tokens"]),
        RLMTC_PROFILE=json.dumps(meta),
        RLMTC_MODEL=args["model"].name,
        RLMTC_RANK=str(args["lora_rank"]),
        RLMTC_ALPHA=str(args["lora_alpha"]),
    )
    env.pop("NPROC_PER_NODE", None)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
    env["SWANLAB_EXPERIMENT_NAME"] = experiment_name(
        args["output_dir"].parent, meta["stage"], phase
    )
    if "resume_from_checkpoint" not in args:
        for key in ("SWANLAB_RUN_ID", "SWANLAB_RUN_RESUME"):
            env.pop(key, None)
    subprocess.run(cmd, env=env, check=True)


def prepare_data(data, prepared, split, smoke):
    from src.train.demos import build
    from src.train.vtool import convert

    if smoke or os.getenv("RLMTC_STAGE_IMAGES") != "1":
        examples = build(data, prepared, smoke)
        convert(data, split, prepared / "grpo.jsonl")
        return examples

    # Modal Volume reads have high per-file latency. Stage only the training
    # images in parallel, then run the same validation and deterministic edits.
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rlmtc-") as tmp:
        local = Path(tmp).resolve()
        images = set()
        for name in sorted({split, "pilot_5000", "chart_val", "chart_test", "table_test"}):
            index = local / f"{name}.jsonl"
            shutil.copyfile(data / index.name, index)
            if name in (split, "pilot_5000"):
                for line in index.read_text(encoding="utf-8").splitlines():
                    path = Path(json.loads(line)["images"][0])
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError(f"Invalid training image path: {path}")
                    images.add(path)

        def copy_image(path):
            target = local / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(data / path, target)

        print(f"[DATA ] Staging {len(images)} training images", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            for i, _ in enumerate(pool.map(copy_image, sorted(images)), 1):
                if i % 1000 == 0 or i == len(images):
                    elapsed = time.monotonic() - started
                    print(f"[DATA ] {i}/{len(images)} | {elapsed:.1f}s", flush=True)

        examples = build(local, prepared, smoke)
        convert(local, split, prepared / "grpo.jsonl")
        # Persist only original Volume paths, never temporary container paths.
        for phase in ("sft", "grpo"):
            path = prepared / f"{phase}.jsonl"
            rows = path.read_text(encoding="utf-8").splitlines()
            with path.open("w", encoding="utf-8") as out:
                for line in rows:
                    row = json.loads(line)
                    row["images"][0] = str(data / Path(row["images"][0]).relative_to(local))
                    print(json.dumps(row, ensure_ascii=False), file=out)
        return examples


def pipeline(stage, tier, model, run, data, resume=None, preview=False):
    check_model(model, preview)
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
                "GRPO already completed. Use src.evaluation.validate to evaluate the run."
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
        examples = prepare_data(data, prepared, split, stage == "smoke")
        identity = {
            "base_model": model_identity(model),
            "data_sha256": fingerprint(data / f"{split}.jsonl"),
            "tools_sha256": fingerprint(ROOT / "src/train/vtool.py"),
            "demo_code_sha256": fingerprint(ROOT / "src/train/demos.py"),
            "demo_sha256": fingerprint(prepared / "manifest.jsonl"),
            "pool_sha256": fingerprint(data / "pilot_5000.jsonl"),
        }
    sft, sm = plan(stage, tier, model, run, "sft", examples)
    grpo, gm = plan(stage, tier, model, run, "grpo", examples)
    sm.update(identity)
    gm.update(identity, sft_training=sm["training"])
    parent = sft["output_dir"] / f"checkpoint-{sm['steps']}"
    merged = parent.parent / "merged"
    if resume:
        if phase == "grpo":
            parent = Path(profile["sft_checkpoint"])
            merged = (
                Path(profile["sft_merged"])
                if profile.get("sft_merged")
                else parent.parent / "merged"
            )
        else:
            validate_resume(resume, sm)
            if step == sm["steps"]:
                parent = resume
                merged = parent.parent / "merged"
            else:
                sft["resume_from_checkpoint"] = resume
    if phase != "grpo" and parent != resume:
        launch("sft", sft, sm, preview)
    if not preview or phase == "grpo":
        validate_resume(parent, sm)
        gm.update(
            sft_checkpoint=str(parent),
            sft_merged=str(merged),
            sft_identity=adapter_identity(parent, sm["steps"]),
        )
    # Use the merged SFT model as both GRPO policy base and KL reference (step-0 KL=0).
    grpo["model"] = merged
    if phase == "grpo":
        validate_resume(resume, gm)
        grpo["resume_from_checkpoint"] = resume
    if preview:
        print(f"[MERGE] {parent} -> {merged}", flush=True)
    else:
        print(f"[SFT  ] verified | {parent}", flush=True)
        merge_sft(
            model,
            parent,
            merged,
            {"base_model": identity["base_model"], "sft_identity": gm["sft_identity"]},
        )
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
        gpu = gpu_id(cli.gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        available = "48" if cli.dry_run else tier_for(detect(gpu))
        base = ROOT / "outputs" / cli.stage
        job = "" if cli.dry_run else os.getenv("RLMTC_JOB_ID", "")
        if job:
            saved, profile = latest_saved(base, job)
            if saved:
                print(f"[AUTO ] Found {saved}", flush=True)
                if profile["phase"] == "grpo" and saved.name == f"checkpoint-{profile['steps']}":
                    print("[DONE ] Final GRPO checkpoint already saved", flush=True)
                    return
                cli.resume = saved
                if cli.memory == "auto":
                    cli.memory = str(profile["memory_tier"])
        tier = available if cli.memory == "auto" else cli.memory
        if int(tier) > int(available):
            raise ValueError(f"GPU only supports the {available} GB profile")
        if cli.dry_run:
            run = base / "preview"
        else:
            run = create_run(base, tier, job, cli.resume)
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
