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
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib.metadata import entry_points
from pathlib import Path
from typing import TypedDict

from src.train.demos import QUOTAS, SMOKE
from src.weights import PLANNER, check_planner_path
from src.train.checkpoint import (
    fingerprint,
    latest_saved,
    merge_adapter,
    merged_inventory,
    merged_ready,
    model_identity,
    record_settings,
    sft_weights,
    validate_resume,
    verify_resume_files,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "src/train/profiles.json").read_text(encoding="utf-8"))


ENGINES = ("vllm", "transformers")


def resolve_engine(requested=None, profile=None):
    # Older SFT profiles only recorded the Transformers engine.
    saved = profile.get("grpo_engine", profile.get("engine", "transformers")) if profile else None
    if saved and requested and saved != requested:
        raise ValueError("Resume mismatch: engine. Use --init-from-sft to change engines.")
    engine = saved or requested or CONFIG["default_engine"]
    if engine not in ENGINES:
        raise ValueError(f"Unknown GRPO engine: {engine}")
    return engine


def vllm_plugins():
    # Swift's optional UEmbed registration imports Qwen3.5, absent in vLLM 0.16.
    configured = os.environ.get("VLLM_PLUGINS")
    names = configured.split(",") if configured is not None else [
        ep.name for ep in entry_points(group="vllm.general_plugins")
    ]
    return ",".join(name for name in names if name != "swift_uembed")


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


def grpo_overrides(stage, grpo_micro_batch=0, grpo_rank=0, pilot_steps=0):
    """Validate optional experiments before allocating a GPU."""
    choices = {
        "grpo_micro_batch": (grpo_micro_batch, (1, 2, 4, 8)),
        "grpo_rank": (grpo_rank, (32, 64)),
        "pilot_steps": (pilot_steps, (50, 100)),
    }
    if pilot_steps and stage != "pilot":
        raise ValueError("--pilot-steps requires pilot")
    for key, (value, allowed) in choices.items():
        if value and value not in allowed:
            raise ValueError(f"--{key.replace('_', '-')} must be one of {allowed}")
    return {key: value for key, (value, _) in choices.items() if value}


def generation_batch(micro, resample):
    # Hold generation parallelism fixed when comparing GRPO micro batches 4 and 8.
    size = CONFIG["generation_batch_by_micro"][str(min(micro, 4))]
    return CONFIG["grpo"]["num_generations"] if resample else size


def plan(stage, tier, model, run, phase, examples=None, *, micro_batch=None,
         resample=False, isolated_size=None, overrides=None, engine=None):
    if examples is None:
        examples = sum((SMOKE if stage == "smoke" else QUOTAS).values())
    model = Path(model).resolve()
    check_planner_path(model)
    split, steps, save = CONFIG["stages"][stage]
    engine = resolve_engine(engine)
    args = dict(CONFIG["base"], **CONFIG[phase])
    if phase == "grpo":
        args["use_vllm"] = "true" if engine == "vllm" else "false"
        if engine == "vllm":
            args.update(CONFIG["vllm"])
    base_micro = micro_batch or CONFIG["default_micro_batch"]
    micro = base_micro
    if phase == "grpo" and overrides:
        micro = overrides.get("grpo_micro_batch", micro)
        steps = overrides.get("pilot_steps", steps)
        if "grpo_rank" in overrides:
            rank = overrides["grpo_rank"]
            args.update(lora_rank=rank, lora_alpha=2 * rank)
    batch = args.pop("effective_batch_size")
    if phase == "grpo" and stage == "smoke":
        batch = 32
    if batch % micro:
        raise ValueError("Micro batch must divide the effective batch")
    args.update(per_device_train_batch_size=str(micro), gradient_accumulation_steps=batch // micro)
    if phase == "sft":
        steps = math.ceil(examples / batch)
        args["save_steps"] = math.ceil(steps / 2)
    else:
        if stage == "full" and isolated_size is not None:
            steps, remainder = divmod(isolated_size * args["num_generations"], batch)
            if remainder:
                raise ValueError("Isolated training data needs complete updates")
        args.update(max_steps=steps, save_steps=save)
        size = generation_batch(micro, resample)
        if size % args["num_generations"] or size % micro or batch % size:
            raise ValueError("Generation batches must contain complete groups and divide an update")
        args["generation_batch_size"] = size
        if resample:
            args.update(dynamic_sample="true", max_resample_times=1)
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
        "split": "sft" if phase == "sft" else split,
        "gpus": 1,
        "memory_tier": int(tier),
        "image_tokens": tokens,
        "steps": steps,
        "sft_examples": examples,
        "engine": engine if phase == "grpo" else "transformers",
    }
    if phase == "sft" and engine != "transformers":
        meta["grpo_engine"] = engine
    if overrides:
        # Preserve the planned GRPO configuration across SFT preemptions.
        meta.update(grpo_overrides=overrides, base_micro_batch=base_micro)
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
    return sft_weights(path)


def experiment_name(run, phase):
    return f"{run.name}-{phase}"


def create_run(base, tier, job, resume, init_from_sft=None, *, micro_batch=None,
               isolate_sft=False, resample=False, overrides=None, engine=None):
    now = datetime.now(timezone(timedelta(hours=8)))
    label = os.getenv("SWANLAB_EXPERIMENT_NAME", "")
    tag = re.sub(r"[^\w-]+", "-", label)[:32].strip("-_")
    micro = micro_batch or CONFIG["default_micro_batch"]
    overrides = overrides or {}
    grpo_micro = overrides.get("grpo_micro_batch", micro)
    size = generation_batch(grpo_micro, resample)
    prefix = f"{now:%Y%m%d-%H%M}-{base.name}"
    if tag:
        prefix += f"-{tag}"
    base.mkdir(exist_ok=True, parents=True)
    for _ in range(10):
        run = base.resolve() / f"{prefix}-{uuid.uuid4().hex[:4]}"
        try:
            run.mkdir(mode=0o700)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"Could not allocate a unique run name for {prefix}")
    info = {
        "run_name": run.name,
        "grpo_engine": resolve_engine(engine),
        "micro_batch": micro,
        "grpo_micro_batch": grpo_micro,
        "grpo_rank": overrides.get("grpo_rank", CONFIG["base"]["lora_rank"]),
        "grpo_overrides": overrides,
        "generation_batch_size": size,
        "isolate_sft": isolate_sft,
        "resample": resample,
        "started_at": now.isoformat(timespec="seconds"),
        "stage": base.name,
        "model": "4b",
        "memory_tier": int(tier),
        "job_id": job or None,
        "resume_from": str(resume) if resume else None,
        "init_from_sft": str(init_from_sft) if init_from_sft else None,
        "experiment_names": {
            phase: experiment_name(run, phase) for phase in ("sft", "grpo")
        },
    }
    temp = run / "run.json.tmp"
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(run / "run.json")
    return run


def _is_merge_dir(folder):
    if not folder.is_dir() or folder.is_symlink():
        return False
    entries = list(folder.iterdir())
    if not entries:
        return True
    if any(p.is_dir() or p.is_symlink() for p in entries):
        return False
    names = {p.name for p in entries}
    if ".merged.json" in names:
        return True
    return "config.json" in names and any(name.endswith(".safetensors") for name in names)


def merge_sft(base_model, adapter, target, expected):
    target = Path(target)
    if target.name != "merged" or target.parent.name != "sft" or target.is_symlink():
        raise ValueError(f"Unexpected SFT merge destination: {target}")
    if merged_ready(target, expected):
        print(f"[MERGE] reusing | {target}", flush=True)
        return
    if target.exists() and not _is_merge_dir(target):
        raise ValueError(f"Refusing to overwrite non-merge directory: {target}")
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print(f"[MERGE] {adapter} -> {target}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".merge-", dir=target.parent))
    try:
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="cpu"
        )
        merged = merge_adapter(base, adapter)
        merged.save_pretrained(tmp, safe_serialization=True)
        AutoProcessor.from_pretrained(base_model).save_pretrained(tmp)
        gen_cfg = Path(base_model) / "generation_config.json"
        if gen_cfg.is_file() and not (tmp / "generation_config.json").is_file():
            shutil.copy2(gen_cfg, tmp / "generation_config.json")
        (tmp / ".merged.json").write_text(
            json.dumps({**expected, "files": merged_inventory(tmp)}, indent=2) + "\n", encoding="utf-8"
        )
        # Never delete an existing directory supplied by checkpoint metadata.
        backup = target.with_name(f".invalid-merged-{uuid.uuid4().hex}")
        if target.exists():
            target.rename(backup)
        try:
            tmp.rename(target)
        except OSError:
            if backup.exists() and not target.exists():
                backup.rename(target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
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
        f"[{phase.upper():5}] {meta['profile']} | steps={meta['steps']} "
        f"| micro={args['per_device_train_batch_size']} | generation={args.get('generation_batch_size', '-')} "
        f"| rank={args['lora_rank']} | accum={args['gradient_accumulation_steps']} | image tokens={meta['image_tokens']} | {args['output_dir']}",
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
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env.pop("NPROC_PER_NODE", None)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    preview_keys = ["CUDA_VISIBLE_DEVICES", "IMAGE_MAX_TOKEN_NUM"]
    if phase == "grpo" and meta["engine"] == "vllm":
        env["VLLM_PLUGINS"] = vllm_plugins()
        preview_keys.append("VLLM_PLUGINS")
    if preview:
        print(
            shlex.join(
                [
                    f"{k}={env[k]}"
                    for k in preview_keys
                ]
                + cmd
            )
        )
        return
    env["SWANLAB_EXPERIMENT_NAME"] = experiment_name(
        args["output_dir"].parent, phase
    )
    if "resume_from_checkpoint" not in args:
        for key in ("SWANLAB_RUN_ID", "SWANLAB_RUN_RESUME"):
            env.pop(key, None)
    subprocess.run(cmd, env=env, check=True)


def prepare_data(data, prepared, split, smoke, imported_examples=None):
    """Use the published rows unchanged apart from resolving portable image paths."""
    data = data.resolve()
    prepared.mkdir(parents=True, exist_ok=True)
    if prepared.resolve() == data:
        raise ValueError("Prepared directory must be separate from the dataset")

    def localize(row):
        paths = []
        for name in row["images"]:
            path = Path(name)
            if path.parent not in (Path("images"), Path("edits")) or path.name == "..":
                raise ValueError(f"Invalid training image path: {name}")
            paths.append(str(data / path))
        row["images"] = paths
        return json.dumps(row, ensure_ascii=False)

    seen = set()
    with (data / f"{split}.jsonl").open(encoding="utf-8") as src, (
        prepared / "grpo.jsonl"
    ).open("w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if smoke and i == 31:
                break
            record = json.loads(line)
            if record["record_id"] in seen:
                raise ValueError(f"Duplicate GRPO record: {record['record_id']}")
            seen.add(record["record_id"])
            print(localize(record), file=dst)
    if len(seen) != (31 if smoke else 4920):
        raise ValueError(f"Unexpected GRPO row count: {len(seen)}")
    if imported_examples:
        return imported_examples

    counts = Counter()
    quotas = SMOKE if smoke else QUOTAS
    with (
        (data / "sft.jsonl").open(encoding="utf-8") as src,
        (data / "manifest.jsonl").open(encoding="utf-8") as index,
        (prepared / "sft.jsonl").open("w", encoding="utf-8") as dst,
        (prepared / "manifest.jsonl").open("w", encoding="utf-8") as manifest,
    ):
        for line, info in zip(src, index, strict=True):
            row, meta = json.loads(line), json.loads(info)
            tool = meta["action"]
            if row["images"][0] != meta["image"]:
                raise ValueError(f"SFT manifest mismatch: {meta['id']}")
            if smoke and (meta["origin"] != "reviewed" or counts[tool] >= quotas[tool]):
                continue
            print(localize(row), file=dst)
            manifest.write(info)
            counts[tool] += 1
    if dict(counts) != quotas:
        raise ValueError(f"Unexpected SFT distribution: {counts}")
    return sum(counts.values())


def filter_grpo(prepared, data, manifest, expected_digest, multiple):
    """Exclude every question on a demonstrated image, then fill at most one partial step."""
    if fingerprint(manifest) != expected_digest:
        raise ValueError("SFT manifest differs from the recorded demonstrations")
    excluded = {str((data / json.loads(line)["image"]).resolve())
                for line in manifest.read_bytes().splitlines()}
    if not excluded:
        raise ValueError("Missing SFT demonstration images")
    path = prepared / "grpo.jsonl"
    lines = [line for line in path.read_bytes().splitlines()
             if json.loads(line)["images"][0] not in excluded]
    return complete_groups(path, lines, multiple)


def complete_groups(path, lines, multiple):
    if len(lines) < multiple:
        raise ValueError("Insufficient GRPO questions")
    padding = -len(lines) % multiple
    if padding:
        import random
        lines = lines + random.Random(42).sample(lines, padding)
    path.write_bytes(b"\n".join(lines) + b"\n")
    print(f"[DATA ] GRPO | unique={len(lines)-padding} | padding={padding}")
    return len(lines), padding


class BatchOptions(TypedDict):
    micro_batch: int
    engine: str
    overrides: dict[str, int]
    isolate_sft: bool
    resample: bool


def batch_options(profile, micro_batch, isolate_sft, resample, overrides=None, engine=None) -> BatchOptions:
    saved = profile.get("base_micro_batch") or profile.get("training", {}).get("per_device_train_batch_size")
    previous = profile.get("grpo_overrides", {})
    if saved and any(previous.get(k) != v for k, v in (overrides or {}).items()):
        raise ValueError("Resume mismatch: GRPO options. Use --init-from-sft for a new experiment.")
    if saved and micro_batch and int(saved) != micro_batch:
        raise ValueError("Resume mismatch: per_device_train_batch_size")
    return BatchOptions(
        engine=resolve_engine(engine, profile),
        micro_batch=micro_batch or int(saved or CONFIG["default_micro_batch"]),
        overrides=previous or overrides or {},
        isolate_sft=isolate_sft or profile.get("isolate_sft", False),
        resample=resample or profile.get("resample", False),
    )


def pipeline(stage, tier, model, run, data, resume=None, preview=False, init_from_sft=None,
             isolate_sft=False, resample=False, micro_batch=None, overrides=None, engine=None):
    if resume and init_from_sft:
        raise ValueError("Choose --resume or --init-from-sft")
    check_model(model, preview)
    split = CONFIG["stages"][stage][0]
    prepared = run / "prepared"
    examples = sum((SMOKE if stage == "smoke" else QUOTAS).values())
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
        if state["max_steps"] != profile["steps"] or resume.parent.name != phase:
            raise ValueError("Inconsistent trainer state")
        verify_resume_files(resume)
        options = batch_options(profile, micro_batch, isolate_sft, resample, overrides, engine)
        engine = options["engine"]
        overrides = options["overrides"]
        micro_batch = options["micro_batch"]
        isolate_sft = options["isolate_sft"]
        resample = options["resample"]
        if preview:
            examples = profile["sft_examples"]
            # Command previews can check settings without reading the training data.
            identity = {
                k: v
                for k, v in profile.items()
                if k.endswith("_sha256") or k == "base_model"
            }
    overrides = grpo_overrides(stage, **(overrides or {}))
    # A new GRPO experiment imports weights only. Actual resumes still validate
    # the entire GRPO configuration and the same immutable SFT parent.
    if phase == "grpo" and profile.get("init_from_sft"):
        init_from_sft = Path(profile["sft_checkpoint"])
    imported = None
    import_identity = None
    if init_from_sft is not None:
        imported = json.loads((init_from_sft.parent / "profile.json").read_bytes())
        if imported.get("phase") != "sft" or init_from_sft.name != f"checkpoint-{imported['steps']}":
            raise ValueError("--init-from-sft requires a completed SFT checkpoint")
        examples = imported["sft_examples"]
        import_identity = adapter_identity(init_from_sft, imported["steps"])
        if preview:
            identity["base_model"] = imported["base_model"]
    if isolate_sft and stage == "smoke":
        raise ValueError("SFT isolation requires pilot or full")
    identity.update(isolate_sft=isolate_sft, resample=resample)
    if not preview:
        base_id = model_identity(model)
        if imported and imported["base_model"]["sha256"] != base_id["sha256"]:
            raise ValueError("Imported SFT base model differs from training model")
        examples = prepare_data(data, prepared, split, stage == "smoke", examples if imported else None)
        identity = {
            **identity,
            "base_model": base_id,
            "data_sha256": fingerprint(data / f"{split}.jsonl"),
            "review_sha256": fingerprint(ROOT / "src/train/review.json"),
            "tools_sha256": fingerprint(ROOT / "src/train/vtool.py"),
            "demo_code_sha256": fingerprint(ROOT / "src/train/demos.py"),
            "demo_sha256": imported["demo_sha256"] if imported else fingerprint(prepared / "manifest.jsonl"),
            "sft_data_sha256": fingerprint(data / "sft.jsonl") if not imported else imported.get("sft_data_sha256"),
        }
        if stage != "smoke":
            from src.train.vtool import table_holdout_hash
            holdout = table_holdout_hash(data)
            if not imported or imported.get("table_val_sha256") == holdout:
                identity["table_val_sha256"] = holdout
        groups = CONFIG["grpo"]["effective_batch_size"] // CONFIG["grpo"]["num_generations"]
        if isolate_sft:
            source = init_from_sft.parent.parent / "prepared" if init_from_sft is not None else prepared
            size, padding = filter_grpo(
                prepared, data, source / "manifest.jsonl", identity["demo_sha256"],
                groups if stage == "full" else 1,
            )
            identity.update(isolated_size=size, padding=padding)
        elif stage == "full":
            path = prepared / "grpo.jsonl"
            size, padding = complete_groups(path, path.read_bytes().splitlines(), groups)
            if size != CONFIG["stages"]["full"][1] * groups:
                raise ValueError("Full GRPO step count does not match the training pool")
            identity.update(padding=padding)
    elif isolate_sft:
        if resume:
            identity.update(isolated_size=profile["isolated_size"], padding=profile["padding"])
        elif stage == "full":
            print("[PLAN ] Isolated full step count is recalculated after preparing SFT images")
    sft, sm = plan(stage, tier, model, run, "sft", examples, micro_batch=micro_batch, overrides=overrides, engine=engine)
    grpo, gm = plan(
        stage, tier, model, run, "grpo", examples, micro_batch=micro_batch,
        resample=resample, isolated_size=identity.get("isolated_size"), overrides=overrides, engine=engine,
    )
    sm.update(identity)
    gm.update(identity, sft_training=imported["training"] if imported else sm["training"])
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
    if init_from_sft is not None:
        parent = init_from_sft
        if phase != "grpo":
            candidate = parent.parent / "merged"
            if not preview or candidate.is_dir():
                merged = candidate
        gm["init_from_sft"] = True
    if not imported and phase != "grpo" and parent != resume:
        launch("sft", sft, sm, preview)
    if not preview or phase == "grpo" or imported:
        if not imported:
            validate_resume(parent, sm)
        gm.update(
            sft_checkpoint=str(parent),
            sft_merged=str(merged),
            sft_identity=import_identity or adapter_identity(parent, sm["steps"]),
        )
    # Use the merged SFT model as both GRPO policy base and KL reference (step-0 KL=0).
    if phase == "grpo":
        validate_resume(resume, gm)
        grpo["resume_from_checkpoint"] = resume
    if preview:
        print(f"[MERGE] {parent} -> {merged}", flush=True)
    else:
        print(f"[SFT  ] verified | {parent}", flush=True)
        expected = {"base_model": gm["base_model"], "sft_identity": gm["sft_identity"]}
        # Keep prior runs read-only, including completed SFT handoffs.
        if merged != run / "sft/merged" and not merged_ready(merged, expected):
            merged = run / "sft/merged"
            gm["sft_merged"] = str(merged)
        merge_sft(model, parent, merged, expected)
    grpo["model"] = merged
    launch("grpo", grpo, gm, preview)


def _optional_path(value):
    value = value.strip()
    return Path(value) if value else None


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
    parser.add_argument("--engine", choices=ENGINES, help="GRPO engine (default vllm, inherited on resume)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--init-from-sft", type=_optional_path, default=os.getenv("INIT_FROM_SFT") or None
    )
    parser.add_argument(
        "--resume", type=_optional_path, default=os.getenv("RESUME") or None
    )
    parser.add_argument("--isolate-sft", action="store_true")
    parser.add_argument("--micro-batch", type=int, choices=list(map(int, CONFIG["generation_batch_by_micro"])))
    parser.add_argument("--grpo-micro-batch", type=int, default=0)
    parser.add_argument("--grpo-rank", type=int, default=0)
    parser.add_argument("--pilot-steps", type=int, default=0)
    parser.add_argument("--resample", action="store_true")
    cli = parser.parse_args()
    if cli.resume and cli.init_from_sft:
        parser.error("Choose --resume or --init-from-sft")
    try:
        overrides = grpo_overrides(cli.stage, cli.grpo_micro_batch, cli.grpo_rank, cli.pilot_steps)
        gpu = gpu_id(cli.gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        available = "48" if cli.dry_run else tier_for(detect(gpu))
        base = ROOT / "outputs" / cli.stage
        job = "" if cli.dry_run else os.getenv("RLMTC_JOB_ID", "")
        previous = {}
        if job:
            saved, profile = latest_saved(base, job)
            if saved and profile is not None:
                previous = profile
                print(f"[AUTO ] Found {saved}", flush=True)
                if profile["phase"] == "grpo" and saved.name == f"checkpoint-{profile['steps']}":
                    print("[DONE ] Final GRPO checkpoint already saved", flush=True)
                    return
                cli.resume = saved
                cli.init_from_sft = None
        if cli.resume and not previous:
            previous = json.loads((cli.resume.parent / "profile.json").read_bytes())
        if cli.memory == "auto" and previous:
            cli.memory = str(previous["memory_tier"])
        tier = available if cli.memory == "auto" else cli.memory
        if int(tier) > int(available):
            raise ValueError(f"GPU only supports the {available} GB profile")
        options = batch_options(previous, cli.micro_batch, cli.isolate_sft, cli.resample, overrides, cli.engine)
        if cli.dry_run:
            run = base / "preview"
        else:
            run = create_run(base, tier, job, cli.resume, cli.init_from_sft, **options)
        print(
            f"[INIT ] 4B SFT → GRPO | {cli.stage} | engine={options['engine']} | SwanLab={os.getenv('SWANLAB_MODE', 'disabled')} | {run}",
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
            **options,
            init_from_sft=cli.init_from_sft.resolve() if cli.init_from_sft else None,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
