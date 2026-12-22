"""Orchestrate single-GPU Qwen3-VL-4B SFT followed by GRPO."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rlmtc import CONFIG_DIR, REPO_ROOT, SRC_ROOT
from rlmtc.config import ENGINES, PLANNER
from rlmtc.train.checkpoint import (
    fingerprint,
    latest_saved,
    merge_adapter,
    merged_inventory,
    merged_ready,
    model_identity,
    validate_resume,
    verify_resume_files,
)
from rlmtc.train.planner import (
    CONFIG,
    GrpoOverrides,
    adapter_identity,
    batch_options,
    build_command,
    build_plan,
    check_model,
    complete_groups,
    detect_gpu,
    filter_grpo,
    generation_batch,
    gpu_id,
    grpo_overrides,
    prepare_data,
    resolve_engine,
    tier_for,
    vllm_plugins,
)


def experiment_name(run_dir: Path, phase: str) -> str:
    return f"{run_dir.name}-{phase}"


def create_run(
    base_dir: Path,
    tier: str,
    job_id: str,
    resume_from: Path | None,
    init_from_sft: Path | None = None,
    *,
    micro_batch: int | None = None,
    isolate_sft: bool = False,
    resample: bool = False,
    overrides: GrpoOverrides | None = None,
    engine: str | None = None,
    from_base: bool = False,
) -> Path:
    now = datetime.now(timezone(timedelta(hours=8)))
    label = os.getenv("SWANLAB_EXPERIMENT_NAME", "")
    tag = re.sub(r"[^\w-]+", "-", label)[:32].strip("-_")
    micro = micro_batch or CONFIG["default_micro_batch"]
    resolved_overrides: GrpoOverrides = overrides or {}
    grpo_micro = resolved_overrides.get("grpo_micro_batch", micro)
    gen_size = generation_batch(grpo_micro, resample)
    prefix = f"{now:%Y%m%d-%H%M}-{base_dir.name}"
    if tag:
        prefix += f"-{tag}"
    base_dir.mkdir(exist_ok=True, parents=True)
    for _ in range(10):
        run_dir = base_dir.resolve() / f"{prefix}-{uuid.uuid4().hex[:4]}"
        try:
            run_dir.mkdir(mode=0o700)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"Could not allocate a unique run name for {prefix}")
    info = {
        "run_name": run_dir.name,
        "engine": resolve_engine(engine),
        "micro_batch": micro,
        "grpo_micro_batch": grpo_micro,
        "grpo_rank": resolved_overrides.get("grpo_rank", CONFIG["base"]["lora_rank"]),
        "grpo_overrides": resolved_overrides,
        "generation_batch_size": gen_size,
        "isolate_sft": isolate_sft,
        "resample": resample,
        "from_base": from_base,
        "started_at": now.isoformat(timespec="seconds"),
        "stage": base_dir.name,
        "model": "4b",
        "memory_tier": int(tier),
        "job_id": job_id or None,
        "resume_from": str(resume_from) if resume_from else None,
        "init_from_sft": str(init_from_sft) if init_from_sft else None,
        "experiment_names": {
            phase: experiment_name(run_dir, phase) for phase in ("sft", "grpo")
        },
    }
    temp = run_dir / "run.json.tmp"
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(run_dir / "run.json")
    return run_dir


def _is_merge_dir(folder: Path) -> bool:
    if not folder.is_dir() or folder.is_symlink():
        return False
    entries = list(folder.iterdir())
    if not entries:
        return True
    if any(path.is_dir() or path.is_symlink() for path in entries):
        return False
    names = {path.name for path in entries}
    if ".merged.json" in names:
        return True
    return "config.json" in names and any(name.endswith(".safetensors") for name in names)


def merge_sft(
    base_model: Path,
    adapter: Path,
    target: Path,
    expected: dict[str, Any],
) -> None:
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
    temp_dir = Path(tempfile.mkdtemp(prefix=".merge-", dir=target.parent))
    try:
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="cpu"
        )
        merged = merge_adapter(base, adapter)
        merged.save_pretrained(temp_dir, safe_serialization=True)
        AutoProcessor.from_pretrained(base_model).save_pretrained(temp_dir)
        gen_cfg = Path(base_model) / "generation_config.json"
        if gen_cfg.is_file() and not (temp_dir / "generation_config.json").is_file():
            shutil.copy2(gen_cfg, temp_dir / "generation_config.json")
        (temp_dir / ".merged.json").write_text(
            json.dumps({**expected, "files": merged_inventory(temp_dir)}, indent=2) + "\n",
            encoding="utf-8",
        )
        backup = target.with_name(f".invalid-merged-{uuid.uuid4().hex}")
        if target.exists():
            target.rename(backup)
        try:
            temp_dir.rename(target)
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
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def launch_phase(
    phase: str,
    args: dict[str, Any],
    meta: dict[str, Any],
    preview: bool,
) -> None:
    cmd = build_command(phase, args)
    print(
        f"[{phase.upper():5}] {meta['profile']} | steps={meta['steps']} "
        f"| micro={args['per_device_train_batch_size']} "
        f"| generation={args.get('generation_batch_size', '-')} "
        f"| rank={args['lora_rank']} | accum={args['gradient_accumulation_steps']} "
        f"| image tokens={meta['image_tokens']} | {args['output_dir']}",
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
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(SRC_ROOT), str(REPO_ROOT), env.get("PYTHONPATH")))
    )
    env.pop("NPROC_PER_NODE", None)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    preview_keys = ["CUDA_VISIBLE_DEVICES", "IMAGE_MAX_TOKEN_NUM"]
    if phase == "grpo" and meta["engine"] == "vllm":
        env["VLLM_PLUGINS"] = vllm_plugins()
        preview_keys.append("VLLM_PLUGINS")
    if preview:
        print(shlex.join([f"{key}={env[key]}" for key in preview_keys] + cmd))
        return
    env["SWANLAB_EXPERIMENT_NAME"] = experiment_name(args["output_dir"].parent, phase)
    if "resume_from_checkpoint" not in args:
        for key in ("SWANLAB_RUN_ID", "SWANLAB_RUN_RESUME"):
            env.pop(key, None)
    subprocess.run(cmd, env=env, check=True)


def run_pipeline(
    stage: str,
    tier: str,
    model: Path,
    run_dir: Path,
    data_dir: Path,
    resume_from: Path | None = None,
    preview: bool = False,
    init_from_sft: Path | None = None,
    isolate_sft: bool = False,
    resample: bool = False,
    micro_batch: int | None = None,
    overrides: GrpoOverrides | None = None,
    engine: str | None = None,
    from_base: bool = False,
) -> None:
    from rlmtc.data.demos import QUOTAS, SMOKE_QUOTAS
    from rlmtc.tools.visual import table_holdout_hash

    if resume_from and init_from_sft:
        raise ValueError("Choose --resume-from or --init-from-sft")
    if from_base and (init_from_sft or isolate_sft):
        raise ValueError("--from-base cannot be combined with --init-from-sft or --isolate-sft")
    check_model(model, preview)
    split = CONFIG["stages"][stage][0]
    prepared_dir = run_dir / "prepared"
    examples = 0 if from_base else sum((SMOKE_QUOTAS if stage == "smoke" else QUOTAS).values())
    identity: dict[str, Any] = {}
    phase: str | None = None
    step = 0
    profile: dict[str, Any] = {}

    if resume_from:
        profile = json.loads((resume_from.parent / "profile.json").read_bytes())
        phase = profile.get("phase")
        if phase not in ("sft", "grpo"):
            raise ValueError("Only checkpoints from this SFT + GRPO pipeline are supported")
        state = json.loads((resume_from / "trainer_state.json").read_bytes())
        step = state["global_step"]
        if resume_from.name != f"checkpoint-{step}" or not 0 < step <= state["max_steps"]:
            raise ValueError(f"Invalid checkpoint step in {resume_from}")
        if phase == "grpo" and step == state["max_steps"]:
            raise ValueError("GRPO already completed. Use rlmtc.eval.validate to evaluate.")
        if state["max_steps"] != profile["steps"] or resume_from.parent.name != phase:
            raise ValueError("Inconsistent trainer state")
        verify_resume_files(resume_from)
        options = batch_options(profile, micro_batch, isolate_sft, resample, overrides, engine)
        engine = options["engine"]
        overrides = options["overrides"]
        micro_batch = options["micro_batch"]
        isolate_sft = options["isolate_sft"]
        resample = options["resample"]
        if preview:
            examples = profile["sft_examples"]
            identity = {
                key: value
                for key, value in profile.items()
                if key.endswith("_sha256") or key == "base_model"
            }

    overrides = grpo_overrides(stage, **(overrides or {}))
    if from_base and resume_from and phase != "grpo":
        raise ValueError("--from-base can only resume a GRPO checkpoint")
    if from_base:
        identity.update(from_base=True, isolate_sft=False, resample=resample)
        if not preview:
            base_id = model_identity(model)
            prepare_data(data_dir, prepared_dir, split, stage == "smoke", skip_sft=True)
            tools_module = SRC_ROOT / "rlmtc/tools/visual.py"
            demos_module = SRC_ROOT / "rlmtc/data/demos.py"
            identity = {
                **identity,
                "base_model": base_id,
                "data_sha256": fingerprint(data_dir / f"{split}.jsonl"),
                "review_sha256": fingerprint(CONFIG_DIR / "review.json"),
                "tools_sha256": fingerprint(tools_module),
                "demo_code_sha256": fingerprint(demos_module),
                "demo_sha256": None,
                "sft_data_sha256": None,
            }
            if stage != "smoke":
                identity["table_val_sha256"] = table_holdout_hash(data_dir)
            groups = CONFIG["grpo"]["effective_batch_size"] // CONFIG["grpo"]["num_generations"]
            if stage == "full":
                path = prepared_dir / "grpo.jsonl"
                size, padding = complete_groups(path, path.read_bytes().splitlines(), groups)
                if size != CONFIG["stages"]["full"][1] * groups:
                    raise ValueError("Full GRPO step count does not match the training pool")
                identity.update(padding=padding)
        grpo_args, grpo_meta = build_plan(
            stage, tier, model, run_dir, "grpo", examples=0,
            micro_batch=micro_batch, resample=resample,
            overrides=overrides, engine=engine,
        )
        grpo_meta.update(
            identity,
            sft_training=None,
            sft_checkpoint=None,
            sft_merged=None,
            sft_identity=None,
        )
        if phase == "grpo" and resume_from is not None:
            validate_resume(resume_from, grpo_meta)
            grpo_args["resume_from_checkpoint"] = resume_from
        grpo_args["model"] = model
        launch_phase("grpo", grpo_args, grpo_meta, preview)
        return
    if phase == "grpo" and profile.get("init_from_sft"):
        init_from_sft = Path(profile["sft_checkpoint"])

    imported: dict[str, Any] | None = None
    import_identity: dict[str, str] | None = None
    if init_from_sft is not None:
        loaded: dict[str, Any] = json.loads((init_from_sft.parent / "profile.json").read_bytes())
        if loaded.get("phase") != "sft" or init_from_sft.name != f"checkpoint-{loaded['steps']}":
            raise ValueError("--init-from-sft requires a completed SFT checkpoint")
        examples = loaded["sft_examples"]
        import_identity = adapter_identity(init_from_sft, loaded["steps"])
        if preview:
            identity["base_model"] = loaded["base_model"]
        imported = loaded

    if isolate_sft and stage == "smoke":
        raise ValueError("SFT isolation requires pilot or full")
    identity.update(isolate_sft=isolate_sft, resample=resample)

    if not preview:
        base_id = model_identity(model)
        if imported and imported["base_model"]["sha256"] != base_id["sha256"]:
            raise ValueError("Imported SFT base model differs from training model")
        examples = prepare_data(
            data_dir,
            prepared_dir,
            split,
            stage == "smoke",
            examples if imported else None,
        )
        tools_module = SRC_ROOT / "rlmtc/tools/visual.py"
        demos_module = SRC_ROOT / "rlmtc/data/demos.py"
        identity = {
            **identity,
            "base_model": base_id,
            "data_sha256": fingerprint(data_dir / f"{split}.jsonl"),
            "review_sha256": fingerprint(CONFIG_DIR / "review.json"),
            "tools_sha256": fingerprint(tools_module),
            "demo_code_sha256": fingerprint(demos_module),
            "demo_sha256": imported["demo_sha256"]
            if imported
            else fingerprint(prepared_dir / "manifest.jsonl"),
            "sft_data_sha256": fingerprint(data_dir / "sft.jsonl")
            if not imported
            else imported.get("sft_data_sha256"),
        }
        if stage != "smoke":
            holdout = table_holdout_hash(data_dir)
            if not imported or imported.get("table_val_sha256") == holdout:
                identity["table_val_sha256"] = holdout
        groups = CONFIG["grpo"]["effective_batch_size"] // CONFIG["grpo"]["num_generations"]
        if isolate_sft:
            source = (
                init_from_sft.parent.parent / "prepared"
                if init_from_sft is not None
                else prepared_dir
            )
            size, padding = filter_grpo(
                prepared_dir,
                data_dir,
                source / "manifest.jsonl",
                identity["demo_sha256"],
                groups if stage == "full" else 1,
            )
            identity.update(isolated_size=size, padding=padding)
        elif stage == "full":
            path = prepared_dir / "grpo.jsonl"
            size, padding = complete_groups(path, path.read_bytes().splitlines(), groups)
            if size != CONFIG["stages"]["full"][1] * groups:
                raise ValueError("Full GRPO step count does not match the training pool")
            identity.update(padding=padding)
    elif isolate_sft:
        if resume_from:
            identity.update(isolated_size=profile["isolated_size"], padding=profile["padding"])
        elif stage == "full":
            print("[PLAN ] Isolated full step count is recalculated after preparing SFT images")

    sft_args, sft_meta = build_plan(
        stage, tier, model, run_dir, "sft", examples,
        micro_batch=micro_batch, overrides=overrides, engine=engine,
    )
    grpo_args, grpo_meta = build_plan(
        stage, tier, model, run_dir, "grpo", examples,
        micro_batch=micro_batch, resample=resample,
        isolated_size=identity.get("isolated_size"), overrides=overrides, engine=engine,
    )
    sft_meta.update(identity)
    grpo_meta.update(identity, sft_training=imported["training"] if imported else sft_meta["training"])
    parent = sft_args["output_dir"] / f"checkpoint-{sft_meta['steps']}"
    merged = parent.parent / "merged"

    if resume_from:
        if phase == "grpo":
            parent = Path(profile["sft_checkpoint"])
            merged = (
                Path(profile["sft_merged"])
                if profile.get("sft_merged")
                else parent.parent / "merged"
            )
        else:
            validate_resume(resume_from, sft_meta)
            if step == sft_meta["steps"]:
                parent = resume_from
                merged = parent.parent / "merged"
            else:
                sft_args["resume_from_checkpoint"] = resume_from
    if init_from_sft is not None:
        parent = init_from_sft
        if phase != "grpo":
            candidate = parent.parent / "merged"
            if not preview or candidate.is_dir():
                merged = candidate
        grpo_meta["init_from_sft"] = True

    if not imported and phase != "grpo" and parent != resume_from:
        launch_phase("sft", sft_args, sft_meta, preview)
    if not preview or phase == "grpo" or imported:
        if not imported:
            validate_resume(parent, sft_meta)
        grpo_meta.update(
            sft_checkpoint=str(parent),
            sft_merged=str(merged),
            sft_identity=import_identity or adapter_identity(parent, sft_meta["steps"]),
        )
    if phase == "grpo" and resume_from is not None:
        validate_resume(resume_from, grpo_meta)
        grpo_args["resume_from_checkpoint"] = resume_from
    if preview:
        print(f"[MERGE] {parent} -> {merged}", flush=True)
    else:
        print(f"[SFT  ] verified | {parent}", flush=True)
        expected = {"base_model": grpo_meta["base_model"], "sft_identity": grpo_meta["sft_identity"]}
        if merged != run_dir / "sft/merged" and not merged_ready(merged, expected):
            merged = run_dir / "sft/merged"
            grpo_meta["sft_merged"] = str(merged)
        merge_sft(model, parent, merged, expected)
    grpo_args["model"] = merged
    launch_phase("grpo", grpo_args, grpo_meta, preview)


def _optional_path(value: str) -> Path | None:
    stripped = value.strip()
    return Path(stripped) if stripped else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", nargs="?", default="smoke", choices=CONFIG["stages"])
    parser.add_argument(
        "--gpus",
        default=os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
        help="Single GPU ID",
    )
    parser.add_argument("--memory", choices=["auto", *CONFIG["hardware"]], default="auto")
    parser.add_argument("--model", default=os.getenv("MODEL", PLANNER), type=Path)
    parser.add_argument("--engine", choices=ENGINES, help="GRPO engine (default vllm)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--init-from-sft",
        type=_optional_path,
        default=os.getenv("INIT_FROM_SFT") or None,
    )
    parser.add_argument(
        "--resume-from",
        type=_optional_path,
        default=os.getenv("RESUME_FROM") or None,
    )
    parser.add_argument("--isolate-sft", action="store_true")
    parser.add_argument(
        "--micro-batch",
        type=int,
        choices=list(map(int, CONFIG["generation_batch_by_micro"])),
    )
    parser.add_argument("--grpo-micro-batch", type=int, default=0)
    parser.add_argument("--grpo-rank", type=int, default=0)
    parser.add_argument("--pilot-steps", type=int, default=0)
    parser.add_argument("--grpo-lr", default="")
    parser.add_argument("--grpo-beta", default="")
    parser.add_argument("--from-base", action="store_true")
    parser.add_argument("--resample", action="store_true")
    args = parser.parse_args()
    if args.resume_from and args.init_from_sft:
        parser.error("Choose --resume-from or --init-from-sft")
    if args.from_base and (args.init_from_sft or args.isolate_sft):
        parser.error("--from-base cannot be combined with --init-from-sft or --isolate-sft")
    try:
        overrides = grpo_overrides(
            args.stage,
            args.grpo_micro_batch,
            args.grpo_rank,
            args.pilot_steps,
            args.grpo_lr,
            args.grpo_beta,
        )
        gpu = gpu_id(args.gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        available = "48" if args.dry_run else tier_for(detect_gpu(gpu))
        base_dir = REPO_ROOT / "outputs" / args.stage
        job_id = "" if args.dry_run else os.getenv("RLMTC_JOB_ID", "")
        previous: dict[str, Any] = {}
        if job_id:
            saved, profile = latest_saved(base_dir, job_id)
            if saved and profile is not None:
                previous = profile
                print(f"[AUTO ] Found {saved}", flush=True)
                if profile["phase"] == "grpo" and saved.name == f"checkpoint-{profile['steps']}":
                    print("[DONE ] Final GRPO checkpoint already saved", flush=True)
                    return
                args.resume_from = saved
                args.init_from_sft = None
        if args.resume_from and not previous:
            previous = json.loads((args.resume_from.parent / "profile.json").read_bytes())
        if args.memory == "auto" and previous:
            args.memory = str(previous["memory_tier"])
        tier = available if args.memory == "auto" else args.memory
        if int(tier) > int(available):
            raise ValueError(f"GPU only supports the {available} GB profile")
        options = batch_options(
            previous,
            args.micro_batch,
            args.isolate_sft,
            args.resample,
            overrides,
            args.engine,
            args.from_base,
        )
        run_dir = (
            base_dir / "preview"
            if args.dry_run
            else create_run(base_dir, tier, job_id, args.resume_from, args.init_from_sft, **options)
        )
        flow = "4B Base → GRPO" if options["from_base"] else "4B SFT → GRPO"
        print(
            f"[INIT ] {flow} | {args.stage} | engine={options['engine']} "
            f"| SwanLab={os.getenv('SWANLAB_MODE', 'disabled')} | {run_dir}",
            flush=True,
        )
        run_pipeline(
            args.stage,
            tier,
            args.model.resolve(),
            run_dir,
            Path(os.getenv("DATA", "data/vtool")).resolve(),
            args.resume_from.resolve() if args.resume_from else None,
            args.dry_run,
            **options,
            init_from_sft=args.init_from_sft.resolve() if args.init_from_sft else None,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
