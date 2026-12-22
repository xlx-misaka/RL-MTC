"""Hardware detection, hyperparameter planning, and dataset preparation."""

from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, TypedDict

from rlmtc.config import ENGINES, check_planner_path, load_training_config
from rlmtc.data.demos import QUOTAS, SMOKE_QUOTAS
from rlmtc.train.checkpoint import fingerprint, sft_weights

CONFIG = load_training_config()
PLUGIN_PATH = Path(__file__).with_name("plugin.py")


class GrpoOverrides(TypedDict, total=False):
    grpo_micro_batch: int
    grpo_rank: int
    pilot_steps: int
    grpo_lr: str
    grpo_beta: str


class BatchOptions(TypedDict):
    micro_batch: int
    engine: str
    overrides: GrpoOverrides
    isolate_sft: bool
    resample: bool
    from_base: bool


def resolve_engine(
    requested: str | None = None,
    profile: dict[str, Any] | None = None,
) -> str:
    """Resolve GRPO rollout engine, enforcing consistency on resume."""
    saved = profile.get("engine") if profile else None
    if saved and requested and saved != requested:
        raise ValueError("Resume mismatch: engine. Use --init-from-sft to change engines.")
    engine = saved or requested or CONFIG["default_engine"]
    if engine not in ENGINES:
        raise ValueError(f"Unknown GRPO engine: {engine}")
    return str(engine)


def vllm_plugins() -> str:
    """Exclude optional swift_uembed plugin incompatible with vLLM 0.16."""
    configured = os.environ.get("VLLM_PLUGINS")
    names = (
        configured.split(",")
        if configured is not None
        else [ep.name for ep in entry_points(group="vllm.general_plugins")]
    )
    return ",".join(name for name in names if name != "swift_uembed")


def gpu_id(value: str) -> str:
    gpu = value.strip()
    numeric = gpu.isascii() and gpu.isdecimal() and str(int(gpu)) == gpu
    if "," in gpu or not (numeric or gpu.startswith(("GPU-", "MIG-"))):
        raise ValueError("Select one GPU, e.g. --gpus 0")
    return gpu


def detect_gpu(gpu: str) -> float:
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError(
            "Selected GPU unavailable. Check CUDA_VISIBLE_DEVICES and the CUDA driver."
        )
    device = torch.cuda.get_device_properties(0)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(f"GPU {gpu} needs native BF16 support")
    size_gib = device.total_memory / 2**30
    print(f"[GPU  ] {gpu} | {device.name} | {size_gib:.1f} GiB | BF16")
    return size_gib


def tier_for(size_gib: float) -> str:
    for tier in sorted(CONFIG["hardware"], key=int, reverse=True):
        if size_gib >= int(tier) * 0.94:
            return tier
    raise ValueError("No BF16 training preset below the 40 GB class")


def check_model(model: Path, preview: bool) -> None:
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
        if not cfg.is_file():
            raise ValueError(f"Missing model config in {model}")
        index = model / "model.safetensors.index.json"
        shards = (
            set(json.loads(index.read_bytes())["weight_map"].values())
            if index.exists()
            else {"model.safetensors"}
        )
        if not shards or not all((model / shard).is_file() for shard in shards):
            raise ValueError("Missing model weights")


def grpo_overrides(
    stage: str,
    grpo_micro_batch: int = 0,
    grpo_rank: int = 0,
    pilot_steps: int = 0,
    grpo_lr: str = "",
    grpo_beta: str = "",
) -> GrpoOverrides:
    choices = {
        "grpo_micro_batch": (grpo_micro_batch, (1, 2, 4, 8)),
        "grpo_rank": (grpo_rank, (32, 64)),
        "pilot_steps": (pilot_steps, (30, 50, 100)),
    }
    if pilot_steps and stage != "pilot":
        raise ValueError("--pilot-steps requires pilot")
    for key, (value, allowed) in choices.items():
        if value and value not in allowed:
            raise ValueError(f"--{key.replace('_', '-')} must be one of {allowed}")
    result: GrpoOverrides = {}
    if grpo_micro_batch:
        result["grpo_micro_batch"] = grpo_micro_batch
    if grpo_rank:
        result["grpo_rank"] = grpo_rank
    if pilot_steps:
        result["pilot_steps"] = pilot_steps
    lr_text = str(grpo_lr).strip()
    if lr_text:
        try:
            lr_val = float(lr_text)
        except ValueError as exc:
            raise ValueError("--grpo-lr must be a valid finite number in (0, 1e-3]") from exc
        if not (math.isfinite(lr_val) and 0 < lr_val <= 1e-3):
            raise ValueError("--grpo-lr must be finite and in (0, 1e-3]")
        result["grpo_lr"] = lr_text
    beta_text = str(grpo_beta).strip()
    if beta_text:
        try:
            beta_val = float(beta_text)
        except ValueError as exc:
            raise ValueError("--grpo-beta must be a valid finite number in [0, 1]") from exc
        if not (math.isfinite(beta_val) and 0.0 <= beta_val <= 1.0):
            raise ValueError("--grpo-beta must be finite and in [0, 1]")
        result["grpo_beta"] = beta_text
    return result


def generation_batch(micro: int, resample: bool) -> int:
    size = CONFIG["generation_batch_by_micro"][str(min(micro, 4))]
    return CONFIG["grpo"]["num_generations"] if resample else size


def build_plan(
    stage: str,
    tier: str,
    model: str | Path,
    run_dir: Path,
    phase: str,
    examples: int | None = None,
    *,
    micro_batch: int | None = None,
    resample: bool = False,
    isolated_size: int | None = None,
    overrides: GrpoOverrides | None = None,
    engine: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from rlmtc.train.checkpoint import record_settings

    if examples is None:
        examples = sum((SMOKE_QUOTAS if stage == "smoke" else QUOTAS).values())
    model_path = Path(model).resolve()
    check_planner_path(model_path)
    split, steps, save_steps = CONFIG["stages"][stage]
    resolved_engine = resolve_engine(engine)
    args: dict[str, Any] = dict(CONFIG["base"], **CONFIG[phase])
    if phase == "grpo":
        args["use_vllm"] = "true" if resolved_engine == "vllm" else "false"
        if resolved_engine == "vllm":
            args.update(CONFIG["vllm"])
    base_micro = micro_batch or CONFIG["default_micro_batch"]
    micro = base_micro
    if phase == "grpo" and overrides:
        if (override_micro := overrides.get("grpo_micro_batch")) is not None:
            micro = override_micro
        if (override_steps := overrides.get("pilot_steps")) is not None:
            steps = override_steps
        if (rank := overrides.get("grpo_rank")) is not None:
            args.update(lora_rank=rank, lora_alpha=2 * rank)
        if (lr := overrides.get("grpo_lr")) is not None:
            args["learning_rate"] = lr
        if (beta := overrides.get("grpo_beta")) is not None:
            args["beta"] = beta
    effective_batch = args.pop("effective_batch_size")
    if phase == "grpo" and stage == "smoke":
        effective_batch = 32
    if effective_batch % micro:
        raise ValueError("Micro batch must divide the effective batch")
    args.update(
        per_device_train_batch_size=str(micro),
        gradient_accumulation_steps=effective_batch // micro,
    )
    if phase == "sft":
        steps = math.ceil(examples / effective_batch)
        args["save_steps"] = math.ceil(steps / 2)
    else:
        if stage == "full" and isolated_size is not None:
            steps, remainder = divmod(isolated_size * args["num_generations"], effective_batch)
            if remainder:
                raise ValueError("Isolated training data needs complete updates")
        args.update(max_steps=steps, save_steps=save_steps)
        gen_size = generation_batch(micro, resample)
        if (
            gen_size % args["num_generations"]
            or gen_size % micro
            or effective_batch % gen_size
        ):
            raise ValueError("Generation batches must contain complete groups and divide an update")
        args["generation_batch_size"] = gen_size
        if resample:
            args.update(dynamic_sample="true", max_resample_times=1)
    args.update(
        model=model_path,
        external_plugins=PLUGIN_PATH,
        dataset=run_dir / "prepared" / f"{phase}.jsonl",
        output_dir=run_dir / phase,
    )
    tokens = int(os.getenv("IMAGE_MAX_TOKEN_NUM", CONFIG["hardware"][tier]))
    if not 1 <= tokens <= CONFIG["hardware"][tier]:
        raise ValueError(
            f"IMAGE_MAX_TOKEN_NUM must be in 1..{CONFIG['hardware'][tier]}"
        )
    meta: dict[str, Any] = {
        "profile": f"sft-grpo-1x{tier}",
        "phase": phase,
        "stage": stage,
        "split": "sft" if phase == "sft" else split,
        "gpus": 1,
        "memory_tier": int(tier),
        "image_tokens": tokens,
        "steps": steps,
        "sft_examples": examples,
        "engine": resolved_engine,
    }
    if overrides:
        meta.update(grpo_overrides=overrides, base_micro_batch=base_micro)
    record_settings(args, meta)
    return args, meta


def build_command(phase: str, args: dict[str, Any]) -> list[str]:
    return [
        "swift",
        "sft" if phase == "sft" else "rlhf",
        *[item for key, value in args.items() for item in (f"--{key}", str(value))],
    ]


def adapter_identity(path: Path, step: int) -> dict[str, str]:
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


def prepare_data(
    data_dir: Path,
    prepared_dir: Path,
    split: str,
    smoke: bool,
    imported_examples: int | None = None,
    *,
    skip_sft: bool = False,
) -> int:
    """Resolve portable image paths into a run-local prepared directory."""
    data_dir = data_dir.resolve()
    prepared_dir.mkdir(parents=True, exist_ok=True)
    if prepared_dir.resolve() == data_dir:
        raise ValueError("Prepared directory must be separate from the dataset")

    def localize(row: dict[str, Any]) -> str:
        paths = []
        for name in row["images"]:
            path = Path(name)
            if path.parent not in (Path("images"), Path("edits")) or path.name == "..":
                raise ValueError(f"Invalid training image path: {name}")
            paths.append(str(data_dir / path))
        row["images"] = paths
        return json.dumps(row, ensure_ascii=False)

    seen: set[str] = set()
    with (
        (data_dir / f"{split}.jsonl").open(encoding="utf-8") as src,
        (prepared_dir / "grpo.jsonl").open("w", encoding="utf-8") as dst,
    ):
        for index, line in enumerate(src):
            if smoke and index == 31:
                break
            record = json.loads(line)
            if record["record_id"] in seen:
                raise ValueError(f"Duplicate GRPO record: {record['record_id']}")
            seen.add(record["record_id"])
            print(localize(record), file=dst)
    if len(seen) != (31 if smoke else 4920):
        raise ValueError(f"Unexpected GRPO row count: {len(seen)}")
    if skip_sft:
        return 0
    if imported_examples:
        return imported_examples

    counts: Counter[str] = Counter()
    quotas = SMOKE_QUOTAS if smoke else QUOTAS
    with (
        (data_dir / "sft.jsonl").open(encoding="utf-8") as src,
        (data_dir / "manifest.jsonl").open(encoding="utf-8") as index_file,
        (prepared_dir / "sft.jsonl").open("w", encoding="utf-8") as dst,
        (prepared_dir / "manifest.jsonl").open("w", encoding="utf-8") as manifest_file,
    ):
        for line, info in zip(src, index_file, strict=True):
            row, meta = json.loads(line), json.loads(info)
            tool = meta["action"]
            if row["images"][0] != meta["image"]:
                raise ValueError(f"SFT manifest mismatch: {meta['id']}")
            if smoke and (meta["origin"] != "reviewed" or counts[tool] >= quotas[tool]):
                continue
            print(localize(row), file=dst)
            manifest_file.write(info)
            counts[tool] += 1
    if dict(counts) != quotas:
        raise ValueError(f"Unexpected SFT distribution: {counts}")
    return sum(counts.values())


def filter_grpo(
    prepared_dir: Path,
    data_dir: Path,
    manifest: Path,
    expected_digest: str,
    multiple: int,
) -> tuple[int, int]:
    """Exclude every question sharing an image with SFT demonstrations."""
    if fingerprint(manifest) != expected_digest:
        raise ValueError("SFT manifest differs from the recorded demonstrations")
    excluded = {
        str((data_dir / json.loads(line)["image"]).resolve())
        for line in manifest.read_bytes().splitlines()
    }
    if not excluded:
        raise ValueError("Missing SFT demonstration images")
    path = prepared_dir / "grpo.jsonl"
    lines = [
        line
        for line in path.read_bytes().splitlines()
        if json.loads(line)["images"][0] not in excluded
    ]
    return complete_groups(path, lines, multiple)


def complete_groups(path: Path, lines: list[bytes], multiple: int) -> tuple[int, int]:
    if len(lines) < multiple:
        raise ValueError("Insufficient GRPO questions")
    padding = -len(lines) % multiple
    if padding:
        lines = lines + random.Random(42).sample(lines, padding)
    path.write_bytes(b"\n".join(lines) + b"\n")
    print(f"[DATA ] GRPO | unique={len(lines) - padding} | padding={padding}")
    return len(lines), padding


def batch_options(
    profile: dict[str, Any],
    micro_batch: int | None,
    isolate_sft: bool,
    resample: bool,
    overrides: GrpoOverrides | None = None,
    engine: str | None = None,
    from_base: bool = False,
) -> BatchOptions:
    saved = profile.get("base_micro_batch") or profile.get("training", {}).get(
        "per_device_train_batch_size"
    )
    previous: GrpoOverrides = profile.get("grpo_overrides", {})
    if saved and any(previous.get(key) != value for key, value in (overrides or {}).items()):
        raise ValueError("Resume mismatch: GRPO options. Use --init-from-sft for a new experiment.")
    if saved and micro_batch and int(saved) != micro_batch:
        raise ValueError("Resume mismatch: per_device_train_batch_size")
    saved_from_base = bool(profile.get("from_base", False))
    if ("from_base" in profile or "phase" in profile) and from_base and not saved_from_base:
        raise ValueError("Resume mismatch: from_base")
    return BatchOptions(
        engine=resolve_engine(engine, profile),
        micro_batch=micro_batch or int(saved or CONFIG["default_micro_batch"]),
        overrides=previous or overrides or {},
        isolate_sft=isolate_sft or profile.get("isolate_sft", False),
        resample=resample or profile.get("resample", False),
        from_base=from_base or saved_from_base,
    )
