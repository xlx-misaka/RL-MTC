"""Checkpoint integrity verification, resume validation, and SFT merging."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from torch.nn import Module

_Model = TypeVar("_Model", bound="Module")

LOCAL_KEYS = frozenset(
    {
        "model",
        "adapters",
        "output_dir",
        "dataset",
        "external_plugins",
        "resume_from_checkpoint",
    }
)
RESUME_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "args.json",
)


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_identity(model_dir: Path) -> dict[str, Any]:
    revision = model_dir / ".modal_revision.txt"
    files = sorted(
        path
        for path in model_dir.iterdir()
        if path.is_file()
        and path.suffix in {".safetensors", ".json", ".jinja", ".txt"}
        and path != revision
    )
    return {
        "name": model_dir.name,
        "revision": revision.read_text(encoding="utf-8").strip()
        if revision.exists()
        else None,
        "sha256": {path.name: fingerprint(path) for path in files},
    }


def record_settings(args: dict[str, Any], meta: dict[str, Any]) -> None:
    meta["training"] = {
        key: value for key, value in args.items() if key not in LOCAL_KEYS
    }
    meta["reward_sha256"] = fingerprint(Path(__file__).with_name("plugin.py"))


def validate_resume(checkpoint: Path, meta: dict[str, Any]) -> None:
    if not (checkpoint / "trainer_state.json").is_file():
        raise ValueError("resume_from must point to a Swift training checkpoint")
    profile_path = checkpoint.parent / "profile.json"
    saved = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else {}
    missing = set(meta) - set(saved)
    if missing:
        raise ValueError(f"Incomplete profile ({', '.join(sorted(missing))}).")
    changed = [
        key for key in meta if key != "training" and key in saved and saved[key] != meta[key]
    ]
    if "training" in saved:
        before, after = saved["training"], meta["training"]
        changed.extend(
            key for key in set(before) | set(after) if before.get(key) != after.get(key)
        )
    if changed:
        raise ValueError(f"Resume mismatch: {', '.join(sorted(changed))}")


def checkpoint_sizes(folder: Path) -> dict[str, int]:
    sizes = {name: (folder / name).stat().st_size for name in RESUME_FILES}
    if not all(sizes.values()):
        raise ValueError(f"Empty checkpoint file in {folder}")
    return sizes


def mark_saved(folder: Path) -> None:
    """Publish completion marker only after Trainer closes model and optimizer files."""
    temp = folder / ".complete.tmp"
    temp.write_text(json.dumps(checkpoint_sizes(folder)), encoding="utf-8")
    temp.replace(folder / "complete.json")


def submission_runs(base: Path, job_id: str):
    for path in base.glob("*/run.json"):
        try:
            info = json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError) as exc:
            print(f"[SKIP ] Invalid run metadata {path}: {exc}", flush=True)
            continue
        if isinstance(info, dict) and info.get("job_id") == job_id:
            yield path.parent


def verify_resume_files(folder: Path) -> None:
    try:
        recorded = json.loads((folder / "complete.json").read_bytes())
        if recorded != checkpoint_sizes(folder):
            raise ValueError("Checkpoint size mismatch")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Incomplete training checkpoint {folder}: {exc}") from exc


def latest_saved(base: Path, job_id: str) -> tuple[Path | None, dict[str, Any] | None]:
    """Select the latest complete checkpoint across retries of this submission only."""
    if len(job_id) != 32 or any(ch not in "0123456789abcdef" for ch in job_id):
        raise ValueError("Invalid training submission ID")
    candidates: list[tuple[bool, int, Path]] = []
    for run in submission_runs(base, job_id):
        for phase in ("sft", "grpo"):
            for folder in (run / phase).glob("checkpoint-*"):
                step = folder.name.removeprefix("checkpoint-")
                if step.isdecimal():
                    candidates.append((phase == "grpo", int(step), folder))
    for _, step, folder in sorted(candidates, reverse=True):
        try:
            verify_resume_files(folder)
            state = json.loads((folder / "trainer_state.json").read_bytes())
            profile = json.loads((folder.parent / "profile.json").read_bytes())
            if (
                state["global_step"] != step
                or not 0 < step <= state["max_steps"]
                or state["max_steps"] != profile["steps"]
                or profile["phase"] != folder.parent.name
                or profile["stage"] != base.name
            ):
                raise ValueError("Inconsistent trainer state")
            return folder, profile
        except (FileNotFoundError, ValueError, TypeError, KeyError) as exc:
            print(f"[SKIP ] Incomplete checkpoint {folder}: {exc}", flush=True)
    return None, None


def merged_inventory(folder: Path) -> dict[str, int]:
    """Check the files required by both ms-swift and local evaluation."""
    index = folder / "model.safetensors.index.json"
    required = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
    }
    if index.is_file():
        shards = set(json.loads(index.read_bytes())["weight_map"].values())
        if not shards or any(Path(shard).name != shard or not shard.endswith(".safetensors") for shard in shards):
            raise ValueError("Invalid merged model index")
        required.update(shards, {index.name})
    else:
        required.add("model.safetensors")
    sizes = {
        path.name: path.stat().st_size
        for path in folder.iterdir()
        if path.is_file() and path.name != ".merged.json"
    }
    if not required.issubset(sizes) or not all(sizes[name] for name in required):
        raise ValueError(f"Incomplete merged model: {folder}")
    return sizes


def merged_ready(folder: Path, expected: dict[str, Any]) -> bool:
    try:
        marker = json.loads((folder / ".merged.json").read_bytes())
        return marker == {**expected, "files": merged_inventory(folder)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def merge_adapter(model: _Model, adapter: str | Path) -> _Model:
    """Merge a PEFT LoRA adapter into the base model in place."""
    from peft import PeftModel

    wrapped = PeftModel.from_pretrained(model, adapter)
    merge = getattr(wrapped, "merge_and_unload", None)
    if not callable(merge):
        raise TypeError(f"Adapter does not support merging: {adapter}")
    merged = merge()
    if not isinstance(merged, type(model)):
        raise TypeError(f"Unexpected merged model type: {type(merged).__name__}")
    return cast(_Model, merged)


def sft_weights(folder: Path) -> dict[str, str]:
    return {
        "weights": fingerprint(folder / "adapter_model.safetensors"),
        "config": fingerprint(folder / "adapter_config.json"),
    }


def write_adapter_manifest(folder: Path, profile: dict[str, Any]) -> None:
    if not profile.get("sft_merged"):
        return
    fields = ("phase", "base_model", "sft_identity", "sft_checkpoint", "sft_merged", "image_tokens")
    manifest = {key: profile[key] for key in fields}
    manifest["format_version"] = 2
    temp = folder / ".model_manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(folder / "model_manifest.json")


def adapter_profile(adapter: str | Path) -> dict[str, Any]:
    folder = Path(adapter)
    manifest = folder / "model_manifest.json"
    if manifest.is_file():
        info = json.loads(manifest.read_bytes())
        required = ("base_model", "sft_checkpoint", "sft_identity", "sft_merged", "image_tokens")
        if (
            not isinstance(info, dict)
            or info.get("format_version") != 2
            or info.get("phase") != "grpo"
            or not all(info.get(key) for key in required)
        ):
            raise ValueError(f"Invalid GRPO model manifest in {folder}")
        return info
    profile = folder.parent / "profile.json"
    info = json.loads(profile.read_bytes()) if profile.is_file() else {}
    config = folder / "adapter_config.json"
    if not info.get("sft_merged") and config.is_file():
        base = json.loads(config.read_bytes()).get("base_model_name_or_path")
        if base and Path(base).name == "merged":
            raise ValueError(
                "Missing GRPO model_manifest.json or parent profile.json for merged SFT"
            )
    return info
