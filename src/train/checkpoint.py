"""Compare the effective training settings before restoring optimizer state."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

if TYPE_CHECKING:
    from torch.nn import Module

_Model = TypeVar("_Model", bound="Module")

LOCAL_KEYS = {
    "model",
    "adapters",
    "output_dir",
    "dataset",
    "external_plugins",
    "resume_from_checkpoint",
}


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_identity(model):
    revision = model / ".modal_revision.txt"
    files = sorted(
        p
        for p in model.iterdir()
        if p.is_file()
        and p.suffix in {".safetensors", ".json", ".jinja", ".txt"}
        and p != revision
    )
    return {
        "name": model.name,
        "revision": revision.read_text(encoding="utf-8").strip()
        if revision.exists()
        else None,
        "sha256": {p.name: fingerprint(p) for p in files},
    }


def record_settings(args, meta):
    meta["training"] = {
        key: value for key, value in args.items() if key not in LOCAL_KEYS
    }
    meta["reward_sha256"] = fingerprint(Path(__file__).with_name("refocus_plugin.py"))


def validate_resume(checkpoint, meta):
    if not (checkpoint / "trainer_state.json").is_file():
        raise ValueError("RESUME must point to a Swift training checkpoint")
    profile = checkpoint.parent / "profile.json"
    saved = json.loads(profile.read_text(encoding="utf-8")) if profile.exists() else {}
    missing = set(meta) - set(saved)
    if missing:
        raise ValueError(f"Incomplete profile ({', '.join(sorted(missing))}).")
    changed = [
        k for k in meta if k != "training" and k in saved and saved[k] != meta[k]
    ]
    if "training" in saved:
        before, after = saved["training"], meta["training"]
        changed.extend(
            key for key in set(before) | set(after) if before.get(key) != after.get(key)
        )
    if changed:
        raise ValueError(f"Resume mismatch: {', '.join(sorted(changed))}")


# The single-GPU Swift trainer writes these before invoking on_save.
RESUME_FILES = (
    "adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
    "optimizer.pt", "scheduler.pt", "rng_state.pth", "args.json",
)


def checkpoint_sizes(folder):
    sizes = {name: (folder / name).stat().st_size for name in RESUME_FILES}
    if not all(sizes.values()):
        raise ValueError(f"Empty checkpoint file in {folder}")
    return sizes


def mark_saved(folder):
    """Publish only after Trainer has closed the model and optimizer files."""
    temp = folder / ".complete.tmp"
    temp.write_text(json.dumps(checkpoint_sizes(folder)), encoding="utf-8")
    temp.replace(folder / "complete.json")


def submission_runs(base, job):
    # Old runs embedded the full submission ID in the directory name.
    yield from base.glob(f"4b-1x*-{job}-*")
    for path in base.glob("*/run.json"):
        try:
            info = json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError) as exc:
            print(f"[SKIP ] Invalid run metadata {path}: {exc}", flush=True)
            continue
        if isinstance(info, dict) and info.get("job_id") == job:
            yield path.parent


def verify_resume_files(folder):
    try:
        recorded = json.loads((folder / "complete.json").read_bytes())
        if recorded != checkpoint_sizes(folder):
            raise ValueError("Checkpoint size mismatch")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Incomplete training checkpoint {folder}: {exc}") from exc


def latest_saved(base, job):
    """Select by phase and step across attempts of this submission only."""
    if len(job) != 32 or any(c not in "0123456789abcdef" for c in job):
        raise ValueError("Invalid training submission ID")
    candidates = []
    for run in submission_runs(base, job):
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


def merged_inventory(folder):
    """Check the files needed by both Swift and the local evaluation loader."""
    index = folder / "model.safetensors.index.json"
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"}
    if index.is_file():
        shards = set(json.loads(index.read_bytes())["weight_map"].values())
        if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
            raise ValueError("Invalid merged model index")
        required.update(shards, {index.name})
    else:
        required.add("model.safetensors")
    sizes = {p.name: p.stat().st_size for p in folder.iterdir() if p.is_file() and p.name != ".merged.json"}
    if not required.issubset(sizes) or not all(sizes[name] for name in required):
        raise ValueError(f"Incomplete merged model: {folder}")
    return sizes


def merged_ready(folder, expected):
    try:
        marker = json.loads((folder / ".merged.json").read_bytes())
        return marker == {**expected, "files": merged_inventory(folder)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def merge_adapter(model: _Model, adapter: str | Path) -> _Model:
    """PEFT delegates merge_and_unload to the active tuner at runtime."""
    from peft import PeftModel

    wrapped = PeftModel.from_pretrained(model, adapter)
    merge = getattr(wrapped, "merge_and_unload", None)
    if not callable(merge):
        raise TypeError(f"Adapter does not support merging: {adapter}")
    merged = merge()
    if not isinstance(merged, type(model)):
        raise TypeError(f"Unexpected merged model type: {type(merged).__name__}")
    return cast(_Model, merged)


def sft_weights(folder):
    return {
        "weights": fingerprint(folder / "adapter_model.safetensors"),
        "config": fingerprint(folder / "adapter_config.json"),
    }


def write_adapter_manifest(folder, profile):
    if not profile.get("sft_merged"):
        return
    fields = ("phase", "base_model", "sft_identity", "sft_checkpoint", "sft_merged", "image_tokens")
    manifest = {key: profile[key] for key in fields}
    manifest["format_version"] = 2
    temp = folder / ".model_manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(folder / "model_manifest.json")


def adapter_profile(adapter):
    folder = Path(adapter)
    manifest = folder / "model_manifest.json"
    if manifest.is_file():
        info = json.loads(manifest.read_bytes())
        if (
            not isinstance(info, dict)
            or info.get("format_version") != 2
            or info.get("phase") != "grpo"
            or not all(info.get(k) for k in (
                "base_model", "sft_checkpoint", "sft_identity", "sft_merged", "image_tokens"
            ))
        ):
            raise ValueError(f"Invalid GRPO model manifest in {folder}")
        return info
    profile = folder.parent / "profile.json"
    info = json.loads(profile.read_bytes()) if profile.is_file() else {}
    config = folder / "adapter_config.json"
    if not info.get("sft_merged") and config.is_file():
        base = json.loads(config.read_bytes()).get("base_model_name_or_path")
        if base and Path(base).name == "merged":
            raise ValueError("Missing GRPO model_manifest.json or parent profile.json for merged SFT")
    return info
