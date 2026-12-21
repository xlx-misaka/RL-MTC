"""Compare the effective training settings before restoring optimizer state."""

import hashlib
import json
from pathlib import Path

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
            recorded = json.loads((folder / "complete.json").read_bytes())
            if recorded != checkpoint_sizes(folder):
                raise ValueError("Checkpoint size mismatch")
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
