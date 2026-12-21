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
