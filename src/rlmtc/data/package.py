"""Runtime file manifest, dataset archiving, and portable AutoDL kit builder."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

EVAL_SETS = ("chart_test", "chart_val", "table_test", "table_val")
SPLITS = (*EVAL_SETS, "grpo", "sft", "manifest")

RUNTIME_FILES = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "configs/model_manifest_8b.json",
        "configs/review.json",
        "configs/table_val.json",
        "configs/training.json",
        "configs/visual_review.jsonl",
        "configs/warehouse_prompts.json",
        "scripts/check_dataset.py",
        "scripts/check_weights.py",
        "scripts/smoke_cpu_step.py",
        "scripts/smoke_turn.py",
        "scripts/train.sh",
        "src/rlmtc/__init__.py",
        "src/rlmtc/config.py",
        "src/rlmtc/cloud/__init__.py",
        "src/rlmtc/cloud/modal_app.py",
        "src/rlmtc/data/__init__.py",
        "src/rlmtc/data/build.py",
        "src/rlmtc/data/cot.py",
        "src/rlmtc/data/demos.py",
        "src/rlmtc/data/fetch.py",
        "src/rlmtc/data/package.py",
        "src/rlmtc/data/teacher.py",
        "src/rlmtc/demo/__init__.py",
        "src/rlmtc/demo/server.py",
        "src/rlmtc/demo/static/index.html",
        "src/rlmtc/demo/store.py",
        "src/rlmtc/demo/warehouse_sim.py",
        "src/rlmtc/eval/__init__.py",
        "src/rlmtc/eval/collab.py",
        "src/rlmtc/eval/compare.py",
        "src/rlmtc/eval/inference.py",
        "src/rlmtc/eval/single.py",
        "src/rlmtc/eval/state.py",
        "src/rlmtc/eval/validate.py",
        "src/rlmtc/models/__init__.py",
        "src/rlmtc/models/download.py",
        "src/rlmtc/tools/__init__.py",
        "src/rlmtc/tools/visual.py",
        "src/rlmtc/train/__init__.py",
        "src/rlmtc/train/checkpoint.py",
        "src/rlmtc/train/monitor.py",
        "src/rlmtc/train/planner.py",
        "src/rlmtc/train/plugin.py",
        "src/rlmtc/train/runner.py",
        "src/rlmtc/warehouse/__init__.py",
        "src/rlmtc/warehouse/backends.py",
        "src/rlmtc/warehouse/checks.py",
        "src/rlmtc/warehouse/library.py",
        "src/rlmtc/warehouse/pipeline.py",
    }
)
SOURCE_DIRS = frozenset(
    parent.as_posix()
    for name in RUNTIME_FILES
    for parent in Path(name).parents
    if parent != Path(".")
)
KIT_DOCS = frozenset(
    {
        "LICENSE",
        "README.md",
        ".python-version",
        "docs/architecture.md",
        "docs/data.md",
        "docs/experiments.md",
        "docs/operations.md",
        "docs/warehouse.md",
    }
)
KIT_FILES = sorted(RUNTIME_FILES | KIT_DOCS)

DIST_DIR = Path("dist")
KIT_PATH = DIST_DIR / "rlmtc-kit.tar"
PACKED_DATA = "data/vtool_autodl.tar"


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name in KIT_FILES:
        path = Path(name)
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked source: {name}")
        hashes[name] = digest_file(path)
    return hashes


def _git(*args: str) -> str | None:
    if not shutil.which("git") or not Path(".git").exists():
        return None
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def package_data(target: Path, folder: Path = Path("data/vtool")) -> None:
    """Validate splits and archive referenced original and edited images."""

    def load_rows(split: str) -> list[dict]:
        with (folder / f"{split}.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        if not records:
            raise ValueError(f"Empty split: {split}")
        return records

    def image_set(records: list[dict]) -> set[str]:
        return {row["images"][0] for row in records}

    pool = load_rows("grpo")
    demos = load_rows("sft")
    manifest = load_rows("manifest")
    if len(pool) != 4920 or len(demos) != 2000 or len(manifest) != len(demos):
        raise ValueError("Unexpected curated dataset size")
    training = image_set(pool)
    evaluation = set().union(*(image_set(load_rows(split)) for split in EVAL_SETS))
    if training & evaluation:
        raise ValueError("Training and evaluation images overlap")
    for demo, meta in zip(demos, manifest, strict=True):
        if demo["images"][0] != meta["image"] or meta["image"] not in training:
            raise ValueError("SFT manifest mismatch")
    edits = {path for row in demos for path in row["images"][1:]}
    if any(Path(path).parent != Path("edits") for path in edits):
        raise ValueError("Invalid SFT edit path")
    paths = sorted(training | evaluation | edits)
    for name in paths:
        path = folder / name
        if (
            Path(name).parent != Path("edits" if name in edits else "images")
            or not path.is_file()
            or path.is_symlink()
            or path.parent.is_symlink()
        ):
            raise ValueError(f"Missing or invalid image: {name}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w") as tar:
        for split in SPLITS:
            tar.add(folder / f"{split}.jsonl", f"{split}.jsonl")
        for name in paths:
            tar.add(folder / name, Path(name).as_posix())
        tar.add("docs/data.md", "README.md")
    print(f"{len(paths)} image files")


def build_kit() -> None:
    """Build dist/rlmtc-kit.tar with embedded data archive and SHA-256 manifest."""
    hashes = source_hashes()
    status = _git("status", "--porcelain")
    info = {
        "version": tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]["version"],
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "sha256": hashes,
    }
    DIST_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST_DIR) as tmp:
        data_archive = Path(tmp) / "vtool_autodl.tar"
        package_data(data_archive)
        hashes[PACKED_DATA] = digest_file(data_archive)
        payload = json.dumps(info, indent=2).encode() + b"\n"
        staged = Path(tmp) / KIT_PATH.name
        with tarfile.open(staged, "w") as tar:
            for name in KIT_FILES:
                tar.add(name, arcname=name, recursive=False)
            tar.add(data_archive, arcname=PACKED_DATA)
            header = tarfile.TarInfo("manifest.json")
            header.size = len(payload)
            tar.addfile(header, io.BytesIO(payload))
        checksum = staged.with_suffix(".tar.sha256")
        checksum.write_text(f"{digest_file(staged)}  {KIT_PATH.name}\n", encoding="ascii")
        check_kit(staged)
        staged.replace(KIT_PATH)
        checksum.replace(KIT_PATH.with_suffix(".tar.sha256"))


def _extract_member(tar: tarfile.TarFile, name: str):
    stream = tar.extractfile(name)
    if stream is None:
        raise ValueError(f"Missing archive member: {name}")
    return stream


def check_kit(path: Path = KIT_PATH) -> None:
    """Verify kit checksum, members, source hashes, and embedded data archive."""
    expected_sum = path.with_suffix(".tar.sha256").read_text(encoding="ascii").split()[0]
    if expected_sum != digest_file(path):
        raise ValueError("Kit checksum mismatch")
    with tarfile.open(path) as tar:
        if tar.getnames() != KIT_FILES + [PACKED_DATA, "manifest.json"] or not all(
            member.isfile() for member in tar
        ):
            raise ValueError("Unexpected archive contents. Rebuild the kit.")
        with _extract_member(tar, "manifest.json") as stream:
            hashes = json.load(stream)["sha256"]
        for name, expected in source_hashes().items():
            with _extract_member(tar, name) as src:
                if (
                    hashes[name] != expected
                    or hashlib.sha256(src.read()).hexdigest() != expected
                ):
                    raise ValueError(f"Outdated kit: {name}")
        with _extract_member(tar, PACKED_DATA) as stream:
            hasher = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
            if hasher.hexdigest() != hashes[PACKED_DATA]:
                raise ValueError("Embedded data package checksum mismatch")
    print(f"{KIT_PATH}: OK ({len(KIT_FILES)} source files)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Verify dist/rlmtc-kit.tar")
    group.add_argument("--data-only", action="store_true", help="Build dist/vtool_autodl.tar only")
    args = parser.parse_args()
    if args.check:
        check_kit(KIT_PATH)
    elif args.data_only:
        package_data(DIST_DIR / "vtool_autodl.tar")
    else:
        build_kit()


if __name__ == "__main__":
    main()
