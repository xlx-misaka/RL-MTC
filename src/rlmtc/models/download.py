"""Unified downloader and verifier for Qwen3-VL-4B (planner) and 8B (reader)."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from rlmtc import CONFIG_DIR
from rlmtc.config import PLANNER

CHUNK_BYTES = 16 * 1024**2
REPO_4B = "Qwen/Qwen3-VL-4B-Instruct"
REPO_8B = "Qwen/Qwen3-VL-8B-Instruct"


def download_4b(
    directory: Path = Path(PLANNER),
    revision: str = "",
    workers: int = 8,
) -> None:
    """Download one immutable 4B revision and reuse it on subsequent invocations."""
    from huggingface_hub import HfApi, snapshot_download

    marker = directory / ".modal_revision.txt"
    previous = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
    sha = HfApi().model_info(repo_id=REPO_4B, revision=revision or previous).sha
    if not sha:
        raise RuntimeError("Missing resolved 4B revision")
    if previous and previous != sha:
        raise ValueError("Use a separate --directory for a different revision")
    snapshot_download(
        repo_id=REPO_4B,
        local_dir=str(directory),
        revision=sha,
        max_workers=workers,
    )
    marker.write_text(sha + "\n", encoding="utf-8")
    print(f"[MODEL] {REPO_4B} @ {sha} -> {directory}", flush=True)


def _check_manifest_file(path: Path, spec: dict[str, Any]) -> bool:
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    if "lfs" in spec:
        hasher = hashlib.sha256()
        expected = spec["lfs"]["sha256"]
    else:
        hasher = hashlib.sha1(f"blob {spec['size']}\0".encode())
        expected = spec["blobId"]
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024**2), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == expected


def _download_chunk(job: tuple[dict[str, Any], int, Path, str]) -> None:
    spec, offset, part, revision = job
    length = min(spec["size"] - offset, CHUNK_BYTES)
    if part.exists() and part.stat().st_size == length:
        return
    temp = part.with_name(part.name + ".tmp")
    url = f"https://huggingface.co/{REPO_8B}/resolve/{revision}/{spec['rfilename']}"
    for attempt in range(30):
        pos = temp.stat().st_size if temp.exists() and spec["size"] > CHUNK_BYTES else 0
        if pos == length:
            temp.replace(part)
            return
        partial = part.with_name(part.name + ".more")
        cmd = [
            "curl",
            "--connect-timeout",
            "20",
            "--max-time",
            "240",
            "--speed-limit",
            "12000",
            "--speed-time",
            "50",
            "-fsSL",
            "--max-filesize",
            str(length - pos),
            "-o",
            str(partial),
            "-w",
            "%{http_code}",
        ]
        if spec["size"] > CHUNK_BYTES:
            cmd += ["--range", f"{offset + pos}-{offset + length - 1}"]
        result = subprocess.run(cmd + [url], capture_output=True, check=False)
        if (
            result.stdout == b"206"
            and partial.is_file()
            and 0 < partial.stat().st_size <= length - pos
        ):
            with temp.open("ab") as dest:
                dest.write(partial.read_bytes())
            partial.unlink()
        elif (
            result.returncode == 0
            and result.stdout == b"200"
            and pos == 0
            and partial.stat().st_size == length
        ):
            partial.replace(temp)
        if temp.is_file() and temp.stat().st_size == length:
            temp.replace(part)
            return
        if attempt in (1, 5):
            print(f"retry {part.name} {result.stderr.decode()[:100]}", flush=True)
        time.sleep(min(15, 2**attempt) + random.random())
    raise RuntimeError(f"Failed downloading chunk: {part}")


def download_8b(
    root: Path = Path("models"),
    verify_only: bool = False,
    workers: int = 16,
    manifest_path: Path | None = None,
) -> None:
    """Download and verify the pinned 8B reader checkpoint using curl and stdlib."""
    target_manifest = manifest_path or (CONFIG_DIR / "model_manifest_8b.json")
    manifest = json.loads(target_manifest.read_bytes())
    revision = manifest["sha"]
    dest = root / REPO_8B.split("/")[-1]
    cache = root / f".chunks-{revision}"
    dest.mkdir(exist_ok=True, parents=True)
    if not verify_only:
        cache.mkdir(exist_ok=True)
    files = sorted(manifest["siblings"], key=lambda item: item["size"])
    with concurrent.futures.ThreadPoolExecutor(workers) as executor:
        waiting: dict[Path, list[tuple[dict[str, Any], int, Path, str]]] = {}
        for spec in files:
            target = dest / spec["rfilename"]
            if _check_manifest_file(target, spec):
                print(f"verified {target.name}", flush=True)
                continue
            if verify_only or target.exists():
                raise RuntimeError(f"Absent or invalid file: {target}")
            waiting[target] = [
                (spec, offset, cache / f"{target.name}-{offset:012}", revision)
                for offset in range(0, spec["size"], CHUNK_BYTES)
            ]
        futures = {
            target: [executor.submit(_download_chunk, job) for job in jobs]
            for target, jobs in waiting.items()
        }
        for target, jobs in waiting.items():
            for future in futures[target]:
                future.result()
            merged = cache / f"{target.name}.download"
            with merged.open("wb") as out:
                for _, _, part, _ in jobs:
                    out.write(part.read_bytes())
            if not _check_manifest_file(merged, jobs[0][0]):
                raise RuntimeError(f"Hash mismatch for {target.name}")
            merged.replace(target)
            for _, _, part, _ in jobs:
                part.unlink()
            print(f"verified {target.name}", flush=True)
    index = json.loads((dest / "model.safetensors.index.json").read_bytes())["weight_map"]
    found: dict[str, str] = {}
    for shard in set(index.values()):
        with (dest / shard).open("rb") as stream:
            header_len = struct.unpack("<Q", stream.read(8))[0]
            for key in json.loads(stream.read(header_len)):
                if key != "__metadata__":
                    found[key] = shard
    if found != index:
        raise RuntimeError("Safetensors index mismatch in 8B checkpoint")
    print(f"OK {revision} {len(index)} tensors {sum(item['size'] for item in files)} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("4b", "8b", "all"), default="4b")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--revision", default="", help="Optional immutable HF revision for 4B")
    parser.add_argument("--directory", type=Path, default=Path(PLANNER), help="Target directory for 4B")
    parser.add_argument("--root", type=Path, default=Path("models"), help="Parent directory for 8B")
    parser.add_argument("--verify", action="store_true", help="Verify existing 8B weights only")
    args = parser.parse_args()
    if args.model in ("4b", "all"):
        download_4b(directory=args.directory, revision=args.revision, workers=args.workers)
    if args.model in ("8b", "all"):
        download_8b(root=args.root, verify_only=args.verify, workers=args.workers)


if __name__ == "__main__":
    main()
