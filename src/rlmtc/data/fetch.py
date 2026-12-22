"""Resume public source downloads and verify upstream content hashes."""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

RAW_DIR = Path("data/raw")
REPOS = ("VTOOL/Refocus_Chart", "ReFocus/ReFocus_Data")
CHUNK_BYTES = 16 * 1024**2


def sources(raw_dir: Path = RAW_DIR) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Yield (local_path, metadata, url) tuples for all upstream dataset artifacts."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        manifest_path = raw_dir / f"{repo.split('/')[-1]}.json"
        if not manifest_path.exists():
            manifest_path.write_bytes(
                subprocess.check_output(
                    [
                        "curl",
                        "-fsSL",
                        f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true",
                    ]
                )
            )
        for entry in json.loads(manifest_path.read_bytes()):
            rel_path = entry["path"]
            if repo == REPOS[1]:
                if rel_path == "data/val-00000-of-00001.parquet":
                    yield (
                        raw_dir / "val.parquet",
                        entry,
                        f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}",
                    )
                    continue
                if not (rel_path == "images/tablevqabench.zip" or " /tablevqa" in rel_path):
                    continue
                name = Path(rel_path).name
            elif rel_path.endswith(".parquet"):
                name = f"chart-{rel_path}"
            else:
                continue
            yield (
                raw_dir / name,
                entry,
                f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(rel_path)}",
            )


def verify(path: Path, entry: dict[str, Any]) -> None:
    """Verify file size and upstream SHA-256 (LFS) or Git blob SHA-1."""
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"File size mismatch for {path}")
    if "lfs" in entry:
        hasher = hashlib.sha256()
        expected = entry["lfs"]["oid"]
    else:
        hasher = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["oid"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != expected:
        raise ValueError(f"Content hash mismatch for {path}")


def resume_download(path: Path, entry: dict[str, Any], url: str) -> None:
    """Download missing byte ranges in parallel chunks and verify integrity."""
    start = path.stat().st_size if path.exists() else 0
    total_size = entry["size"]

    def fetch_chunk(position: int) -> bytes:
        length = min(total_size - position, CHUNK_BYTES)
        for attempt in range(4):
            result = subprocess.run(
                [
                    "curl",
                    "--max-time",
                    "140",
                    "-fsSL",
                    "--range",
                    f"{position}-{position + length - 1}",
                    "--max-filesize",
                    str(length),
                    url,
                ],
                stdout=subprocess.PIPE,
                check=False,
            )
            if result.returncode == 0 and len(result.stdout) == length:
                return result.stdout
            time.sleep(2**attempt)
        raise RuntimeError(f"Failed downloading {path} at offset {position}")

    if start < total_size:
        print(f"resume {path} {start}/{total_size}", flush=True)
        with cf.ThreadPoolExecutor(8) as executor, path.open("ab") as dest:
            for buf in executor.map(fetch_chunk, range(start, total_size, CHUNK_BYTES)):
                dest.write(buf)
                dest.flush()
    verify(path, entry)
    print(f"OK {path}", flush=True)


def main() -> None:
    for path, entry, url in sources():
        resume_download(path, entry, url)


if __name__ == "__main__":
    main()
