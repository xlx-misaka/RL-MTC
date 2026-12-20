"""Download one immutable revision and reuse it on subsequent invocations."""

import argparse
from pathlib import Path


def download(directory, revision="", workers=8):
    from huggingface_hub import HfApi, snapshot_download

    repo = "Qwen/Qwen3-VL-4B-Instruct"
    marker = directory / ".modal_revision.txt"
    previous = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
    sha = HfApi().model_info(repo_id=repo, revision=revision or previous).sha
    if not sha:
        raise RuntimeError("Missing resolved 4B revision")
    if previous and previous != sha:
        raise ValueError("Use a separate --directory for a different revision")
    snapshot_download(
        repo_id=repo, local_dir=str(directory), revision=sha, max_workers=workers
    )
    marker.write_text(sha + "\n", encoding="utf-8")
    print(f"[MODEL] {repo} @ {sha} -> {directory}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--directory", type=Path, default=Path("models/Qwen3-VL-4B-Instruct")
    )
    cli.add_argument("--revision", default="")
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    download(args.directory, args.revision, args.workers)
