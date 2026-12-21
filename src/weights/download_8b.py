"""Download and verify the pinned official Qwen checkpoint using curl and stdlib."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import struct
import subprocess
import time
from pathlib import Path

spec = json.loads(Path(__file__).with_name("model_manifest.json").read_bytes())
rev = spec["sha"]
name = "Qwen/Qwen3-VL-8B-Instruct"
step = 16 * 1024**2


def check(f, s):
    if not f.is_file() or f.stat().st_size != s["size"]:
        return False
    if "lfs" in s:
        h = hashlib.sha256()
        want = s["lfs"]["sha256"]
    else:
        h = hashlib.sha1(f"blob {s['size']}\0".encode())
        want = s["blobId"]
    with f.open("rb") as src:
        for b in iter(lambda: src.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest() == want


def download(job):
    s, offset, part = job
    n = min(s["size"] - offset, step)
    if part.exists() and part.stat().st_size == n:
        return
    tmp = part.with_name(part.name + ".tmp")
    url = f"https://huggingface.co/{name}/resolve/{rev}/{s['rfilename']}"
    for attempt in range(30):
        pos = tmp.stat().st_size if tmp.exists() and s["size"] > step else 0
        if pos == n:
            tmp.replace(part)
            return
        more = part.with_name(part.name + ".more")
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
            str(n - pos),
            "-o",
            str(more),
            "-w",
            "%{http_code}",
        ]
        if s["size"] > step:
            cmd += ["--range", f"{offset + pos}-{offset + n - 1}"]
        result = subprocess.run(cmd + [url], capture_output=True, check=False)
        if (
            result.stdout == b"206"
            and more.is_file()
            and 0 < more.stat().st_size <= n - pos
        ):
            with tmp.open("ab") as f:
                f.write(more.read_bytes())
            more.unlink()
        elif (
            result.returncode == 0
            and result.stdout == b"200"
            and pos == 0
            and more.stat().st_size == n
        ):
            more.replace(tmp)
        if tmp.is_file() and tmp.stat().st_size == n:
            tmp.replace(part)
            return
        if attempt in (1, 5):
            print("retry", part.name, result.stderr.decode()[:100], flush=True)
        time.sleep(min(15, 2**attempt) + random.random())
    raise RuntimeError(part)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("models"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    dest = a.root / name.split("/")[-1]
    cache = a.root / (".chunks-" + rev)
    dest.mkdir(exist_ok=True, parents=True)
    if not a.verify:
        cache.mkdir(exist_ok=True)
    files = sorted(spec["siblings"], key=lambda x: x["size"])
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        waiting = {}
        for s in files:
            f = dest / s["rfilename"]
            if check(f, s):
                print("verified", f.name, flush=True)
                continue
            if a.verify or f.exists():
                raise RuntimeError(f"absent or invalid: {f}")
            waiting[f] = [
                (s, k, cache / (f.name + f"-{k:012}"))
                for k in range(0, s["size"], step)
            ]
        tasks = {
            f: [ex.submit(download, j) for j in jobs] for f, jobs in waiting.items()
        }
        for f, jobs in waiting.items():
            for t in tasks[f]:
                t.result()
            merged = cache / (f.name + ".download")
            with merged.open("wb") as out:
                for _, _, part in jobs:
                    out.write(part.read_bytes())
            if not check(merged, jobs[0][0]):
                raise RuntimeError("hash mismatch " + f.name)
            merged.replace(f)
            for _, _, part in jobs:
                part.unlink()
            print("verified", f.name, flush=True)
    index = json.loads((dest / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    found = {}
    for shard in set(index.values()):
        with (dest / shard).open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            for k in json.loads(f.read(n)):
                if k != "__metadata__":
                    found[k] = shard
    assert found == index
    print("OK", rev, len(index), "tensors", sum(x["size"] for x in files), "bytes")


if __name__ == "__main__":
    main()
