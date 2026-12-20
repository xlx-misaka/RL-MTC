"""Resume public source downloads and verify upstream content hashes."""

import concurrent.futures as cf
import hashlib
import json
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

raw = Path("data/raw")
repos = ["VTOOL/Refocus_Chart", "ReFocus/ReFocus_Data"]


def sources():
    raw.mkdir(parents=True, exist_ok=True)
    for repo in repos:
        m = raw / (repo.split("/")[-1] + ".json")
        if not m.exists():
            m.write_bytes(
                subprocess.check_output(
                    [
                        "curl",
                        "-fsSL",
                        f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true",
                    ]
                )
            )
        for x in json.loads(m.read_bytes()):
            p = x["path"]
            if repo == repos[1]:
                if p == "data/val-00000-of-00001.parquet":
                    yield (
                        raw / "val.parquet",
                        x,
                        f"https://huggingface.co/datasets/{repo}/resolve/main/{p}",
                    )
                    continue
                if not (p == "images/tablevqabench.zip" or " /tablevqa" in p):
                    continue
                name = Path(p).name
            elif p.endswith(".parquet"):
                name = "chart-" + p
            else:
                continue
            yield (
                raw / name,
                x,
                f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(p)}",
            )


def verify(path, x):
    assert path.stat().st_size == x["size"], path
    if "lfs" in x:
        h = hashlib.sha256()
        want = x["lfs"]["oid"]
    else:
        h = hashlib.sha1(f"blob {x['size']}\0".encode())
        want = x["oid"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    assert h.hexdigest() == want, path


def resume(path, x, url):
    start = path.stat().st_size if path.exists() else 0
    size = x["size"]
    step = 16 * 1024**2

    def part(pos):
        n = min(size - pos, step)
        for retry in range(4):
            r = subprocess.run(
                [
                    "curl",
                    "--max-time",
                    "140",
                    "-fsSL",
                    "--range",
                    f"{pos}-{pos + n - 1}",
                    "--max-filesize",
                    str(n),
                    url,
                ],
                stdout=subprocess.PIPE,
                check=False,
            )
            if not r.returncode and len(r.stdout) == n:
                return r.stdout
            time.sleep(2**retry)
        raise RuntimeError((path, pos))

    if start < size:
        print("resume", path, start, size, flush=True)
        with cf.ThreadPoolExecutor(8) as ex, path.open("ab") as f:
            for buf in ex.map(part, range(start, size, step)):
                f.write(buf)
                f.flush()
    verify(path, x)
    print("OK", path, flush=True)


if __name__ == "__main__":
    for src in sources():
        resume(*src)
