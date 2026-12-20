import json
import tarfile
from pathlib import Path

p = Path("data/vtool")


def files(name):
    return [json.loads(l) for l in (p / (name + ".jsonl")).open()]


def images(name):
    return {r["images"][0] for r in files(name)}


eval_sets = ["chart_test", "chart_val", "table_test"]
ev = set().union(*(images(n) for n in eval_sets))
assert not images("pilot_5000") & ev
assert (
    len(files("pilot_5000")) == 5000 and files("smoke_32") == files("pilot_5000")[:32]
)
paths = sorted(ev | images("pilot_5000"))
Path("dist").mkdir(exist_ok=True)
with tarfile.open("dist/vtool_autodl.tar", "w") as tar:
    for n in eval_sets + ["pilot_5000", "smoke_32"]:
        tar.add(p / (n + ".jsonl"), n + ".jsonl")
    for path in paths:
        tar.add(p / path, arcname=Path(path).as_posix())
    tar.add("docs/data.md", "README.md")
with tarfile.open("dist/vtool_autodl.tar") as tar:
    assert set(paths) <= set(tar.getnames())
print(len(paths), "image files")
