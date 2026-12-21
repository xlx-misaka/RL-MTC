"""Validate the training and evaluation splits and archive their referenced images."""

import json
import tarfile
from pathlib import Path

EVAL_SETS = ("chart_test", "chart_val", "table_test", "table_val")
SPLITS = (*EVAL_SETS, "grpo", "sft", "manifest")


def package_data(target: Path, folder: Path = Path("data/vtool")) -> None:
    def rows(split):
        with (folder / f"{split}.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        if not records:
            raise ValueError(f"Empty split: {split}")
        return records

    def images(records):
        return {row["images"][0] for row in records}

    pool = rows("grpo")
    demos = rows("sft")
    manifest = rows("manifest")
    if len(pool) != 4920 or len(demos) != 2000 or len(manifest) != len(demos):
        raise ValueError("Unexpected curated dataset size")
    training = images(pool)
    evaluation = set().union(*(images(rows(split)) for split in EVAL_SETS))
    if training & evaluation:
        raise ValueError("Training and evaluation images overlap")
    for demo, meta in zip(demos, manifest, strict=True):
        if demo["images"][0] != meta["image"] or meta["image"] not in training:
            raise ValueError("SFT manifest mismatch")
    edits = {p for row in demos for p in row["images"][1:]}
    if any(Path(p).parent != Path("edits") for p in edits):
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
    print(len(paths), "image files")


if __name__ == "__main__":
    package_data(Path("dist/vtool_autodl.tar"))
