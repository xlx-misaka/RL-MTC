"""Validate the training and evaluation splits and archive their referenced images."""

import json
import tarfile
from pathlib import Path

EVAL_SETS = ("chart_test", "chart_val", "table_test")
SPLITS = (*EVAL_SETS, "pilot_5000", "smoke_32", "teacher")


def package_data(target: Path, folder: Path = Path("data/vtool")) -> None:
    def rows(split):
        with (folder / f"{split}.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        if not records:
            raise ValueError(f"Empty split: {split}")
        return records

    def images(records):
        return {row["images"][0] for row in records}

    pool = rows("pilot_5000")
    if len(pool) != 5000:
        raise ValueError("Expected 5000 training rows")
    if rows("smoke_32") != pool[:32]:
        raise ValueError("smoke_32 must match the first 32 training rows")
    training = images(pool)
    evaluation = set().union(*(images(rows(split)) for split in EVAL_SETS))
    if training & evaluation:
        raise ValueError("Training and evaluation images overlap")
    rows("teacher")
    paths = sorted(training | evaluation)
    for name in paths:
        path = folder / name
        if (
            Path(name).parent != Path("images")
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
