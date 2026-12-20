"""Build the AutoDL kit with portable paths, excluding weights and local outputs."""

import hashlib
import tarfile
from pathlib import Path

dist = Path("dist")
kit = dist / "rlmtc-kit.tar"
files = [Path(p) for p in ("README.md", ".python-version", "pyproject.toml", "uv.lock")]
for pattern in (
    "train/*.py",
    "train/*.sh",
    "train/*.json",
    "tests/*.py",
    "docs/*.md",
    "prep/*.py",
):
    files.extend(sorted(Path(".").glob(pattern)))
with tarfile.open(kit, "w") as tar:
    for path in files:
        tar.add(path, arcname=path.as_posix(), recursive=False)
    tar.add(dist / "vtool_autodl.tar", arcname="data/vtool_autodl.tar")
with tarfile.open(kit) as tar:
    assert tar.getnames() == [p.as_posix() for p in files] + ["data/vtool_autodl.tar"]
with kit.open("rb") as f:
    checksum = hashlib.file_digest(f, "sha256").hexdigest()
kit.with_suffix(".tar.sha256").write_text(f"{checksum}  {kit.name}\n")
print(kit, len(files) + 1, "files")
