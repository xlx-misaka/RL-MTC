"""Build or check a portable archive with recorded source and data hashes."""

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

if __package__:
    from .package import package_data
    from .sources import RUNTIME_FILES
else:
    from package import package_data
    from sources import RUNTIME_FILES

DIST = Path("dist")
KIT = DIST / "rlmtc-kit.tar"
PACKED_DATA = "data/vtool_autodl.tar"
FILES = sorted(
    RUNTIME_FILES
    | {
        "README.md",
        ".python-version",
        "docs/training.md",
        "docs/architecture.md",
        "docs/data.md",
        "docs/modal.md",
        "docs/evaluation.md",
        "docs/warehouse.md",
    }
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    hashes = {}
    for name in FILES:
        path = Path(name)
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked source: {name}")
        hashes[name] = digest(path)
    return hashes


def git(*args):
    if not shutil.which("git") or not Path(".git").exists():
        return None
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def build():
    hashes = source_hashes()
    status = git("status", "--porcelain")
    info = {
        "version": tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]["version"],
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "sha256": hashes,
    }
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:
        data = Path(tmp) / "vtool_autodl.tar"
        package_data(data)
        hashes[PACKED_DATA] = digest(data)
        payload = json.dumps(info, indent=2).encode() + b"\n"
        temp = Path(tmp) / KIT.name
        with tarfile.open(temp, "w") as tar:
            for name in FILES:
                tar.add(name, arcname=name, recursive=False)
            tar.add(data, arcname=PACKED_DATA)
            header = tarfile.TarInfo("manifest.json")
            header.size = len(payload)
            tar.addfile(header, io.BytesIO(payload))
        checksum = temp.with_suffix(".tar.sha256")
        checksum.write_text(f"{digest(temp)}  {KIT.name}\n", encoding="ascii")
        check(temp)
        temp.replace(KIT)
        checksum.replace(KIT.with_suffix(".tar.sha256"))


def member(tar, name):
    stream = tar.extractfile(name)
    if stream is None:
        raise ValueError(f"Missing archive member: {name}")
    return stream


def check(path):
    if path.with_suffix(".tar.sha256").read_text(encoding="ascii").split()[0] != digest(
        path
    ):
        raise ValueError("Kit checksum mismatch")
    with tarfile.open(path) as tar:
        if tar.getnames() != FILES + [PACKED_DATA, "manifest.json"] or not all(
            m.isfile() for m in tar
        ):
            raise ValueError("Unexpected archive contents. Rebuild the kit.")
        with member(tar, "manifest.json") as stream:
            hashes = json.load(stream)["sha256"]
        for name, expected in source_hashes().items():
            with member(tar, name) as src:
                if (
                    hashes[name] != expected
                    or hashlib.sha256(src.read()).hexdigest() != expected
                ):
                    raise ValueError(f"Outdated kit: {name}")
        with member(tar, PACKED_DATA) as stream:
            value = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                value.update(chunk)
            if value.hexdigest() != hashes[PACKED_DATA]:
                raise ValueError("Embedded data package checksum mismatch")
    print(f"{KIT}: OK ({len(FILES)} source files)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if cli.parse_args().check:
        check(KIT)
    else:
        build()
