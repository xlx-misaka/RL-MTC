"""Build reproducible SFT demonstrations from reviewed actions and ReFocus annotations."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from rlmtc import CONFIG_DIR
from rlmtc.data.teacher import row_hash
from rlmtc.tools.visual import (
    apply_edit,
    edited_prompt,
    parse,
    prompt,
    question_text,
    regions,
    reward,
)

# Avoid hiding evidence needed for global comparisons.
GLOBAL_QUESTION_RE = re.compile(
    r"\b(highest|lowest|maximum|minimum|most|least|largest|smallest|all|overall|average|total|combined|sum|how many (?:bars|categories|years))\b"
)
AMBIGUOUS_LABELS = frozenset(
    {
        "the",
        "of",
        "in",
        "to",
        "on",
        "at",
        "or",
        "and",
        "no",
        "yes",
        "as",
        "by",
        "is",
        "for",
        "it",
        "was",
        "are",
        "an",
        "from",
        "value",
        "number",
    }
)
QUOTAS = {"keep": 100, "box": 390, "highlight": 750, "direct": 760}
SMOKE_QUOTAS = {"keep": 6, "box": 8, "highlight": 10, "direct": 8}
INTERVAL_RE = re.compile(
    r"\b(?:from|between) (?:19|20)\d\d (?:to|and) (?:19|20)\d\d\b",
    re.IGNORECASE,
)


def suggest_action(row: dict[str, Any]) -> tuple[str, list[str]] | None:
    """Use only the question and candidate labels. None means skip the example."""
    boxes = regions(row)
    question = question_text(row).casefold()
    if not boxes:
        return None
    if len(boxes) <= 4:
        return "direct", []
    if GLOBAL_QUESTION_RE.search(question):
        return None
    labels = {key: value[0].strip().casefold() for key, value in boxes.items()}
    counts = Counter(labels.values())
    ids: list[str] = []
    for key, label in labels.items():
        if len(label) < 2 or label in AMBIGUOUS_LABELS or label.startswith("position "):
            continue
        if re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", question):
            if counts[label] != 1:
                return None
            ids.append(key)
    if not 1 <= len(ids) <= 3 or len({key[0] for key in ids}) != 1:
        return None
    dense = sum(key[0] == ids[0][0] for key in boxes)
    if len(ids) > 1:
        return "highlight", ids
    if re.search(
        r"\b(next|previous|after|before|following|preceding|earlier|later|successor|predecessor)\b",
        question,
    ):
        return "direct", []
    if dense >= 12 and not re.search(
        r"\b(compare|difference|between|than|change|increase|decrease|ratio|more|less|higher|lower|fewer|greater|first|last|rank|median|range|trend|growth|across|among|since|until|both|each|except|other|together)\b",
        question,
    ):
        return "keep", ids
    return ("highlight" if dense >= 9 else "box"), ids


def format_answer(gold: str) -> str:
    if "|||" in gold:
        parts = [part.strip() for part in gold.split("|||") if part.strip()]
        if len(parts) > 1:
            separator = "; " if any("," in part for part in parts) else ", "
            candidate = separator.join(parts)
            if reward(f"<answer>{candidate}</answer>", gold):
                return candidate
    return gold


def load_annotations(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or (CONFIG_DIR / "visual_review.jsonl")
    result: dict[str, dict[str, Any]] = {}
    with target.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["id"]
            if (
                key in result
                or item["tool"] not in QUOTAS
                or not isinstance(item["ids"], list)
                or (item["tool"] == "direct") != (not item["ids"])
            ):
                raise ValueError(f"Invalid or duplicate annotation: {key}")
            result[key] = item
    return result


def is_aligned(row: dict[str, Any], ids: list[str], *, mask: bool = False) -> bool:
    """Reject bar boxes that miss the expected category centre or span neighbours."""
    boxes = regions(row)
    figure = row["metadata"]["figure_bbox"]
    for key in ids:
        axis = key[0].lower()
        count = len(row["metadata"][f"{axis}_values"])
        if not count:
            return False
        start = figure[f"{axis}1"]
        pitch = (figure[f"{axis}2"] - start) / count
        center = start + (int(key[1:]) - 0.5) * pitch
        coords = boxes[key][1]
        dim = int(axis == "y")
        if (
            not coords[dim] <= center <= coords[dim + 2]
            or coords[dim + 2] - coords[dim] > 1.35 * pitch
        ):
            return False
        if mask and min(center - coords[dim], coords[dim + 2] - center) < 0.3 * pitch:
            return False
    return True


def candidates(
    row: dict[str, Any],
    reviewed: dict[str, Any] | None,
    teacher: dict[str, Any] | None,
) -> Iterator[tuple[str, list[str], str]]:
    if reviewed:
        yield reviewed["tool"], reviewed["ids"], reviewed.get("origin", "reviewed")
        return
    if row["metadata"].get("type") == "table":
        return  # Only pinned table columns are trusted.
    if not teacher or INTERVAL_RE.search(question_text(row)):
        return
    ids = teacher["ids"]
    if ids and not is_aligned(row, ids):
        return
    if len(ids) == 1:
        if suggest_action(row) == ("keep", ids) and is_aligned(row, ids, mask=True):
            yield "keep", ids, "teacher_region"
        for tool in ("box", "highlight"):
            origin = "teacher" if tool == teacher["tool"] else "teacher_region"
            yield tool, ids, origin
    else:
        yield teacher["tool"], ids, "teacher"


def build_demos(
    data_dir: Path,
    rows: list[dict[str, Any]],
    teacher: dict[str, dict[str, Any]],
) -> int:
    quotas = QUOTAS
    reviewed = load_annotations()
    expected = set(reviewed)
    reserved: set[str] = set()
    rng = random.Random(42)
    pool: dict[str, list[tuple[dict[str, Any], list[str], str]]] = defaultdict(list)
    held = {
        json.loads(line)["images"][0]
        for split in ("chart_val", "chart_test", "table_test")
        for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    }
    (data_dir / "edits").mkdir(exist_ok=True)
    for row in rows:
        if row["images"][0] in held:
            raise ValueError(f"Training image in evaluation split: {row['id']}")
        visual = reviewed.pop(row["id"], None)
        if visual:
            reserved.add(row["images"][0])
        auto = teacher.pop(row["id"], None)
        for label in (visual, auto):
            if not label:
                continue
            if label["sha256"] != row_hash(row):
                raise ValueError(f"Stale annotation: {row['id']}")
            if label["ids"] and not parse(
                json.dumps({"tool": label["tool"], "ids": label["ids"]}),
                regions(row),
            ):
                raise ValueError(f"Bad annotation regions: {row['id']}")
        for tool, ids, origin in candidates(row, visual, auto):
            pool[tool].append((row, ids, origin))
    if reviewed or teacher:
        raise ValueError("Annotations outside training pool. Rebuild with python -m rlmtc.data.build")
    used: set[Path] = set()
    demos: list[tuple[dict[str, Any], dict[str, Any]]] = []
    counts: Counter[str] = Counter()
    for tool, limit in quotas.items():
        rng.shuffle(pool[tool])
        pool[tool].sort(
            key=lambda item: (
                item[0]["id"] not in expected,
                item[2] != "reviewed",
                len(item[1]) < 2,
            )
        )
        for row, ids, origin in pool[tool]:
            if counts[tool] >= limit:
                break
            if row["id"] not in expected and row["images"][0] in reserved:
                continue
            source = (data_dir / row["images"][0]).resolve(strict=True)
            if source in used:
                continue
            gold = str(row["solution"]).strip()
            answer = f"<answer>{format_answer(gold)}</answer>"
            if not gold or "<image>" in gold or not reward(answer, gold):
                continue
            messages = [{"role": "user", "content": prompt(row)}]
            images = [row["images"][0]]
            if ids:
                boxes = regions(row)
                request = json.dumps({"tool": tool, "ids": ids}, separators=(",", ":"))
                call = parse(request, boxes)
                if not call:
                    continue
                with Image.open(source) as image:
                    edited = apply_edit(image, boxes, call)
                    if not ImageChops.difference(image.convert("RGB"), edited).getbbox():
                        continue
                target = data_dir / "edits" / f"{tool}-{counts[tool]:04}.png"
                edited.save(target)
                messages.extend(
                    [
                        {"role": "assistant", "content": request},
                        {
                            "role": "user",
                            "content": "<image>" + edited_prompt(call, boxes),
                        },
                    ]
                )
                images.append(target.relative_to(data_dir).as_posix())
            messages.append({"role": "assistant", "content": answer})
            demos.append(
                (
                    {
                        "id": row["id"],
                        "action": tool,
                        "origin": origin,
                        "ids": ids,
                        "image": row["images"][0],
                    },
                    {"messages": messages, "images": images},
                )
            )
            counts[tool] += 1
            used.add(source)
    if dict(counts) != quotas:
        raise ValueError(f"Insufficient demonstrations: {counts}")
    if not expected.issubset(manifest["id"] for manifest, _ in demos):
        raise ValueError("Missing reviewed SFT demonstrations")
    origins = Counter(manifest["origin"] for manifest, _ in demos)
    print(f"[DATA ] Sources | {dict(origins)}")
    rng.shuffle(demos)
    for index, name in enumerate(("manifest", "sft")):
        with (data_dir / f"{name}.jsonl").open("w", encoding="utf-8") as dest:
            for pair in demos:
                print(json.dumps(pair[index], ensure_ascii=False), file=dest)
    print(f"[DATA ] SFT | {len(demos)} examples | {dict(counts)} | {data_dir}")
    return len(demos)
