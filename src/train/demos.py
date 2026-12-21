"""Build reproducible demonstrations from reviewed actions and ReFocus annotations."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops

from src.prep.teacher import row_hash
from src.train.vtool import (
    apply_edit,
    edited_prompt,
    parse,
    prompt,
    question_text,
    regions,
    reviewed_rows,
    reward,
)

# Avoid hiding evidence needed for global comparisons.
GLOBAL = re.compile(
    r"\b(highest|lowest|maximum|minimum|most|least|largest|smallest|all|overall|average|total|combined|sum|how many (?:bars|categories|years))\b"
)
AMBIGUOUS = {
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


def action(row):
    """Use only the question and candidate labels. None means skip the example."""
    boxes = regions(row)
    q = question_text(row).casefold()
    if not boxes:
        return None
    if len(boxes) <= 4:
        return "direct", []
    if GLOBAL.search(q):
        return None
    labels = {k: v[0].strip().casefold() for k, v in boxes.items()}
    counts = Counter(labels.values())
    ids = []
    for k, label in labels.items():
        if len(label) < 2 or label in AMBIGUOUS or label.startswith("position "):
            continue
        if re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", q):
            if counts[label] != 1:
                return None
            ids.append(k)
    if not 1 <= len(ids) <= 3 or len({k[0] for k in ids}) != 1:
        return None
    dense = sum(k[0] == ids[0][0] for k in boxes)
    if len(ids) > 1:
        return "highlight", ids
    # A matched name/date can be the anchor rather than the answer. Keep all
    # neighbours visible, since table order and chronological order can differ.
    if re.search(r"\b(next|previous|after|before|following|preceding|earlier|later|successor|predecessor)\b", q):
        return "direct", []
    if dense >= 12 and not re.search(
        r"\b(compare|difference|between|than|change|increase|decrease|ratio|more|less|higher|lower|fewer|greater|first|last|rank|median|range|trend|growth|across|among|since|until|both|each|except|other|together)\b",
        q,
    ):
        return "keep", ids
    return ("highlight" if dense >= 9 else "box"), ids


def _format_answer(gold):
    if "|||" in gold:
        parts = [p.strip() for p in gold.split("|||") if p.strip()]
        if len(parts) > 1:
            sep = "; " if any("," in p for p in parts) else ", "
            candidate = sep.join(parts)
            if reward(f"<answer>{candidate}</answer>", gold):
                return candidate
    return gold


# Keep reviewed edits first.
QUOTAS = {"keep": 100, "box": 390, "highlight": 750, "direct": 760}
SMOKE = {"keep": 6, "box": 8, "highlight": 10, "direct": 8}
INTERVAL = re.compile(r"\b(?:from|between) (?:19|20)\d\d (?:to|and) (?:19|20)\d\d\b", re.I)


def annotations(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["id"]
            if (key in result or item["tool"] not in QUOTAS
                    or not isinstance(item["ids"], list)
                    or (item["tool"] == "direct") != (not item["ids"])):
                raise ValueError(f"Invalid or duplicate annotation: {key}")
            result[key] = item
    return result


def aligned(row, ids, *, mask=False):
    """Reject bar boxes that miss the expected category centre or span neighbours."""
    boxes = regions(row)
    figure = row["metadata"]["figure_bbox"]
    for key in ids:
        axis = key[0].lower()
        n = len(row["metadata"][axis + "_values"])
        if not n:
            return False
        start = figure[axis + "1"]
        pitch = (figure[axis + "2"] - start) / n
        center = start + (int(key[1:]) - 0.5) * pitch
        coords = boxes[key][1]
        i = int(axis == "y")
        if not coords[i] <= center <= coords[i + 2] or coords[i + 2] - coords[i] > 1.35 * pitch:
            return False
        # Masking neighbours can erase the requested bar if the strip is offset.
        if mask and min(center - coords[i], coords[i + 2] - center) < 0.3 * pitch:
            return False
    return True


def candidates(row, reviewed, teacher):
    if reviewed:
        yield reviewed["tool"], reviewed["ids"], reviewed.get("origin", "reviewed")
        return
    if row["metadata"].get("type") == "table":
        return  # Only pinned table columns are trusted.
    if not teacher or INTERVAL.search(question_text(row)):
        return
    ids = teacher["ids"]
    if ids and not aligned(row, ids):
        return
    if len(ids) == 1:
        if action(row) == ("keep", ids) and aligned(row, ids, mask=True):
            yield "keep", ids, "teacher_region"
        # Both non-destructive tools preserve the same evidence on either axis.
        for tool in ("box", "highlight"):
            yield tool, ids, "teacher" if tool == teacher["tool"] else "teacher_region"
    else:
        yield teacher["tool"], ids, "teacher"


def build(data, dest, smoke=False):
    data, dest = Path(data).resolve(), Path(dest).resolve()
    quotas = SMOKE if smoke else QUOTAS
    reviewed = annotations(Path(__file__).with_name("visual_review.jsonl"))
    if not (data / "teacher.jsonl").is_file():
        raise FileNotFoundError("Missing teacher.jsonl. Run python -m src.prep.teacher or Modal --task prep")
    teacher = annotations(data / "teacher.jsonl")
    expected = set(reviewed)
    reserved = set()
    rng = random.Random(42)
    pool = defaultdict(list)
    held = {
        json.loads(line)["images"][0]
        for split in ("chart_val", "chart_test", "table_test")
        for line in (data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    }
    dest.mkdir(parents=True, exist_ok=True)
    for r in reviewed_rows(data / "pilot_5000.jsonl", dest / "sft.review.json"):
        if r["images"][0] in held:
            raise ValueError(f"Training image in evaluation split: {r['id']}")
        visual = reviewed.pop(r["id"], None)
        if visual:
            reserved.add(r["images"][0])
        auto = teacher.pop(r["id"], None)
        for label in (visual, auto):
            if not label:
                continue
            if label["sha256"] != row_hash(r):
                raise ValueError(f"Stale annotation: {r['id']}")
            if label["ids"] and not parse(json.dumps({"tool": label["tool"], "ids": label["ids"]}), regions(r)):
                raise ValueError(f"Bad annotation regions: {r['id']}")
        for tool, ids, origin in candidates(r, visual, auto):
            pool[tool].append((r, ids, origin))
    if reviewed or teacher:
        raise ValueError("Annotations outside training pool. Rebuild with python -m src.prep.teacher")
    used = set()
    demos = []
    counts = Counter()
    for tool, limit in quotas.items():
        rng.shuffle(pool[tool])
        # Reviewed table rows must also take priority over other questions on their image.
        pool[tool].sort(key=lambda x: (
            x[0]["id"] not in expected, x[2] != "reviewed", len(x[1]) < 2,
        ))
        for row, ids, origin in pool[tool]:
            if counts[tool] >= limit:
                break
            if row["id"] not in expected and row["images"][0] in reserved:
                continue
            source = (data / row["images"][0]).resolve(strict=True)
            if source in used:
                continue
            gold = str(row["solution"]).strip()
            answer = f"<answer>{_format_answer(gold)}</answer>"
            if not gold or "<image>" in gold or not reward(answer, gold):
                continue
            messages = [{"role": "user", "content": prompt(row)}]
            images = [str(source)]
            if ids:
                boxes = regions(row)
                request = json.dumps({"tool": tool, "ids": ids}, separators=(",", ":"))
                call = parse(request, boxes)
                if not call:
                    continue
                with Image.open(source) as im:
                    edited = apply_edit(im, boxes, call)
                    if not ImageChops.difference(im.convert("RGB"), edited).getbbox():
                        continue
                target = dest / f"{tool}-{counts[tool]:04}.png"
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
                images.append(str(target))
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
    if not smoke and not expected.issubset(m["id"] for m, _ in demos):
        raise ValueError("Missing reviewed SFT demonstrations")
    origins = Counter(m["origin"] for m, _ in demos)
    print(f"[DATA ] Sources | {dict(origins)}")
    rng.shuffle(demos)
    for i, name in enumerate(("manifest", "sft")):
        with (dest / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for pair in demos:
                print(json.dumps(pair[i], ensure_ascii=False), file=f)
    print(f"[DATA ] SFT | {len(demos)} examples | {dict(counts)} | {dest}")
    return len(demos)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/vtool"))
    cli.add_argument("--out", type=Path, default=Path("outputs/demo-review"))
    args = cli.parse_args()
    build(args.data, args.out)
