"""Build reproducible, weakly supervised tool demonstrations from training rows."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops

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


def build(data, dest, smoke=False):
    data, dest = Path(data).resolve(), Path(dest).resolve()
    quotas = (
        {"direct": 8, "box": 12, "highlight": 6, "keep": 6}
        if smoke
        else {"direct": 250, "box": 350, "highlight": 200, "keep": 200}
    )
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
        choice = action(r)
        if choice:
            tool, ids = choice
            pool[tool].append((r, ids))
    used = set()
    demos = []
    counts = Counter()
    for tool, limit in quotas.items():
        rng.shuffle(pool[tool])
        pool[tool].sort(key=lambda x: x[0]["metadata"].get("type") != "table")
        for row, ids in pool[tool]:
            if counts[tool] >= limit:
                break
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
                        "ids": ids,
                        "image": row["images"][0],
                    },
                    {"messages": messages, "images": images},
                )
            )
            counts[tool] += 1
            used.add(source)
    if len(demos) < (32 if smoke else 500) or not all(counts[k] for k in quotas):
        raise ValueError(f"Insufficient demonstrations: {counts}")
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
