"""Single optional visual action. No Python or local paths accepted from model output."""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw

ANSWER = "You may reason briefly, then give the final short answer in <answer>...</answer>."
RULE = (
    "You may answer directly or make ONE visual edit to inspect the image. "
    'For an edit return ONLY a JSON object with keys "tool" and "ids". '
    'tool is "box" (outline), "highlight" (tint) or "keep" (mask distractors on one axis). '
    'ids must contain 1 to 8 region labels from the same axis, for example ["R1","R3"]. '
    "After the edited image, answer the question. " + ANSWER
)


def regions(r):
    m = r["metadata"]
    result = {}
    if m.get("type") == "table":
        for prefix, field in [("R", "row_starters"), ("C", "columns_bbox")]:
            items = m[field]
            pairs = items.items() if isinstance(items, dict) else items
            for i, (label, b) in enumerate(pairs, 1):
                result[prefix + str(i)] = [
                    str(label),
                    [b[k] for k in ("x1", "y1", "x2", "y2")],
                ]
    else:
        for axis in "xy":
            boxes = m[axis + "_values_bbox"]
            for i, coords in enumerate(
                zip(*(boxes[k] for k in ("x1", "y1", "x2", "y2")))
            ):
                labels = m[axis + "_values"]
                text = labels[i] if i < len(labels) else f"position {i + 1}"
                result[axis.upper() + str(i + 1)] = [str(text), list(coords)]
    return {k: v for k, v in result.items() if v[1][0] < v[1][2] and v[1][1] < v[1][3]}


def prompt(r, tools=True):
    question = r["messages"][0]["content"].removeprefix("<image>").strip()
    boxes = regions(r)
    if tools and boxes:
        labels = {k: v[0] for k, v in boxes.items()}
        rule = RULE + "\nRegions: " + json.dumps(labels, ensure_ascii=False)
    else:
        rule = ANSWER
    return "<image>" + rule + "\nQuestion: " + question


def _validate_call(a, boxes):
    if (
        not isinstance(a, dict)
        or set(a) != {"tool", "ids"}
        or a["tool"] not in ("highlight", "keep", "box")
    ):
        return None
    ids = a["ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= 8:
        return None
    if not all(type(k) is str and k in boxes for k in ids):
        return None
    if len(set(ids)) != len(ids) or len({k[0] for k in ids}) != 1:
        return None
    return a


def parse(text, boxes):
    if not boxes or not text or "<answer" in text.lower():
        return None
    s = text.strip()
    candidates = [s]
    candidates.extend(
        re.findall(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE)
    )
    candidates.extend(re.findall(r"\{[^{}]*\}", s))
    for cand in candidates:
        try:
            a = json.loads(cand.strip())
        except (ValueError, RecursionError):
            continue
        valid = _validate_call(a, boxes)
        if valid is not None:
            return valid
    return None


def _clamp_box(im, coords):
    x, y, r, b = coords
    x, y = max(0, math.floor(x)), max(0, math.floor(y))
    r, b = min(im.width, math.ceil(r)), min(im.height, math.ceil(b))
    if x >= r or y >= b:
        return None
    return (x, y, r, b)


def apply_edit(im, boxes, call):
    im = im.convert("RGB")
    rects = []
    for key in call["ids"]:
        rect = _clamp_box(im, boxes[key][1])
        if rect is None:
            raise ValueError(f"bad region {key}")
        rects.append(rect)
    if call["tool"] == "keep":
        mask = Image.new("L", im.size)
        d = ImageDraw.Draw(mask)
        for k, (_, raw_rect) in boxes.items():
            if k[0] == call["ids"][0][0]:
                rect = _clamp_box(im, raw_rect)
                if rect is not None:
                    d.rectangle(rect, fill=255)
        for rect in rects:
            d.rectangle(rect, fill=0)
        im.paste("white", (0, 0, *im.size), mask)
    else:
        d = ImageDraw.Draw(im, "RGBA")
        for rect in rects:
            if call["tool"] == "box":
                d.rectangle(rect, outline=(220, 20, 30, 230), width=2)
            else:
                d.rectangle(rect, fill=(255, 70, 30, 65))
    return im


def answer(text):
    s = (text or "").strip()
    if not s:
        return ""
    matches = re.findall(
        r"<answer>\s*([^<>]+?)\s*</answer>", s, re.DOTALL | re.IGNORECASE
    )
    if matches:
        return matches[-1].strip()
    if "<answer" in s.lower() or "</answer" in s.lower():
        return ""
    if s.startswith(("{", "[", "```")):
        return ""
    return s


def normalized(s):
    s = " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split()).replace(
        "−", "-"
    )
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?%?", s):
        s = s.replace(",", "")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)%?", s):
        return (Decimal(s.rstrip("%")), s.endswith("%"))
    return s


def _split_multi(pred, target_n):
    parts = [
        p.strip()
        for p in re.split(r"\s*\|\|\|\s*|\s*\|\s*|\s*;\s*|\n+", pred)
        if p.strip()
    ]
    if len(parts) < target_n:
        expanded = []
        for p in parts:
            expanded.extend(
                x.strip()
                for x in re.split(r",\s+(?:and\s+)?|\s+&\s+", p)
                if x.strip()
            )
        parts = expanded
    if len(parts) < target_n:
        expanded = []
        for p in parts:
            expanded.extend(x.strip() for x in re.split(r"\s+and\s+", p) if x.strip())
        parts = expanded
    if len(parts) < target_n and not re.fullmatch(
        r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?%?", pred.strip()
    ):
        expanded = []
        for p in parts:
            expanded.extend(x.strip() for x in p.split(",") if x.strip())
        parts = expanded
    return parts


def reward(text, gold):
    pred = answer(text)
    if not pred:
        return 0.0
    gold_str = str(gold)
    if "|||" in gold_str:
        gold_parts = [normalized(p) for p in gold_str.split("|||") if p.strip()]
        if len(gold_parts) > 1:
            if normalized(pred) == normalized(gold_str):
                return 1.0
            parts = _split_multi(pred, len(gold_parts))
            return float(
                Counter(normalized(p) for p in parts if p.strip())
                == Counter(gold_parts)
            )
    return float(normalized(pred) == normalized(gold_str))


def convert(folder, split, dest):
    counts = {"rows": 0, "no_boxes": 0, "max_prompt_chars": 0}
    dest.parent.mkdir(exist_ok=True, parents=True)
    with (folder / (split + ".jsonl")).open() as src, dest.open("w") as dst:
        for line in src:
            r = json.loads(line)
            path = (folder / r["images"][0]).resolve(strict=True)
            boxes = regions(r)
            with Image.open(path) as im:
                for k, (_, coords) in boxes.items():
                    x, y, right, bottom = coords
                    if not (
                        max(0, x) < min(im.width, right)
                        and max(0, y) < min(im.height, bottom)
                    ):
                        raise ValueError((r["id"], k, coords, im.size))
            text = prompt(r)
            counts["rows"] += 1
            counts["no_boxes"] += int(not boxes)
            counts["max_prompt_chars"] = max(counts["max_prompt_chars"], len(text))
            ex = {
                "messages": [{"role": "user", "content": text}],
                "images": [str(path)],
                "solution": r["solution"],
                "region_map": json.dumps(boxes, ensure_ascii=False),
                "record_id": r["id"],
            }
            print(json.dumps(ex, ensure_ascii=False), file=dst)
    print(
        f"[DATA ] {split} | rows={counts['rows']} | no_boxes={counts['no_boxes']} | max_prompt_chars={counts['max_prompt_chars']}"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("split")
    cli.add_argument("dest", type=Path)
    a = cli.parse_args()
    convert(a.folder, a.split, a.dest)
