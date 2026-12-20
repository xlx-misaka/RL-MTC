"""Warehouse prompt templates and deterministic checks. Inputs require external region annotations."""

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from PIL import Image

PROMPTS = json.loads(
    Path(__file__).with_name("warehouse_prompts.json").read_text(encoding="utf-8")
)
TOOLS = {"crop_sku_rows", "zoom_qty_cell", "collect_multi_rows", "crop_order_no"}
ANOMALIES = {"单号冲突", "数量差异", "同 SKU 分行", "缺值遮挡"}


def quantity(value):
    if type(value) not in (int, float):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() and number >= 0 else None


def totals(document):
    grouped = defaultdict(list)
    seen_rows = set()
    for item in document["items"]:
        index = item.get("row_index")
        if "row_index" in item:
            if type(index) is not int or index < 1 or index in seen_rows:
                raise ValueError(
                    "Duplicate or invalid row_index requires manual review"
                )
            seen_rows.add(index)
        if not item.get("sku_code"):
            raise ValueError("Unknown SKU requires manual review")
        key = (item["sku_code"], item.get("spec"))
        grouped[key].append(None if item.get("issue") else quantity(item.get("qty")))
    return {
        key: None if None in values else sum(values) for key, values in grouped.items()
    }


def blind_prompt(target, anomaly, tool):
    """Target is the field name or SKU/spec, never a predicted value."""
    if tool not in TOOLS or anomaly not in ANOMALIES:
        raise ValueError("Unknown tool or anomaly")
    return (
        PROMPTS["verify"]
        .replace("{tool}", tool)
        .replace("{anomaly_type}", anomaly)
        .replace("{target_sku_or_field}", target)
    )


def reconcile(target, preliminary, audit, *, order_number=False):
    """Require exact independent agreement, including status and row sums."""
    manual = {"verdict": "manual_review", "difference": None}
    if not target or not isinstance(preliminary, dict) or not isinstance(audit, dict):
        return manual
    if preliminary.get("target") != target or audit.get("target") != target:
        return manual
    values = []
    for side in ("outbound", "received"):
        rows = audit.get(side + "_rows")
        if not isinstance(rows, list) or not rows:
            return manual
        first = preliminary.get(side + "_value")
        total = audit.get(side + "_total")
        if order_number:
            if (
                not isinstance(total, str)
                or not total.strip()
                or total.strip().lower() == "null"
                or rows != [total]
                or first != total
            ):
                return manual
        else:
            numbers = [quantity(n) for n in rows]
            total = quantity(total)
            if (
                total is None
                or None in numbers
                or quantity(first) != total
                or sum(n for n in numbers if n is not None) != total
            ):
                return manual
        values.append(total)
    status = "consistent" if values[0] == values[1] else "mismatch"
    if preliminary.get("status") != status or audit.get("verdict") != status:
        return manual
    return {
        "verdict": status,
        "difference": None if order_number else str(values[1] - values[0]),
    }


def crop_evidence(outbound, received, target, call, candidates):
    """Crop trusted paired annotations, never model-provided coordinates.

    Each ID binds a tool and target to two ordered lists of [left,top,right,bottom]
    pixel boxes. For zoom_qty_cell the first box is the matching column header.
    """
    if not isinstance(call, dict) or set(call) != {"tool", "ids"}:
        raise ValueError("Expected one tool and IDs")
    tool, ids = call["tool"], call["ids"]
    if not isinstance(tool, str) or tool not in TOOLS or not target:
        raise ValueError("Unknown tool or target")
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 8
        or not all(isinstance(i, str) and i for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected 1-8 distinct region IDs")
    allowed = {
        key
        for key, region in candidates.items()
        if region.get("target") == target and region.get("tool") == tool
    }
    if not set(ids) <= allowed or (
        tool == "collect_multi_rows" and set(ids) != allowed
    ):
        raise ValueError("Invalid or incomplete target selection")
    if tool != "collect_multi_rows" and len(ids) != 1:
        raise ValueError("Only multi-row collection takes multiple pairs")
    crops = {}
    for side, image in (("outbound", outbound), ("received", received)):
        boxes = []
        for key in ids:
            region = candidates[key].get(side)
            if (
                not isinstance(region, list)
                or not region
                or (tool == "zoom_qty_cell" and len(region) != 2)
            ):
                raise ValueError("Missing evidence or quantity header")
            boxes.extend(region)
        for box in boxes:
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(type(x) is int for x in box)
            ):
                raise ValueError("Expected integer pixel coordinates")
            left, top, right, bottom = box
            if not (
                0 <= left < right <= image.width and 0 <= top < bottom <= image.height
            ):
                raise ValueError("Invalid evidence bounds")
        crops[side] = boxes
    result = {}
    for side, image in (("outbound", outbound), ("received", received)):
        boxes = crops[side]
        width = max(r - l for l, _, r, _ in boxes)
        height = sum(b - t for _, t, _, b in boxes)
        scale = 2 if tool == "zoom_qty_cell" else 1
        if width * height * scale**2 > 32_000_000:
            raise ValueError("Evidence image too large")
        canvas = Image.new("RGB", (width, height), "white")
        y = 0
        for box in boxes:
            with image.crop(tuple(box)) as part:
                canvas.paste(part, (0, y))
                y += part.height
        result[side] = (
            canvas
            if scale == 1
            else canvas.resize(
                (width * scale, height * scale), Image.Resampling.LANCZOS
            )
        )
    return result
