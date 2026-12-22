"""Warehouse prompt templates and deterministic checks.

All inputs require trusted external region annotations.
"""

from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal
from typing import Any

from PIL import Image

from rlmtc import CONFIG_DIR

PROMPTS: dict[str, str] = json.loads(
    (CONFIG_DIR / "warehouse_prompts.json").read_text(encoding="utf-8")
)
TOOLS = frozenset({"crop_sku_rows", "zoom_qty_cell", "collect_multi_rows", "crop_order_no"})
ANOMALIES = frozenset({"单号冲突", "数量差异", "同 SKU 分行", "缺值遮挡"})
MAX_EVIDENCE_PIXELS = 32_000_000


def quantity(value: Any) -> Decimal | None:
    if type(value) not in (int, float):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() and number >= 0 else None


def totals(document: dict[str, Any]) -> dict[tuple[str, Any], Decimal | None]:
    grouped: dict[tuple[str, Any], list[Decimal | None]] = defaultdict(list)
    seen_rows: set[int] = set()
    for item in document["items"]:
        index = item.get("row_index")
        if "row_index" in item:
            if type(index) is not int or index < 1 or index in seen_rows:
                raise ValueError("Duplicate or invalid row_index requires manual review")
            seen_rows.add(index)
        if not item.get("sku_code"):
            raise ValueError("Unknown SKU requires manual review")
        key = (item["sku_code"], item.get("spec"))
        grouped[key].append(None if item.get("issue") else quantity(item.get("qty")))
    return {
        key: None if None in values else sum((v for v in values if v is not None), Decimal(0))
        for key, values in grouped.items()
    }


def blind_prompt(target: str, anomaly: str, tool: str) -> str:
    """Build a blind verification prompt containing only target, anomaly, and tool."""
    if tool not in TOOLS or anomaly not in ANOMALIES:
        raise ValueError("Unknown tool or anomaly")
    return (
        PROMPTS["verify"]
        .replace("{tool}", tool)
        .replace("{anomaly_type}", anomaly)
        .replace("{target_sku_or_field}", target)
    )


def reconcile(
    target: str,
    preliminary: dict[str, Any],
    audit: dict[str, Any],
    *,
    order_number: bool = False,
) -> dict[str, Any]:
    """Require exact independent agreement, including status and row sums."""
    manual = {"verdict": "manual_review", "difference": None}
    if not target or not isinstance(preliminary, dict) or not isinstance(audit, dict):
        return manual
    if preliminary.get("target") != target or audit.get("target") != target:
        return manual
    values: list[Any] = []
    for side in ("outbound", "received"):
        rows = audit.get(f"{side}_rows")
        if not isinstance(rows, list) or not rows:
            return manual
        first = preliminary.get(f"{side}_value")
        total = audit.get(f"{side}_total")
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
            numbers = [quantity(item) for item in rows]
            total = quantity(total)
            if (
                total is None
                or None in numbers
                or quantity(first) != total
                or sum(item for item in numbers if item is not None) != total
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


def crop_evidence(
    outbound: Image.Image,
    received: Image.Image,
    target: str,
    call: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
) -> dict[str, Image.Image]:
    """Crop trusted paired annotations, never model-provided coordinates."""
    if not isinstance(call, dict) or set(call) != {"tool", "ids"}:
        raise ValueError("Expected one tool and IDs")
    tool, ids = call["tool"], call["ids"]
    if not isinstance(tool, str) or tool not in TOOLS or not target:
        raise ValueError("Unknown tool or target")
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 8
        or not all(isinstance(item, str) and item for item in ids)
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
    crops: dict[str, list[list[int]]] = {}
    for side, image in (("outbound", outbound), ("received", received)):
        boxes: list[list[int]] = []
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
                or not all(type(coord) is int for coord in box)
            ):
                raise ValueError("Expected integer pixel coordinates")
            left, top, right, bottom = box
            if not (
                0 <= left < right <= image.width and 0 <= top < bottom <= image.height
            ):
                raise ValueError("Invalid evidence bounds")
        crops[side] = boxes
    result: dict[str, Image.Image] = {}
    for side, image in (("outbound", outbound), ("received", received)):
        boxes = crops[side]
        width = max(right - left for left, _, right, _ in boxes)
        height = sum(bottom - top for _, top, _, bottom in boxes)
        scale = 2 if tool == "zoom_qty_cell" else 1
        if width * height * scale**2 > MAX_EVIDENCE_PIXELS:
            raise ValueError("Evidence image too large")
        canvas = Image.new("RGB", (width, height), "white")
        offset_y = 0
        for box in boxes:
            left, top, right, bottom = box
            with image.crop((left, top, right, bottom)) as part:
                canvas.paste(part, (0, offset_y))
                offset_y += part.height
        result[side] = (
            canvas
            if scale == 1
            else canvas.resize(
                (width * scale, height * scale),
                Image.Resampling.LANCZOS,
            )
        )
    return result
