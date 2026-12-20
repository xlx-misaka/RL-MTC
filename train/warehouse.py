"""Warehouse prompt templates and deterministic checks. Inputs require external region annotations."""

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

PROMPTS = json.loads(Path(__file__).with_name("warehouse_prompts.json").read_text())
TOOLS = {"crop_sku_rows", "zoom_qty_cell", "collect_multi_rows", "crop_order_no"}
ANOMALIES = {"单号冲突", "数量差异", "同 SKU 分行", "缺值遮挡"}


def quantity(value):
    if type(value) not in (int, float):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() and number >= 0 else None


def totals(document):
    grouped = defaultdict(list)
    for item in document["items"]:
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
