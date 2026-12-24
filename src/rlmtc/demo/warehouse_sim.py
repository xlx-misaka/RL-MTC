"""7 photorealistic warehouse dual-document scenarios backed by real checks.py primitives.

Upgraded renderer produces warm-paper scanned warehouse slips with subtle grain,
Code-128 style barcodes, multi-column printed grids, footer inspection stamps,
realistic kraft tape seals / ink smudges, plus exact pixel geometry telemetry
and structured 8B vs 4B dual-agent collaboration streams.
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from rlmtc.warehouse.checks import (
    PROMPTS,
    blind_prompt,
    crop_evidence,
    reconcile,
    totals,
)
from rlmtc.warehouse.library import DEFAULT_LIBRARY_DIR, WarehouseDocumentLibrary

_FONT_REG_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/arphic-gbsn00lp/gbsn00lp.ttf",
)
_FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/arphic-gbsn00lp/gbsn00lp.ttf",
)

SLIP_W = 840
SLIP_H = 590
COL_X = [28, 72, 206, 424, 496, 558, 668, 812]
COL_HEADERS = ["#", "商品编码 SKU", "品名与规格", "库位", "单位", "数量", "备注"]


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_BOLD_CANDIDATES if bold else _FONT_REG_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_paper_canvas(seed_text: str) -> Image.Image:
    """Create a warm scanned-paper sheet with subtle deterministic fiber grain."""
    seed = int.from_bytes(hashlib.blake2b(seed_text.encode("utf-8"), digest_size=4).digest(), "little")
    rng = np.random.default_rng(seed)
    base = np.empty((SLIP_H, SLIP_W, 3), dtype=np.int16)
    base[..., 0] = 250
    base[..., 1] = 249
    base[..., 2] = 246
    grain = rng.integers(-3, 4, size=(SLIP_H, SLIP_W, 1), dtype=np.int16)
    arr = np.clip(base + grain, 238, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _draw_barcode(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, text: str) -> None:
    """Draw a deterministic crisp Code-128 style barcode."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    bits: list[int] = [1, 1, 0, 1, 0]
    for b in digest[:16]:
        for shift in range(8):
            bits.append((b >> shift) & 1)
    bits.extend([1, 0, 1, 1, 1])
    bar_w = max(1, w // len(bits))
    cx = x
    for idx, bit in enumerate(bits):
        if bit == 1 and cx + bar_w <= x + w:
            draw.rectangle((cx, y, cx + bar_w - (1 if bar_w > 2 else 0), y + h), fill=(17, 24, 39))
        cx += bar_w + (0 if idx % 3 else 0)


def _draw_footer_stamp(base: Image.Image, cx: int, cy: int, org: str, label: str) -> None:
    """Overlay a realistic tilted semi-transparent red circular warehouse stamp in footer."""
    size = 112
    stamp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    mid = size // 2
    red = (196, 36, 44, 175)
    d.ellipse((6, 6, size - 6, size - 6), outline=red, width=3)
    d.ellipse((12, 12, size - 12, size - 12), outline=red, width=1)
    f_org = _load_font(10, bold=True)
    f_lbl = _load_font(13, bold=True)
    f_star = _load_font(18, bold=True)
    d.text((mid, mid - 26), org, fill=red, font=f_org, anchor="mm")
    d.text((mid, mid - 3), "★", fill=red, font=f_star, anchor="mm")
    d.text((mid, mid + 20), label, fill=red, font=f_lbl, anchor="mm")
    rotated = stamp.rotate(14, resample=Image.Resampling.BICUBIC)
    canvas = base.convert("RGBA")
    canvas.alpha_composite(rotated, (cx - mid, cy - mid))
    base.paste(canvas.convert("RGB"))


def _draw_tape_seal(base: Image.Image, box: list[int], text: str = "封签 SEAL") -> None:
    """Draw a realistic kraft/amber adhesive tape seal with clipped diagonal stripes & shadow."""
    x1, y1, x2, y2 = box
    pad_x, pad_y = 6, 7
    tx1, ty1, tx2, ty2 = x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y
    tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)

    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((tx1 + 2, ty1 + 3, tx2 + 2, ty2 + 3), radius=4, fill=(15, 23, 42, 48))

    tape = Image.new("RGBA", (tw, th), (218, 166, 56, 248))
    td = ImageDraw.Draw(tape)
    for sx in range(-th, tw + th, 14):
        td.line((sx, th, sx + th, 0), fill=(192, 138, 32, 95), width=4)
    td.rounded_rectangle((0, 0, tw - 1, th - 1), radius=3, outline=(168, 118, 22, 255), width=2)
    f = _load_font(12, bold=True)
    td.text((tw // 2, th // 2), text, fill=(255, 251, 235, 255), font=f, anchor="mm")

    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), radius=3, fill=255)
    canvas = Image.alpha_composite(base.convert("RGBA"), shadow)
    canvas.paste(tape, (tx1, ty1), mask)
    base.paste(canvas.convert("RGB"))


def _draw_ink_smudge(base: Image.Image, box: list[int]) -> None:
    """Draw a realistic printer ink-fade / smudge over an unreadable cell."""
    x1, y1, x2, y2 = box
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle(
        (x1 + 10, y1 + 10, x2 - 10, y2 - 10),
        radius=4,
        fill=(214, 219, 226, 215),
        outline=(165, 174, 186, 180),
        width=1,
    )
    d.line((x1 + 14, y1 + 22, x2 - 14, y2 - 18), fill=(140, 149, 162, 150), width=5)
    d.line((x1 + 18, y2 - 15, x2 - 18, y1 + 16), fill=(160, 168, 180, 120), width=4)
    f = _load_font(11, bold=True)
    d.text(((x1 + x2) // 2, (y1 + y2) // 2), "污损/难辨", fill=(71, 85, 105, 235), font=f, anchor="mm")
    merged = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    base.paste(merged)


def _render_slip(
    *,
    doc_kind: str,
    title: str,
    subtitle_en: str,
    warehouse_from: str,
    warehouse_to: str,
    order_no: str,
    doc_date: str,
    operator: str,
    rows: list[dict[str, Any]],
    seal_rows: set[int] | None = None,
    blur_rows: set[int] | None = None,
    missing_rows: set[int] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render a photorealistic warm-paper warehouse slip and return exact layout boxes."""
    is_out = doc_kind == "outbound"
    accent = (79, 70, 229) if is_out else (2, 132, 199)
    qty_header = "出库数" if is_out else "实收数"

    img = _make_paper_canvas(f"{doc_kind}-{order_no}")
    d = ImageDraw.Draw(img)

    # Classic double-line printed border
    d.rectangle((12, 12, SLIP_W - 12, SLIP_H - 12), outline=(148, 163, 184), width=1)
    d.rectangle((16, 16, SLIP_W - 16, SLIP_H - 16), outline=(203, 213, 225), width=1)
    d.rectangle((12, 12, SLIP_W - 12, 20), fill=accent)

    f_title = _load_font(23, bold=True)
    f_en = _load_font(10, bold=True)
    f_lbl = _load_font(11, bold=True)
    f_meta = _load_font(12)
    f_no = _load_font(16, bold=True)
    f_th = _load_font(12, bold=True)
    f_sku = _load_font(13, bold=True)
    f_td = _load_font(12)
    f_qty = _load_font(15, bold=True)

    # Header left
    d.text((28, 34), title, fill=(15, 23, 42), font=f_title)
    d.text((28, 65), subtitle_en, fill=(100, 116, 139), font=f_en)
    d.line((28, 86, 540, 86), fill=accent, width=2)
    d.line((28, 90, 540, 90), fill=(203, 213, 225), width=1)

    # Header right: barcode + prominent order number box
    order_box = [558, 28, 812, 98]
    d.rectangle(order_box, fill=(255, 255, 255), outline=(100, 116, 139), width=1)
    _draw_barcode(d, 572, 35, 226, 26, order_no)
    d.text((572, 69), "单号", fill=(100, 116, 139), font=f_lbl)
    d.text((606, 65), order_no, fill=(15, 23, 42), font=f_no)

    # Meta row
    d.rectangle((28, 108, 812, 140), fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    d.text((40, 117), f"调出：{warehouse_from}", fill=(51, 65, 85), font=f_meta)
    d.text((235, 117), f"调入：{warehouse_to}", fill=(51, 65, 85), font=f_meta)
    d.text((442, 117), f"日期：{doc_date}", fill=(71, 85, 105), font=f_meta)
    d.text((656, 117), f"经办：{operator}", fill=(71, 85, 105), font=f_meta)

    # Printed Table Header
    hy1, hy2 = 156, 192
    d.rectangle((COL_X[0], hy1, COL_X[-1], hy2), fill=(30, 41, 59))
    hdrs = [*COL_HEADERS[:5], qty_header, COL_HEADERS[6]]
    for i, lbl in enumerate(hdrs):
        cx = (COL_X[i] + COL_X[i + 1]) // 2 if i in (0, 3, 4, 5) else COL_X[i] + 9
        anchor = "mm" if i in (0, 3, 4, 5) else "lm"
        d.text((cx, (hy1 + hy2) // 2), lbl, fill=(255, 255, 255), font=f_th, anchor=anchor)

    row_boxes: dict[int, list[int]] = {}
    qty_boxes: dict[int, list[int]] = {}
    sku_row_boxes: dict[str, list[list[int]]] = {}
    sku_qty_boxes: dict[str, list[list[int]]] = {}
    row_h = 50

    for idx, item in enumerate(rows):
        y1 = hy2 + idx * row_h
        y2 = y1 + row_h
        bg = (255, 255, 255) if idx % 2 == 0 else (246, 247, 250)
        d.rectangle((COL_X[0], y1, COL_X[-1], y2), fill=bg, outline=(203, 213, 225), width=1)
        for vx in COL_X[1:-1]:
            d.line((vx, y1, vx, y2), fill=(226, 232, 240), width=1)

        rno = int(item["row_index"])
        sku = str(item["sku_code"])
        spec_txt = f" · {item['spec']}" if item.get("spec") else ""
        desc = f"{item['item_name']}{spec_txt}"
        unit = str(item.get("unit") or ("箱" if item.get("spec") in ("箱", "瓶", "盒") else "件"))
        qty_str = "" if item.get("qty") is None else str(item["qty"])
        note = "字迹偏淡" if (blur_rows and rno in blur_rows) else (
            "封签覆盖" if (seal_rows and rno in seal_rows) else (
                "墨迹污损" if (missing_rows and rno in missing_rows) else "正常"
            )
        )
        note_color = (180, 83, 9) if note != "正常" else (100, 116, 139)

        d.text(((COL_X[0] + COL_X[1]) // 2, (y1 + y2) // 2), str(rno), fill=(100, 116, 139), font=f_td, anchor="mm")
        d.text((COL_X[1] + 9, (y1 + y2) // 2), sku, fill=(15, 23, 42), font=f_sku, anchor="lm")
        d.text((COL_X[2] + 9, (y1 + y2) // 2), desc, fill=(51, 65, 85), font=f_td, anchor="lm")
        d.text(((COL_X[3] + COL_X[4]) // 2, (y1 + y2) // 2), str(item.get("bin") or "-"), fill=(71, 85, 105), font=f_td, anchor="mm")
        d.text(((COL_X[4] + COL_X[5]) // 2, (y1 + y2) // 2), unit, fill=(100, 116, 139), font=f_td, anchor="mm")
        if qty_str and not (seal_rows and rno in seal_rows) and not (missing_rows and rno in missing_rows):
            d.text(((COL_X[5] + COL_X[6]) // 2, (y1 + y2) // 2), qty_str, fill=(15, 23, 42), font=f_qty, anchor="mm")
        d.text((COL_X[6] + 9, (y1 + y2) // 2), note, fill=note_color, font=f_td, anchor="lm")

        rb = [COL_X[0], y1, COL_X[-1], y2]
        qb = [COL_X[5], y1, COL_X[6], y2]
        row_boxes[rno] = rb
        qty_boxes[rno] = qb
        sku_row_boxes.setdefault(sku, []).append(rb)
        sku_qty_boxes.setdefault(sku, []).append(qb)

        if blur_rows and rno in blur_rows:
            crop = img.crop((COL_X[5] + 6, y1 + 4, COL_X[6] - 6, y2 - 4))
            img.paste(crop.filter(ImageFilter.GaussianBlur(radius=1.05)), (COL_X[5] + 6, y1 + 4))
        if missing_rows and rno in missing_rows:
            _draw_ink_smudge(img, qb)
        if seal_rows and rno in seal_rows:
            _draw_tape_seal(img, qb, "封签 SEAL")

    # Summary strip right under table
    sum_y = hy2 + len(rows) * row_h + 16
    total_qty = sum(int(r["qty"]) for r in rows if type(r.get("qty")) is int)
    has_issue = any(r.get("issue") for r in rows)
    d = ImageDraw.Draw(img)
    d.line((28, sum_y - 4, 812, sum_y - 4), fill=(203, 213, 225), width=1)
    summary_left = f"合计明细：{len(rows)} 行" + (
        "   |   表尾合计：存在污损/封签遮挡，需复核" if has_issue else f"   |   表尾印刷合计：{total_qty} 件"
    )
    d.text((30, sum_y + 4), summary_left, fill=(51, 65, 85), font=f_meta)

    # Signatures & clean footer red circular stamp (never overlaps table rows!)
    d.line((28, SLIP_H - 96, 812, SLIP_H - 96), fill=(226, 232, 240), width=1)
    d.text((30, SLIP_H - 70), "发货复核签字：________________    承运人签字：________________", fill=(71, 85, 105), font=f_meta)
    d.text((30, SLIP_H - 42), "打印时间：2026-12-24 09:42:18  ·  系统联：第一联（财务核销/存根）", fill=(148, 163, 184), font=f_lbl)
    _draw_footer_stamp(img, 730, SLIP_H - 64, "华东智慧仓配", "出库专用章" if is_out else "收货验收章")

    layout = {
        "order_box": order_box,
        "header_qty_box": [COL_X[5], hy1, COL_X[6], hy2],
        "row_boxes": row_boxes,
        "qty_boxes": qty_boxes,
        "sku_row_boxes": sku_row_boxes,
        "sku_qty_boxes": sku_qty_boxes,
    }
    return img, layout


def _doc_from_rows(doc_type: str, order_no: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "doc_type": doc_type,
        "transfer_order_no": order_no,
        "doc_issue": None,
        "items": [
            {
                "row_index": r["row_index"],
                "sku_code": r["sku_code"],
                "item_name": r["item_name"],
                "spec": r.get("spec"),
                "qty": r.get("qty"),
                "confidence": "low" if r.get("issue") else "high",
                "issue": r.get("issue"),
            }
            for r in rows
        ],
    }


def _row_status_meta(
    ov: Decimal | None,
    rv: Decimal | None,
    *,
    is_multi: bool = False,
) -> tuple[str, str, str]:
    if ov is None or rv is None:
        return "manual_review", "待复核", "manual_review"
    diff = rv - ov
    if diff < 0:
        return "mismatch", f"少收 {abs(diff)} 件", "diff"
    if diff > 0:
        return "mismatch", f"多收 {diff} 件", "diff"
    if is_multi:
        return "consistent", "一致 (多行汇总)", "consistent"
    return "consistent", "一致", "consistent"


@dataclass(slots=True)
class _ItemAuditDetail:
    target: str
    sku_code: str
    item_name: str
    spec: str | None
    outbound_qty: int | None
    received_qty: int | None
    difference: int | None
    status: str
    badge: str
    bucket: str
    anomaly: str
    tool: str
    call: dict[str, Any]
    preliminary: dict[str, Any]
    audit: dict[str, Any]
    blind_prompt_text: str
    verdict: dict[str, Any]
    reason: str
    steps_zh: list[dict[str, str]]
    agent_stream: list[dict[str, Any]]
    sample_query: str


@dataclass(slots=True)
class _WarehouseSample:
    case_id: str
    dropdown_label: str
    summary_line: str
    order_no_out: str
    order_no_rec: str
    order_conflict: bool
    outbound_img: Image.Image
    received_img: Image.Image
    out_layout: dict[str, Any]
    rec_layout: dict[str, Any]
    outbound_doc: dict[str, Any]
    received_doc: dict[str, Any]
    candidates: dict[str, dict[str, Any]]
    items: list[_ItemAuditDetail]
    default_target: str
    default_query: str
    timings: dict[str, float]


def _make_item_detail(
    *,
    sku: str,
    item_name: str,
    spec: str | None,
    out_rows: list[int],
    rec_rows: list[int | None],
    anomaly: str,
    tool: str,
    call: dict[str, Any],
    order_no: str | None = None,
    order_out: str | None = None,
    order_rec: str | None = None,
    reason: str,
    sample_query: str,
    planner_thought: str,
) -> _ItemAuditDetail:
    if order_no is not None:
        pre = {
            "target": "transfer_order_no",
            "outbound_value": order_out,
            "received_value": order_rec,
            "status": "mismatch",
            "reason": reason,
        }
        aud = {
            "target": "transfer_order_no",
            "outbound_rows": [order_out],
            "received_rows": [order_rec],
            "outbound_total": order_out,
            "received_total": order_rec,
            "verdict": "mismatch",
            "evidence_note": reason,
        }
        ver = reconcile("transfer_order_no", pre, aud, order_number=True)
        bp = blind_prompt("transfer_order_no", "单号冲突", "crop_order_no")
        steps = [
            {"role": "视觉解析", "color": "indigo", "text": f"识别出库单号 {order_out}、实收单号 {order_rec}（严格保留前导零）。"},
            {"role": "视觉规划", "color": "purple", "text": f"单号末位冲突，选中表头单号区并请求 {tool}({', '.join(call['ids'])})。"},
            {"role": "工具执行", "color": "teal", "text": "后端按可信坐标裁剪双侧表头条码与调拨单号区域。"},
            {"role": "独立盲审", "color": "blue", "text": f"零锚定原样字符串核对：{order_out} ≠ {order_rec}，reconcile() 拦截并暂停本批次。"},
        ]
        stream = [
            {"agent": "8b", "role": "视觉解析专家", "model": "Qwen3-VL-8B-Instruct", "stage": 1, "latency": "0.52s", "title": "读取双单表头与单号", "body": "提取调拨单号并严格保留前导零。", "kv": [["出库单号", str(order_out)], ["实收单号", str(order_rec)]]},
            {"agent": "rule", "role": "规则对账引擎", "model": "totals()", "stage": 2, "latency": "0.01s", "title": "单号不一致，触发批次熔断", "body": "明细数量虽相同，但单号末两位颠倒，按分流规范立即路由至规划器取证并暂停自动放行。", "kv": [["校验策略", "原样字符串"], ["分流决定", "暂停本批次"]]},
            {"agent": "4b", "role": "视觉取证规划器", "model": "Qwen3-VL-4B · GRPO-50", "stage": 3, "latency": "0.31s", "title": f"请求 {tool}", "body": planner_thought, "tool": call, "kv": [["工具", tool], ["协议校验", "✓ 可信坐标"]]},
            {"agent": "8b", "role": "独立盲审专家", "model": "Qwen3-VL-8B-Instruct", "stage": 4, "latency": "0.49s", "title": "零锚定复核单号", "body": f"不接收初读数字，仅据双侧表头高清图确认：{order_out} ≠ {order_rec}。", "badge": "零锚定隔离盲审", "kv": [["复核出库", str(order_out)], ["复核实收", str(order_rec)]]},
            {"agent": "rule", "role": "确定性终审引擎", "model": "reconcile()", "stage": 5, "latency": "0.01s", "title": "差异拦截 · 暂停批次", "body": reason, "verdict": "mismatch", "kv": [["双模型交叉核验", "✓ 结论一致"], ["最终处置", "mismatch"]]},
        ]
        return _ItemAuditDetail("transfer_order_no", "transfer_order_no", item_name, None, None, None, None, "mismatch", "单号冲突", "diff", anomaly, tool, call, pre, aud, bp, ver, reason, steps, stream, sample_query)

    out_total = sum(out_rows)
    has_null = any(v is None for v in rec_rows)
    rec_total = None if has_null else sum(v for v in rec_rows if v is not None)
    status, badge, bucket = _row_status_meta(Decimal(out_total), None if rec_total is None else Decimal(rec_total), is_multi=(len(out_rows) > 1 or len(rec_rows) > 1))
    pre = {"target": sku, "outbound_value": out_total, "received_value": rec_total, "status": status, "reason": reason}
    aud = {"target": sku, "outbound_rows": out_rows, "received_rows": rec_rows, "outbound_total": out_total, "received_total": rec_total, "verdict": status, "evidence_note": reason}
    ver = reconcile(sku, pre, aud, order_number=False)
    bp = blind_prompt(sku, anomaly, tool)

    tool_desc = {
        "crop_sku_rows": "按可信坐标裁剪双侧完整商品行，去除无关干扰项。",
        "zoom_qty_cell": "带表头裁剪数量单元格并执行 2× LANCZOS 高清放大，防看串列。",
        "collect_multi_rows": "一次性收集同 SKU 跨库位的全部行并拼接对照。",
    }.get(tool, "返回高清局部证据图。")

    if status == "manual_review":
        s4 = f"独立盲审严守零脑补原则：出库 {out_total} 件，实收无法辨认置 null → 保留证据图转人工。"
        final_title = "存疑挂起 · 转人工复核"
    elif status == "mismatch":
        s4 = f"独立盲审复核出库 {out_rows}={out_total}、实收 {rec_rows}={rec_total}，reconcile() 确认为 {badge}。"
        final_title = f"差异拦截 · {badge}"
    else:
        s4 = f"独立盲审复核出库 {out_rows}={out_total}、实收 {rec_rows}={rec_total}，reconcile() 判定一致并放行。"
        final_title = "核验一致 · 自动放行"

    steps = [
        {"role": "视觉解析", "color": "indigo", "text": f"提取 {sku}：出库 {'+'.join(map(str, out_rows))}={out_total} 件，实收 {'待确认' if rec_total is None else '+'.join(map(str, rec_rows))+'='+str(rec_total)}。"},
        {"role": "视觉规划", "color": "purple", "text": f"GRPO-50 针对「{anomaly}」自主请求 {tool}({', '.join(call['ids'])})。"},
        {"role": "工具执行", "color": "teal", "text": tool_desc},
        {"role": "独立盲审", "color": "blue", "text": s4},
    ]
    stream = [
        {"agent": "8b", "role": "视觉解析专家", "model": "Qwen3-VL-8B-Instruct", "stage": 1, "latency": "0.61s", "title": f"逐行提取 {sku}", "body": "保留规格与库位，不自行合并或猜数。", "kv": [["出库读数", f"{'+'.join(map(str, out_rows))} = {out_total}"], ["实收读数", "null (待确认)" if rec_total is None else f"{'+'.join(map(str, rec_rows))} = {rec_total}"]]},
        {"agent": "rule", "role": "规则对账引擎", "model": "totals()", "stage": 2, "latency": "0.01s", "title": f"分流结果：{badge}", "body": f"按 (sku_code, spec) 精确分组求和，触发类型：{anomaly}。", "kv": [["差额(收−出)", "待核" if rec_total is None else str(rec_total - out_total)], ["路由", "路由至规划器取证" if status != "consistent" else "抽检核清"]]},
        {"agent": "4b", "role": "视觉取证规划器", "model": "Qwen3-VL-4B · GRPO-50", "stage": 3, "latency": "0.38s", "title": f"调用 {tool}", "body": planner_thought, "tool": call, "kv": [["工具", tool], ["执行策略", "2× 放大" if tool == "zoom_qty_cell" else "原比例裁剪"]]},
        {"agent": "8b", "role": "独立盲审专家", "model": "Qwen3-VL-8B-Instruct", "stage": 4, "latency": "0.54s", "title": "基于局部证据图独立复核", "body": s4, "badge": "零锚定隔离盲审", "kv": [["盲审出库", str(out_rows)], ["盲审实收", str(rec_rows)]]},
        {"agent": "rule", "role": "确定性终审引擎", "model": "reconcile()", "stage": 5, "latency": "0.01s", "title": final_title, "body": reason, "verdict": status, "kv": [["双模型交叉核验", "✓ 严格一致"], ["行合计校验", "✓ 通过" if status != "manual_review" else "⚠ 置 null 兜底"]]},
    ]
    return _ItemAuditDetail(sku, sku, item_name, spec, out_total, rec_total, None if rec_total is None else rec_total - out_total, status, badge, bucket, anomaly, tool, call, pre, aud, bp, ver, reason, steps, stream, sample_query)


def _create_samples() -> list[_WarehouseSample]:
    samples: list[_WarehouseSample] = []

    # 01 综合差异
    out_r1 = [
        {"row_index": 1, "sku_code": "SOCK-BLK-M", "item_name": "黑色运动袜", "spec": "M", "bin": "A-01", "unit": "双", "qty": 48},
        {"row_index": 2, "sku_code": "SOCK-WHT-L", "item_name": "白色运动袜", "spec": "L", "bin": "A-02", "unit": "双", "qty": 30},
        {"row_index": 3, "sku_code": "SOCK-GRY-M", "item_name": "灰色运动袜", "spec": "M", "bin": "A-04", "unit": "双", "qty": 12},
        {"row_index": 4, "sku_code": "SOCK-BLU-L", "item_name": "蓝色运动袜", "spec": "L", "bin": "B-01", "unit": "双", "qty": 24},
        {"row_index": 5, "sku_code": "SOCK-BLK-L", "item_name": "黑色运动袜", "spec": "L", "bin": "B-03", "unit": "双", "qty": 20},
    ]
    rec_r1 = [
        {"row_index": 1, "sku_code": "SOCK-BLK-L", "item_name": "黑色运动袜", "spec": "L", "bin": "B-03", "unit": "双", "qty": 20},
        {"row_index": 2, "sku_code": "SOCK-BLU-L", "item_name": "蓝色运动袜", "spec": "L", "bin": "B-01", "unit": "双", "qty": 26},
        {"row_index": 3, "sku_code": "SOCK-GRY-M", "item_name": "灰色运动袜", "spec": "M", "bin": "A-04", "unit": "双", "qty": None, "issue": "blurry"},
        {"row_index": 4, "sku_code": "SOCK-WHT-L", "item_name": "白色运动袜", "spec": "L", "bin": "A-02", "unit": "双", "qty": 30},
        {"row_index": 5, "sku_code": "SOCK-BLK-M", "item_name": "黑色运动袜", "spec": "M", "bin": "A-01", "unit": "双", "qty": 46},
    ]
    oi1, ol1 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="杭州城西分仓", order_no="TR-00261224-001", doc_date="2026-12-24", operator="林志远", rows=out_r1)
    ri1, rl1 = _render_slip(doc_kind="received", title="杭州城西分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="杭州城西分仓", order_no="TR-00261224-001", doc_date="2026-12-24", operator="陈晓敏", rows=rec_r1, missing_rows={3})
    cands1 = {
        "Q_BLK_M": {"label": "SOCK-BLK-M 数量格(2×)", "target": "SOCK-BLK-M", "tool": "zoom_qty_cell", "outbound": [ol1["header_qty_box"], ol1["qty_boxes"][1]], "received": [rl1["header_qty_box"], rl1["qty_boxes"][5]]},
        "R_BLK_M": {"label": "SOCK-BLK-M 整行", "target": "SOCK-BLK-M", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][1]], "received": [rl1["row_boxes"][5]]},
        "R_WHT_L": {"label": "SOCK-WHT-L 整行", "target": "SOCK-WHT-L", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][2]], "received": [rl1["row_boxes"][4]]},
        "R_GRY_M": {"label": "SOCK-GRY-M 整行(污损)", "target": "SOCK-GRY-M", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][3]], "received": [rl1["row_boxes"][3]]},
        "R_BLU_L": {"label": "SOCK-BLU-L 整行", "target": "SOCK-BLU-L", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][4]], "received": [rl1["row_boxes"][2]]},
        "R_BLK_L": {"label": "SOCK-BLK-L 整行", "target": "SOCK-BLK-L", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][5]], "received": [rl1["row_boxes"][1]]},
    }
    items1 = [
        _make_item_detail(sku="SOCK-BLK-M", item_name="黑色运动袜", spec="M", out_rows=[48], rec_rows=[46], anomaly="数量差异", tool="zoom_qty_cell", call={"tool": "zoom_qty_cell", "ids": ["Q_BLK_M"]}, reason="跨行对齐核清：出库第 1 行 48 双，实收第 5 行 46 双，少收 2 件。", sample_query="SOCK-BLK-M 为什么少了 2 件?", planner_thought="检测到同编码含 M/L 双规格且两单行序颠倒，选择 zoom_qty_cell 带表头 2× 放大避免串读。"),
        _make_item_detail(sku="SOCK-WHT-L", item_name="白色运动袜", spec="L", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_WHT_L"]}, reason="跨行序匹配核对一致：双方均为 30 双。", sample_query="SOCK-WHT-L 数量一致吗?", planner_thought="裁剪双侧完整商品行做快速对齐核查。"),
        _make_item_detail(sku="SOCK-GRY-M", item_name="灰色运动袜", spec="M", out_rows=[12], rec_rows=[None], anomaly="缺值遮挡", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_GRY_M"]}, reason="实收数量栏被墨迹污损无法 100% 辨认，零脑补置 null 并保留双侧局部图交人工复核。", sample_query="SOCK-GRY-M 的实收数量能确认吗?", planner_thought="初读标明 issue='blurry'，请求整行裁剪保留上下文供盲审确认是否可辨认，严禁猜测。"),
        _make_item_detail(sku="SOCK-BLU-L", item_name="蓝色运动袜", spec="L", out_rows=[24], rec_rows=[26], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLU_L"]}, reason="裁剪双侧行核清：出库 24 双，实收 26 双，多收 2 件。", sample_query="SOCK-BLU-L 实收多了几件?", planner_thought="请求 crop_sku_rows 精确核验实收多发数量，防止漏记入账。"),
        _make_item_detail(sku="SOCK-BLK-L", item_name="黑色运动袜", spec="L", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLK_L"]}, reason="与 M 码严格隔离核对：L 码双方均为 20 双。", sample_query="SOCK-BLK-L 与 M 码区分开了吗?", planner_thought="裁剪整行确认规格列为 L 码，避免与 M 码混淆。"),
    ]
    samples.append(_WarehouseSample("01", "TR-00261224-001 · 杭州城西分仓", "华东智慧总仓 → 杭州城西分仓 · 2026-12-24 · 5 项明细待核验", "TR-00261224-001", "TR-00261224-001", False, oi1, ri1, ol1, rl1, _doc_from_rows("outbound", "TR-00261224-001", out_r1), _doc_from_rows("received", "TR-00261224-001", rec_r1), cands1, items1, "SOCK-BLK-M", "SOCK-BLU-L 实收多了几件?", {"extract": 1.42, "rules": 0.01, "plan_crop": 0.68, "audit": 1.15}))

    # 02 少收差异 (thermal blur + zoom_qty_cell)
    out_r2 = [
        {"row_index": 1, "sku_code": "SKU-1011", "item_name": "矿泉水 550ml×24", "spec": "箱", "bin": "A-01", "unit": "箱", "qty": 30},
        {"row_index": 2, "sku_code": "SKU-1042-M", "item_name": "无糖乌龙茶", "spec": "M", "bin": "A-08", "unit": "箱", "qty": 48},
        {"row_index": 3, "sku_code": "SKU-1042-L", "item_name": "无糖乌龙茶", "spec": "L", "bin": "A-09", "unit": "箱", "qty": 20},
        {"row_index": 4, "sku_code": "SKU-1078", "item_name": "原味苏打水", "spec": "箱", "bin": "B-02", "unit": "箱", "qty": 16},
    ]
    rec_r2 = [
        {"row_index": 1, "sku_code": "SKU-1011", "item_name": "矿泉水 550ml×24", "spec": "箱", "bin": "A-01", "unit": "箱", "qty": 30},
        {"row_index": 2, "sku_code": "SKU-1042-M", "item_name": "无糖乌龙茶", "spec": "M", "bin": "A-08", "unit": "箱", "qty": 42},
        {"row_index": 3, "sku_code": "SKU-1042-L", "item_name": "无糖乌龙茶", "spec": "L", "bin": "A-09", "unit": "箱", "qty": 20},
        {"row_index": 4, "sku_code": "SKU-1078", "item_name": "原味苏打水", "spec": "箱", "bin": "B-02", "unit": "箱", "qty": 16},
    ]
    oi2, ol2 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="杭州西湖分仓", order_no="TR-00261224-002", doc_date="2026-12-24", operator="周明轩", rows=out_r2)
    ri2, rl2 = _render_slip(doc_kind="received", title="杭州西湖分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="杭州西湖分仓", order_no="TR-00261224-002", doc_date="2026-12-24", operator="张雨晴", rows=rec_r2, blur_rows={2})
    cands2 = {
        "Q_1042M": {"label": "SKU-1042-M 数量格(2×)", "target": "SKU-1042-M", "tool": "zoom_qty_cell", "outbound": [ol2["header_qty_box"], ol2["qty_boxes"][2]], "received": [rl2["header_qty_box"], rl2["qty_boxes"][2]]},
        "R_1011": {"label": "SKU-1011 整行", "target": "SKU-1011", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][1]], "received": [rl2["row_boxes"][1]]},
        "R_1042L": {"label": "SKU-1042-L 整行", "target": "SKU-1042-L", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][3]], "received": [rl2["row_boxes"][3]]},
        "R_1078": {"label": "SKU-1078 整行", "target": "SKU-1078", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][4]], "received": [rl2["row_boxes"][4]]},
    }
    items2 = [
        _make_item_detail(sku="SKU-1011", item_name="矿泉水 550ml×24", spec="箱", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1011"]}, reason="双方均为 30 箱，核对一致。", sample_query="SKU-1011 数量对吗?", planner_thought="裁剪整行复核无异常。"),
        _make_item_detail(sku="SKU-1042-M", item_name="无糖乌龙茶", spec="M", out_rows=[48], rec_rows=[42], anomaly="数量差异", tool="zoom_qty_cell", call={"tool": "zoom_qty_cell", "ids": ["Q_1042M"]}, reason="实收数字热敏偏淡，2× 放大确认出库 48 箱 vs 实收 42 箱，少收 6 件。", sample_query="SKU-1042-M 少收了几件?", planner_thought="热敏打印偏淡且紧邻 L 码行，调用 zoom_qty_cell 带表头 2× 放大核清数字 42。"),
        _make_item_detail(sku="SKU-1042-L", item_name="无糖乌龙茶", spec="L", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1042L"]}, reason="L 码双方均为 20 箱。", sample_query="SKU-1042-L 一致吗?", planner_thought="确认 L 码与 M 码严格隔离。"),
        _make_item_detail(sku="SKU-1078", item_name="原味苏打水", spec="箱", out_rows=[16], rec_rows=[16], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1078"]}, reason="双方均为 16 箱。", sample_query="SKU-1078 有差异吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("02", "TR-00261224-002 · 杭州西湖分仓", "华东智慧总仓 → 杭州西湖分仓 · 2026-12-24 · 4 项明细待核验", "TR-00261224-002", "TR-00261224-002", False, oi2, ri2, ol2, rl2, _doc_from_rows("outbound", "TR-00261224-002", out_r2), _doc_from_rows("received", "TR-00261224-002", rec_r2), cands2, items2, "SKU-1042-M", "SKU-1042-M 少收了几件?", {"extract": 1.18, "rules": 0.01, "plan_crop": 0.54, "audit": 0.96}))

    # 03 多收差异
    out_r3 = [
        {"row_index": 1, "sku_code": "SKU-1108-L", "item_name": "柔顺洗衣液 2kg", "spec": "瓶", "bin": "C-02", "unit": "瓶", "qty": 18},
        {"row_index": 2, "sku_code": "SKU-1122", "item_name": "抽纸 3 层×6", "spec": "提", "bin": "C-05", "unit": "提", "qty": 40},
        {"row_index": 3, "sku_code": "SKU-1139", "item_name": "厨房湿巾 80 抽", "spec": "包", "bin": "C-09", "unit": "包", "qty": 25},
    ]
    rec_r3 = [
        {"row_index": 1, "sku_code": "SKU-1108-L", "item_name": "柔顺洗衣液 2kg", "spec": "瓶", "bin": "C-02", "unit": "瓶", "qty": 22},
        {"row_index": 2, "sku_code": "SKU-1122", "item_name": "抽纸 3 层×6", "spec": "提", "bin": "C-05", "unit": "提", "qty": 40},
        {"row_index": 3, "sku_code": "SKU-1139", "item_name": "厨房湿巾 80 抽", "spec": "包", "bin": "C-09", "unit": "包", "qty": 25},
    ]
    oi3, ol3 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="宁波北仑分仓", order_no="TR-00261224-003", doc_date="2026-12-24", operator="王海涛", rows=out_r3)
    ri3, rl3 = _render_slip(doc_kind="received", title="宁波北仑分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="宁波北仑分仓", order_no="TR-00261224-003", doc_date="2026-12-24", operator="李思琪", rows=rec_r3)
    cands3 = {
        "Q_1108": {"label": "SKU-1108-L 数量格(2×)", "target": "SKU-1108-L", "tool": "zoom_qty_cell", "outbound": [ol3["header_qty_box"], ol3["qty_boxes"][1]], "received": [rl3["header_qty_box"], rl3["qty_boxes"][1]]},
        "R_1122": {"label": "SKU-1122 整行", "target": "SKU-1122", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][2]], "received": [rl3["row_boxes"][2]]},
        "R_1139": {"label": "SKU-1139 整行", "target": "SKU-1139", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][3]], "received": [rl3["row_boxes"][3]]},
    }
    items3 = [
        _make_item_detail(sku="SKU-1108-L", item_name="柔顺洗衣液 2kg", spec="瓶", out_rows=[18], rec_rows=[22], anomaly="数量差异", tool="zoom_qty_cell", call={"tool": "zoom_qty_cell", "ids": ["Q_1108"]}, reason="2× 放大核清出库 18 瓶、实收 22 瓶，多收 4 件，需发起补单或退回。", sample_query="SKU-1108-L 实收多了几件?", planner_thought="请求 zoom_qty_cell 核实实收多发 4 瓶，排除看错列风险。"),
        _make_item_detail(sku="SKU-1122", item_name="抽纸 3 层×6", spec="提", out_rows=[40], rec_rows=[40], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1122"]}, reason="双方均为 40 提。", sample_query="SKU-1122 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1139", item_name="厨房湿巾 80 抽", spec="包", out_rows=[25], rec_rows=[25], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1139"]}, reason="双方均为 25 包。", sample_query="SKU-1139 一致吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("03", "TR-00261224-003 · 宁波北仑分仓", "华东智慧总仓 → 宁波北仑分仓 · 2026-12-24 · 3 项明细待核验", "TR-00261224-003", "TR-00261224-003", False, oi3, ri3, ol3, rl3, _doc_from_rows("outbound", "TR-00261224-003", out_r3), _doc_from_rows("received", "TR-00261224-003", rec_r3), cands3, items3, "SKU-1108-L", "SKU-1108-L 实收多了几件?", {"extract": 1.05, "rules": 0.01, "plan_crop": 0.49, "audit": 0.88}))

    # 04 行序变化
    out_r4 = [
        {"row_index": 1, "sku_code": "TEA-GRN-S", "item_name": "龙井绿茶礼盒", "spec": "盒", "bin": "E-01", "unit": "盒", "qty": 12},
        {"row_index": 2, "sku_code": "TEA-BLK-M", "item_name": "正山小种红茶", "spec": "罐", "bin": "E-03", "unit": "罐", "qty": 28},
        {"row_index": 3, "sku_code": "TEA-OOL-L", "item_name": "大红袍乌龙茶", "spec": "罐", "bin": "E-06", "unit": "罐", "qty": 15},
        {"row_index": 4, "sku_code": "TEA-JSM-S", "item_name": "茉莉花茶", "spec": "袋", "bin": "E-08", "unit": "袋", "qty": 36},
    ]
    rec_r4 = [{**r, "row_index": i + 1} for i, r in enumerate([out_r4[3], out_r4[1], out_r4[0], out_r4[2]])]
    oi4, ol4 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="苏州园区分仓", order_no="TR-00261224-004", doc_date="2026-12-24", operator="林志远", rows=out_r4)
    ri4, rl4 = _render_slip(doc_kind="received", title="苏州园区分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="苏州园区分仓", order_no="TR-00261224-004", doc_date="2026-12-24", operator="陈晓敏", rows=rec_r4)
    cands4 = {
        "R_GRN": {"label": "TEA-GRN-S 跨行对齐", "target": "TEA-GRN-S", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][1]], "received": [rl4["row_boxes"][3]]},
        "R_BLK": {"label": "TEA-BLK-M 整行", "target": "TEA-BLK-M", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][2]], "received": [rl4["row_boxes"][2]]},
        "R_OOL": {"label": "TEA-OOL-L 跨行对齐", "target": "TEA-OOL-L", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][3]], "received": [rl4["row_boxes"][4]]},
        "R_JSM": {"label": "TEA-JSM-S 跨行对齐", "target": "TEA-JSM-S", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][4]], "received": [rl4["row_boxes"][1]]},
    }
    items4 = [
        _make_item_detail(sku="TEA-GRN-S", item_name="龙井绿茶礼盒", spec="盒", out_rows=[12], rec_rows=[12], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_GRN"]}, reason="出库第 1 行对齐实收第 3 行，均为 12 盒，零误报。", sample_query="TEA-GRN-S 行序打乱后数量一致吗?", planner_thought="跨行序对齐出库第 1 行与实收第 3 行验证一致。"),
        _make_item_detail(sku="TEA-BLK-M", item_name="正山小种红茶", spec="罐", out_rows=[28], rec_rows=[28], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLK"]}, reason="双方均为 28 罐。", sample_query="TEA-BLK-M 数量对吗?", planner_thought="对齐验证一致。"),
        _make_item_detail(sku="TEA-OOL-L", item_name="大红袍乌龙茶", spec="罐", out_rows=[15], rec_rows=[15], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_OOL"]}, reason="出库第 3 行对齐实收第 4 行，均为 15 罐。", sample_query="TEA-OOL-L 数量一致吗?", planner_thought="跨行序对齐验证一致。"),
        _make_item_detail(sku="TEA-JSM-S", item_name="茉莉花茶", spec="袋", out_rows=[36], rec_rows=[36], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_JSM"]}, reason="出库第 4 行对齐实收第 1 行，均为 36 袋。", sample_query="TEA-JSM-S 数量一致吗?", planner_thought="跨行序对齐验证一致。"),
    ]
    samples.append(_WarehouseSample("04", "TR-00261224-004 · 苏州园区分仓", "华东智慧总仓 → 苏州园区分仓 · 2026-12-24 · 4 项明细待核验", "TR-00261224-004", "TR-00261224-004", False, oi4, ri4, ol4, rl4, _doc_from_rows("outbound", "TR-00261224-004", out_r4), _doc_from_rows("received", "TR-00261224-004", rec_r4), cands4, items4, "TEA-GRN-S", "TEA-GRN-S 行序打乱后数量一致吗?", {"extract": 1.24, "rules": 0.01, "plan_crop": 0.0, "audit": 0.0}))

    # 05 同码分行
    out_r5 = [
        {"row_index": 1, "sku_code": "SKU-2081-L", "item_name": "低温鲜奶 950ml", "spec": "瓶", "bin": "A-03", "unit": "瓶", "qty": 15},
        {"row_index": 2, "sku_code": "SKU-2110", "item_name": "低温酸奶 180g×4", "spec": "组", "bin": "A-05", "unit": "组", "qty": 24},
        {"row_index": 3, "sku_code": "SKU-2081-L", "item_name": "低温鲜奶 950ml", "spec": "瓶", "bin": "B-11", "unit": "瓶", "qty": 25},
        {"row_index": 4, "sku_code": "SKU-2156", "item_name": "全脂纯牛奶 1L", "spec": "箱", "bin": "C-01", "unit": "箱", "qty": 18},
    ]
    rec_r5 = [
        {"row_index": 1, "sku_code": "SKU-2081-L", "item_name": "低温鲜奶 950ml", "spec": "瓶", "bin": "A-03", "unit": "瓶", "qty": 10},
        {"row_index": 2, "sku_code": "SKU-2110", "item_name": "低温酸奶 180g×4", "spec": "组", "bin": "A-05", "unit": "组", "qty": 24},
        {"row_index": 3, "sku_code": "SKU-2081-L", "item_name": "低温鲜奶 950ml", "spec": "瓶", "bin": "B-11", "unit": "瓶", "qty": 18},
        {"row_index": 4, "sku_code": "SKU-2156", "item_name": "全脂纯牛奶 1L", "spec": "箱", "bin": "C-01", "unit": "箱", "qty": 18},
        {"row_index": 5, "sku_code": "SKU-2081-L", "item_name": "低温鲜奶 950ml", "spec": "瓶", "bin": "C-05", "unit": "瓶", "qty": 12},
    ]
    oi5, ol5 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="南京冷链分仓", order_no="TR-00261224-005", doc_date="2026-12-24", operator="赵建国", rows=out_r5)
    ri5, rl5 = _render_slip(doc_kind="received", title="南京冷链分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="南京冷链分仓", order_no="TR-00261224-005", doc_date="2026-12-24", operator="孙嘉豪", rows=rec_r5)
    cands5 = {
        "M_GRP1": {"label": "SKU-2081-L 分行组 A", "target": "SKU-2081-L", "tool": "collect_multi_rows", "outbound": [ol5["row_boxes"][1]], "received": [rl5["row_boxes"][1]]},
        "M_GRP2": {"label": "SKU-2081-L 分行组 B", "target": "SKU-2081-L", "tool": "collect_multi_rows", "outbound": [ol5["row_boxes"][3]], "received": [rl5["row_boxes"][3], rl5["row_boxes"][5]]},
        "R_2110": {"label": "SKU-2110 整行", "target": "SKU-2110", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][2]], "received": [rl5["row_boxes"][2]]},
        "R_2156": {"label": "SKU-2156 整行", "target": "SKU-2156", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][4]], "received": [rl5["row_boxes"][4]]},
    }
    items5 = [
        _make_item_detail(sku="SKU-2081-L", item_name="低温鲜奶 950ml", spec="瓶", out_rows=[15, 25], rec_rows=[10, 18, 12], anomaly="同 SKU 分行", tool="collect_multi_rows", call={"tool": "collect_multi_rows", "ids": ["M_GRP1", "M_GRP2"]}, reason="跨库位多行拼接核清：出库 15+25=40，实收 10+18+12=40，一致自动放行。", sample_query="SKU-2081-L 分多行记录，总数一致吗?", planner_thought="同 SKU 分散在多个库位，协议要求一次性选全 M_GRP1 与 M_GRP2（漏选将被拦截）。"),
        _make_item_detail(sku="SKU-2110", item_name="低温酸奶 180g×4", spec="组", out_rows=[24], rec_rows=[24], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2110"]}, reason="核对一致：24 组。", sample_query="SKU-2110 数量对吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-2156", item_name="全脂纯牛奶 1L", spec="箱", out_rows=[18], rec_rows=[18], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2156"]}, reason="核对一致：18 箱。", sample_query="SKU-2156 数量对吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("05", "TR-00261224-005 · 南京冷链分仓", "华东智慧总仓 → 南京冷链分仓 · 2026-12-24 · 3 项明细待核验", "TR-00261224-005", "TR-00261224-005", False, oi5, ri5, ol5, rl5, _doc_from_rows("outbound", "TR-00261224-005", out_r5), _doc_from_rows("received", "TR-00261224-005", rec_r5), cands5, items5, "SKU-2081-L", "SKU-2081-L 分多行记录，总数一致吗?", {"extract": 1.31, "rules": 0.01, "plan_crop": 0.62, "audit": 1.08}))

    # 06 单号冲突
    out_r6 = [
        {"row_index": 1, "sku_code": "SKU-4001", "item_name": "烘焙咖啡豆 1kg", "spec": "袋", "bin": "D-01", "unit": "袋", "qty": 10},
        {"row_index": 2, "sku_code": "SKU-4022", "item_name": "可可粉 500g", "spec": "罐", "bin": "D-04", "unit": "罐", "qty": 16},
        {"row_index": 3, "sku_code": "SKU-4058", "item_name": "海盐焦糖糖浆", "spec": "瓶", "bin": "D-07", "unit": "瓶", "qty": 12},
    ]
    oi6, ol6 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="无锡太湖分仓", order_no="TR-00261224-006", doc_date="2026-12-24", operator="王海涛", rows=out_r6)
    ri6, rl6 = _render_slip(doc_kind="received", title="无锡太湖分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="无锡太湖分仓", order_no="TR-00261224-060", doc_date="2026-12-24", operator="李思琪", rows=out_r6)
    cands6 = {
        "HDR_NO": {"label": "表头条码与调拨单号区", "target": "transfer_order_no", "tool": "crop_order_no", "outbound": [ol6["order_box"]], "received": [rl6["order_box"]]},
        "R_4001": {"label": "SKU-4001 整行", "target": "SKU-4001", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][1]], "received": [rl6["row_boxes"][1]]},
        "R_4022": {"label": "SKU-4022 整行", "target": "SKU-4022", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][2]], "received": [rl6["row_boxes"][2]]},
        "R_4058": {"label": "SKU-4058 整行", "target": "SKU-4058", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][3]], "received": [rl6["row_boxes"][3]]},
    }
    items6 = [
        _make_item_detail(sku="transfer_order_no", item_name="调拨单号（保留前导零）", spec=None, out_rows=[], rec_rows=[], anomaly="单号冲突", tool="crop_order_no", call={"tool": "crop_order_no", "ids": ["HDR_NO"]}, order_no="TR-00261224-006", order_out="TR-00261224-006", order_rec="TR-00261224-060", reason="明细件数一致但单号末两位颠倒（006 ≠ 060），按分流规则暂停本批次核对。", sample_query="两张单据的调拨单号一致吗?", planner_thought="请求 crop_order_no 裁剪双侧条码与单号框，严格按原样字符串复核。"),
        _make_item_detail(sku="SKU-4001", item_name="烘焙咖啡豆 1kg", spec="袋", out_rows=[10], rec_rows=[10], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4001"]}, reason="单品数量均为 10 袋（批次因单号冲突暂停）。", sample_query="SKU-4001 数量一致吗?", planner_thought="批次已挂起，仅核验单品数值一致。"),
        _make_item_detail(sku="SKU-4022", item_name="可可粉 500g", spec="罐", out_rows=[16], rec_rows=[16], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4022"]}, reason="单品数量均为 16 罐（批次因单号冲突暂停）。", sample_query="SKU-4022 数量一致吗?", planner_thought="整行复核数值一致。"),
        _make_item_detail(sku="SKU-4058", item_name="海盐焦糖糖浆", spec="瓶", out_rows=[12], rec_rows=[12], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4058"]}, reason="单品数量均为 12 瓶（批次因单号冲突暂停）。", sample_query="SKU-4058 数量一致吗?", planner_thought="整行复核数值一致。"),
    ]
    samples.append(_WarehouseSample("06", "TR-00261224-006 · 无锡太湖分仓", "华东智慧总仓 → 无锡太湖分仓 · 2026-12-24 · 3 项明细待核验", "TR-00261224-006", "TR-00261224-060", True, oi6, ri6, ol6, rl6, _doc_from_rows("outbound", "TR-00261224-006", out_r6), _doc_from_rows("received", "TR-00261224-060", out_r6), cands6, items6, "transfer_order_no", "两张单据的调拨单号一致吗?", {"extract": 1.12, "rules": 0.01, "plan_crop": 0.45, "audit": 0.89}))

    # 07 封签遮挡 (BOX-L kraft tape seal!)
    out_r7 = [
        {"row_index": 1, "sku_code": "BOX-S", "item_name": "小号纸箱", "spec": "个", "bin": "P-01", "unit": "个", "qty": 30},
        {"row_index": 2, "sku_code": "BOX-M", "item_name": "中号纸箱", "spec": "个", "bin": "P-02", "unit": "个", "qty": 25},
        {"row_index": 3, "sku_code": "BOX-L", "item_name": "大号纸箱", "spec": "个", "bin": "P-05", "unit": "个", "qty": 20},
        {"row_index": 4, "sku_code": "TAPE-48", "item_name": "封箱透明胶带", "spec": "卷", "bin": "P-08", "unit": "卷", "qty": 50},
    ]
    rec_r7 = [
        {"row_index": 1, "sku_code": "BOX-S", "item_name": "小号纸箱", "spec": "个", "bin": "P-01", "unit": "个", "qty": 30},
        {"row_index": 2, "sku_code": "BOX-M", "item_name": "中号纸箱", "spec": "个", "bin": "P-02", "unit": "个", "qty": 25},
        {"row_index": 3, "sku_code": "BOX-L", "item_name": "大号纸箱", "spec": "个", "bin": "P-05", "unit": "个", "qty": None, "issue": "occluded"},
        {"row_index": 4, "sku_code": "TAPE-48", "item_name": "封箱透明胶带", "spec": "卷", "bin": "P-08", "unit": "卷", "qty": 50},
    ]
    oi7, ol7 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="城南包装分仓", order_no="TR-00261224-007", doc_date="2026-12-24", operator="林志远", rows=out_r7)
    ri7, rl7 = _render_slip(doc_kind="received", title="城南包装分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="城南包装分仓", order_no="TR-00261224-007", doc_date="2026-12-24", operator="陈晓敏", rows=rec_r7, seal_rows={3})
    cands7 = {
        "R_BOX_S": {"label": "BOX-S 整行", "target": "BOX-S", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][1]], "received": [rl7["row_boxes"][1]]},
        "R_BOX_M": {"label": "BOX-M 整行", "target": "BOX-M", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][2]], "received": [rl7["row_boxes"][2]]},
        "R_BOX_L": {"label": "BOX-L 整行（封签遮挡）", "target": "BOX-L", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][3]], "received": [rl7["row_boxes"][3]]},
        "R_TAPE": {"label": "TAPE-48 整行", "target": "TAPE-48", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][4]], "received": [rl7["row_boxes"][4]]},
    }
    items7 = [
        _make_item_detail(sku="BOX-S", item_name="小号纸箱", spec="个", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_S"]}, reason="双方均为 30 个，一致。", sample_query="BOX-S 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="BOX-M", item_name="中号纸箱", spec="个", out_rows=[25], rec_rows=[25], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_M"]}, reason="双方均为 25 个，一致。", sample_query="BOX-M 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="BOX-L", item_name="大号纸箱", spec="个", out_rows=[20], rec_rows=[None], anomaly="缺值遮挡", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_L"]}, reason="牛皮纸封签挡住了实收件数。模型严守零脑补原则未猜数，保留双侧局部图供人工核对。", sample_query="BOX-L 的实收数量能确认吗?", planner_thought="识别到牛皮纸封签覆盖实收格，调用 crop_sku_rows 留存双侧完整证据行供人工查验。"),
        _make_item_detail(sku="TAPE-48", item_name="封箱透明胶带", spec="卷", out_rows=[50], rec_rows=[50], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_TAPE"]}, reason="双方均为 50 卷，一致。", sample_query="TAPE-48 一致吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("07", "TR-00261224-007 · 城南包装分仓", "华东智慧总仓 → 城南包装分仓 · 2026-12-24 · 4 项明细待核验", "TR-00261224-007", "TR-00261224-007", False, oi7, ri7, ol7, rl7, _doc_from_rows("outbound", "TR-00261224-007", out_r7), _doc_from_rows("received", "TR-00261224-007", rec_r7), cands7, items7, "BOX-L", "BOX-L 的实收数量能确认吗?", {"extract": 1.21, "rules": 0.01, "plan_crop": 0.58, "audit": 0.94}))

    for sc in samples:
        totals(sc.outbound_doc)
        totals(sc.received_doc)
        for it in sc.items:
            crop_evidence(sc.outbound_img, sc.received_img, it.target, it.call, sc.candidates)
    return samples


class WarehouseDemoStore:
    """Serve built-in and disk-persisted custom transfer orders backed by checks.py."""

    def __init__(self, library_dir: Path = DEFAULT_LIBRARY_DIR) -> None:
        self.library = WarehouseDocumentLibrary(library_dir)
        self._samples: dict[str, _WarehouseSample] = {s.case_id: s for s in _create_samples()}
        self._order = list(self._samples.keys())
        self._materialize_builtins()

    def _materialize_builtins(self) -> None:
        for cid in self._order:
            sc = self._samples[cid]
            sku_items = [it for it in sc.items if it.target != "transfer_order_no"]
            meta = {
                "id": sc.case_id,
                "source": "builtin",
                "label": sc.dropdown_label,
                "summary": sc.summary_line,
                "order_no_out": sc.order_no_out,
                "order_no_rec": sc.order_no_rec,
                "order_conflict": sc.order_conflict,
                "item_count": len(sku_items),
            }
            self.library.materialize_builtin(
                cid,
                meta,
                sc.candidates,
                sc.outbound_img,
                sc.received_img,
            )
            disk_imgs = self.library.load_builtin_images(cid)
            if disk_imgs is not None:
                sc.outbound_img, sc.received_img = disk_imgs

    def _require(self, case_id: str) -> _WarehouseSample:
        sc = self._samples.get(case_id)
        if sc is None:
            raise KeyError(f"Unknown warehouse sample: {case_id}")
        return sc

    def _find_item(self, sc: _WarehouseSample, target: str | None) -> _ItemAuditDetail:
        if target:
            for it in sc.items:
                if it.target.casefold() == target.casefold():
                    return it
        for it in sc.items:
            if it.target == sc.default_target:
                return it
        return sc.items[0]

    def _resolve_query(self, sc: _WarehouseSample, query: str) -> _ItemAuditDetail:
        q = query.strip().casefold()
        if not q:
            return self._find_item(sc, sc.default_target)
        if any(tok in q for tok in ("单号", "order", "编号", "冲突", "条码")):
            for it in sc.items:
                if it.target == "transfer_order_no":
                    return it
        for it in sc.items:
            if it.target.casefold() in q or it.item_name.casefold() in q:
                return it
        return self._find_item(sc, sc.default_target)

    def _item_boxes(self, sc: _WarehouseSample, target: str) -> dict[str, list[list[int]]]:
        if target == "transfer_order_no":
            return {
                "outbound_rows": [sc.out_layout["order_box"]],
                "received_rows": [sc.rec_layout["order_box"]],
                "outbound_qty": [sc.out_layout["order_box"]],
                "received_qty": [sc.rec_layout["order_box"]],
            }
        return {
            "outbound_rows": sc.out_layout["sku_row_boxes"].get(target, []),
            "received_rows": sc.rec_layout["sku_row_boxes"].get(target, []),
            "outbound_qty": sc.out_layout["sku_qty_boxes"].get(target, []),
            "received_qty": sc.rec_layout["sku_qty_boxes"].get(target, []),
        }

    def _row_alignment(self, sc: _WarehouseSample, target: str) -> dict[str, Any]:
        if target == "transfer_order_no":
            return {"outbound_rows": [], "received_rows": [], "cross_order": False, "label": "表头单号与条码区"}
        out_idx = [int(r["row_index"]) for r in sc.outbound_doc.get("items", []) if str(r.get("sku_code")) == target]
        rec_idx = [int(r["row_index"]) for r in sc.received_doc.get("items", []) if str(r.get("sku_code")) == target]
        cross = bool(out_idx and rec_idx and out_idx != rec_idx)
        out_txt = "、".join(f"第{i}行" for i in out_idx) if out_idx else "无"
        rec_txt = "、".join(f"第{i}行" for i in rec_idx) if rec_idx else "无"
        return {
            "outbound_rows": out_idx,
            "received_rows": rec_idx,
            "cross_order": cross,
            "label": f"出库{out_txt} ↔ 实收{rec_txt}" + ("（跨行对齐）" if cross else ""),
        }

    def list_cases(self) -> dict[str, Any]:
        cases: list[dict[str, Any]] = []
        cases.extend(self.library.list_custom())
        for cid in self._order:
            sc = self._samples[cid]
            sku_items = [it for it in sc.items if it.target != "transfer_order_no"]
            cases.append(
                {
                    "id": sc.case_id,
                    "source": "builtin",
                    "label": sc.dropdown_label,
                    "summary": sc.summary_line,
                    "order_no_out": sc.order_no_out,
                    "order_no_rec": sc.order_no_rec,
                    "order_conflict": sc.order_conflict,
                    "has_regions": True,
                    "outbound_size": [sc.outbound_img.width, sc.outbound_img.height],
                    "received_size": [sc.received_img.width, sc.received_img.height],
                    "outbound_url": f"/api/warehouse/image/{sc.case_id}/outbound",
                    "received_url": f"/api/warehouse/image/{sc.case_id}/received",
                    "counts": {
                        "total": len(sku_items),
                        "consistent": sum(1 for i in sku_items if i.bucket == "consistent"),
                        "diff": sum(1 for i in sku_items if i.bucket == "diff"),
                        "manual_review": sum(1 for i in sku_items if i.bucket == "manual_review"),
                    },
                }
            )
        return {
            "cases": cases,
            "default_id": self._order[0],
            "library_dir": str(self.library.root),
        }

    def get_case(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._samples:
            return self.library.get_custom(case_id)
        sc = self._require(case_id)
        sku_items = [it for it in sc.items if it.target != "transfer_order_no"]
        items_json = [
            {
                "target": it.target,
                "sku_code": it.sku_code,
                "item_name": it.item_name,
                "spec": it.spec,
                "outbound_qty": it.outbound_qty,
                "received_qty": it.received_qty,
                "difference": it.difference,
                "status": it.status,
                "badge": it.badge,
                "bucket": it.bucket,
                "anomaly": it.anomaly,
                "tool": it.tool,
                "call": it.call,
                "preliminary": it.preliminary,
                "audit": it.audit,
                "blind_prompt": it.blind_prompt_text,
                "verdict": it.verdict,
                "reason": it.reason,
                "steps_zh": it.steps_zh,
                "agent_stream": it.agent_stream,
                "sample_query": it.sample_query,
                "row_alignment": self._row_alignment(sc, it.target),
                "boxes": self._item_boxes(sc, it.target),
            }
            for it in sc.items
        ]
        return {
            "id": sc.case_id,
            "source": "builtin",
            "has_regions": True,
            "label": sc.dropdown_label,
            "summary": sc.summary_line,
            "order_no_out": sc.order_no_out,
            "order_no_rec": sc.order_no_rec,
            "order_conflict": sc.order_conflict,
            "geometry": {
                "width": SLIP_W,
                "height": SLIP_H,
                "order_outbound": sc.out_layout["order_box"],
                "order_received": sc.rec_layout["order_box"],
                "all_outbound_rows": list(sc.out_layout["row_boxes"].values()),
                "all_received_rows": list(sc.rec_layout["row_boxes"].values()),
            },
            "counts": {
                "total": len(sku_items),
                "consistent": sum(1 for i in sku_items if i.bucket == "consistent"),
                "diff": sum(1 for i in sku_items if i.bucket == "diff"),
                "manual_review": sum(1 for i in sku_items if i.bucket == "manual_review"),
            },
            "default_target": sc.default_target,
            "default_query": sc.default_query,
            "timings": sc.timings,
            "items": items_json,
            "outbound_doc": sc.outbound_doc,
            "received_doc": sc.received_doc,
            "extract_prompt": PROMPTS["extract"],
        }

    def render_document_png(
        self,
        case_id: str,
        side: str,
        *,
        sku: str | None = None,
        annotated: bool = False,
    ) -> bytes:
        if side not in ("outbound", "received"):
            raise ValueError(f"Invalid side: {side}")
        if case_id not in self._samples:
            return self.library.load_custom_image_bytes(case_id, side)
        sc = self._require(case_id)
        base = sc.outbound_img if side == "outbound" else sc.received_img
        layout = sc.out_layout if side == "outbound" else sc.rec_layout
        if not sku and not annotated:
            return _png_bytes(base)
        canvas = base.convert("RGBA")
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        if sku:
            boxes = [layout["order_box"]] if sku == "transfer_order_no" else layout["sku_row_boxes"].get(sku, [])
            for box in boxes:
                d.rectangle(box, outline=(79, 70, 229, 240), fill=(79, 70, 229, 28), width=3)
        elif annotated:
            f_tag = _load_font(10, bold=True)
            for key, reg in sc.candidates.items():
                for box in reg[side]:
                    d.rectangle(box, outline=(79, 70, 229, 200), fill=(79, 70, 229, 18), width=2)
                x1, y1, _, _ = reg[side][0]
                d.rectangle((x1, max(0, y1 - 14), x1 + max(42, len(key) * 6 + 8), max(14, y1)), fill=(79, 70, 229, 215))
                d.text((x1 + 3, max(0, y1 - 13)), key, fill=(255, 255, 255, 255), font=f_tag)
        return _png_bytes(Image.alpha_composite(canvas, overlay).convert("RGB"))

    def render_evidence_png(
        self,
        case_id: str,
        side: str,
        *,
        target: str | None = None,
        tool: str | None = None,
        ids: list[str] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        sc = self._require(case_id)
        if side not in ("outbound", "received"):
            raise ValueError(f"Invalid side: {side}")
        item = self._find_item(sc, target)
        call = item.call if (tool is None and ids is None) else {"tool": tool or "", "ids": ids or []}
        pair = crop_evidence(sc.outbound_img, sc.received_img, item.target, call, sc.candidates)
        meta = {
            "target": item.target,
            "tool": call["tool"],
            "ids": call["ids"],
            "width": pair[side].width,
            "height": pair[side].height,
            "scale": 2 if call["tool"] == "zoom_qty_cell" else 1,
        }
        return _png_bytes(pair[side]), meta

    def reread_item(self, payload: dict[str, Any]) -> dict[str, Any]:
        case_id = str(payload.get("case_id") or "")
        sc = self._require(case_id)
        query = str(payload.get("query") or "").strip()
        target = str(payload.get("target") or "").strip()
        item = self._find_item(sc, target) if target else self._resolve_query(sc, query)
        pair = crop_evidence(sc.outbound_img, sc.received_img, item.target, item.call, sc.candidates)
        return {
            "case_id": sc.case_id,
            "query": query or item.sample_query,
            "target": item.target,
            "item_name": item.item_name,
            "outbound_qty": item.outbound_qty,
            "received_qty": item.received_qty,
            "status": item.status,
            "badge": item.badge,
            "anomaly": item.anomaly,
            "tool": item.tool,
            "call": item.call,
            "reason": item.reason,
            "steps_zh": item.steps_zh,
            "agent_stream": item.agent_stream,
            "preliminary": item.preliminary,
            "audit": item.audit,
            "blind_prompt": item.blind_prompt_text,
            "verdict": item.verdict,
            "row_alignment": self._row_alignment(sc, item.target),
            "boxes": self._item_boxes(sc, item.target),
            "evidence": {
                "outbound_url": f"/api/warehouse/evidence/{sc.case_id}/outbound?target={item.target}",
                "received_url": f"/api/warehouse/evidence/{sc.case_id}/received?target={item.target}",
                "outbound_size": list(pair["outbound"].size),
                "received_size": list(pair["received"].size),
                "scale": 2 if item.tool == "zoom_qty_cell" else 1,
            },
        }

    def export_csv(self, case_id: str) -> bytes:
        sc = self._require(case_id)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["调拨单号(出库)", "调拨单号(实收)", "商品编码/对象", "品名", "规格", "出库数量", "实收数量", "差额(收-出)", "状态", "复核工具", "核验说明"])
        for it in sc.items:
            writer.writerow([
                sc.order_no_out,
                sc.order_no_rec,
                it.target,
                it.item_name,
                it.spec or "-",
                "-" if it.outbound_qty is None else it.outbound_qty,
                "待确认" if it.received_qty is None else it.received_qty,
                "-" if it.difference is None else it.difference,
                it.badge,
                it.tool,
                it.reason,
            ])
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

    def run_reconcile(self, payload: dict[str, Any]) -> dict[str, Any]:
        case_id = str(payload.get("case_id") or "")
        sc = self._require(case_id)
        target = str(payload.get("target") or sc.default_target)
        it = self._find_item(sc, target)
        pre = payload.get("preliminary", it.preliminary)
        aud = payload.get("audit", it.audit)
        res = reconcile(it.target, pre, aud, order_number=(it.target == "transfer_order_no"))
        return {"case_id": case_id, "target": it.target, "result": res}

    def get_preset_inputs(
        self, case_id: str
    ) -> tuple[Image.Image, Image.Image, dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
        sc = self._require(case_id)
        primary = self._find_item(sc, sc.default_target)
        pipe_target = (
            f"{primary.sku_code}/{primary.spec}"
            if (primary.spec and primary.target != "transfer_order_no")
            else primary.target
        )
        remapped_cands = {
            key: {**reg, "target": pipe_target if reg.get("target") == primary.target else reg.get("target")}
            for key, reg in sc.candidates.items()
        }
        mock_planner = {"plan": primary.call, "review": {**primary.preliminary, "target": pipe_target}}
        mock_reader = {"extract": [sc.outbound_doc, sc.received_doc], "verify": {**primary.audit, "target": pipe_target}}
        return sc.outbound_img.copy(), sc.received_img.copy(), remapped_cands, mock_planner, mock_reader

    def create_custom_case(
        self,
        order_no: str,
        warehouse_to: str,
        outbound_img: Image.Image,
        received_img: Image.Image,
        *,
        warehouse_from: str = "华东智慧总仓",
        doc_date: str | None = None,
        regions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.library.create_custom(
            order_no,
            warehouse_to,
            outbound_img,
            received_img,
            warehouse_from=warehouse_from,
            doc_date=doc_date,
            regions=regions,
        )

    def update_custom_case(
        self,
        case_id: str,
        *,
        order_no: str | None = None,
        warehouse_to: str | None = None,
        warehouse_from: str | None = None,
        doc_date: str | None = None,
        outbound_img: Image.Image | None = None,
        received_img: Image.Image | None = None,
        regions: dict[str, Any] | None = None,
        clear_regions: bool = False,
    ) -> dict[str, Any]:
        if case_id in self._samples:
            raise ValueError("内置标准调拨单不支持通过 Web 表单修改。")
        return self.library.update_custom(
            case_id,
            order_no=order_no,
            warehouse_to=warehouse_to,
            warehouse_from=warehouse_from,
            doc_date=doc_date,
            outbound_img=outbound_img,
            received_img=received_img,
            regions=regions,
            clear_regions=clear_regions,
        )

    def delete_custom_case(self, case_id: str) -> str:
        if case_id in self._samples:
            raise ValueError("内置标准调拨单不可删除。")
        return self.library.delete_custom(case_id)

    def get_library_run_inputs(
        self, case_id: str
    ) -> tuple[Image.Image, Image.Image, dict[str, dict[str, Any]] | None, dict[str, Any]]:
        if case_id in self._samples:
            sc = self._require(case_id)
            return sc.outbound_img.copy(), sc.received_img.copy(), sc.candidates, {"order_no": sc.order_no_out, "label": sc.dropdown_label}
        return self.library.load_custom_images(case_id)
