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

SLIP_W = 1200
SLIP_H = 840
COL_X = [68, 118, 266, 526, 636, 712, 774, 902, 1132]
COL_HEADERS = ["序号", "物料编码 (SKU)", "品名及规格型号", "批次号", "库位", "单位", "数量", "储运备注"]
_MIN_TABLE_ROWS = 8
_REMARKS_DEFAULT = ("整箱直发", "标准托盘", "拆零复核", "先入先出", "防潮轻放", "常规堆码", "—")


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


def _det_hash(seed_text: str) -> bytes:
    return hashlib.sha256(seed_text.encode("utf-8")).digest()


def _make_paper_canvas(seed_text: str, *, is_out: bool) -> Image.Image:
    """Create a scanned three-ply ERP paper sheet with vignette, fold crease & tractor pinholes."""
    seed = int.from_bytes(hashlib.blake2b(seed_text.encode("utf-8"), digest_size=4).digest(), "little")
    rng = np.random.default_rng(seed)

    # Warm scanned paper tone (outbound off-white, received pale cream receipt ply)
    base_rgb = np.array([246, 244, 238], dtype=np.float32) if is_out else np.array([247, 243, 231], dtype=np.float32)

    yy = np.linspace(-1.0, 1.0, SLIP_H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, SLIP_W, dtype=np.float32)[None, :]
    # Subtle scanner lamp falloff + slight top-to-bottom illumination gradient
    vignette = -4.5 * (0.45 * xx * xx + 0.55 * yy * yy) - 2.0 * yy
    grain = rng.normal(0.0, 2.0, size=(SLIP_H, SLIP_W, 1)).astype(np.float32)
    # Very faint horizontal printer/scanner banding
    band = rng.normal(0.0, 0.55, size=(SLIP_H, 1, 1)).astype(np.float32)

    arr = base_rgb[None, None, :] + vignette[..., None] + grain + band

    # Subtle horizontal fold crease across the middle of the sheet
    crease_y = SLIP_H // 2
    arr[crease_y - 2 : crease_y, :, :] += 2.6
    arr[crease_y : crease_y + 2, :, :] -= 5.8
    arr[crease_y + 2 : crease_y + 5, :, :] -= 2.0

    # Faint side margins outside perforated tractor-feed tear lines
    arr[:, :42, :] -= 4.0
    arr[:, SLIP_W - 42 :, :] -= 4.0

    canvas = Image.fromarray(np.clip(arr, 210, 255).astype(np.uint8), mode="RGB")
    d = ImageDraw.Draw(canvas)

    # Perforated vertical tear-strip lines
    for px in (42, SLIP_W - 42):
        for py in range(10, SLIP_H - 10, 12):
            d.line((px, py, px, min(py + 6, SLIP_H - 10)), fill=(186, 182, 172), width=1)

    # Classic continuous-form tractor-feed pinholes
    for py in range(28, SLIP_H - 16, 48):
        for cx in (21, SLIP_W - 21):
            d.ellipse((cx - 7, py - 7, cx + 7, py + 7), fill=(214, 211, 204), outline=(176, 172, 162), width=1)
            d.arc((cx - 7, py - 7, cx + 7, py + 7), start=200, end=350, fill=(148, 145, 138), width=1)

    return canvas


def _draw_barcode(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, text: str) -> None:
    """Draw a deterministic high-density Code-128 style barcode."""
    digest = _det_hash(f"bc-{text}")
    bits: list[int] = [1, 1, 0, 1, 0, 0]
    for b in digest[:20]:
        for shift in range(8):
            bits.append((b >> shift) & 1)
    bits.extend([1, 1, 0, 1, 1, 1])
    total = len(bits)
    unit = max(1.0, w / total)
    cx = float(x)
    for bit in bits:
        nx = cx + unit
        if bit == 1:
            draw.rectangle((int(cx), y, max(int(cx), int(nx) - 1), y + h), fill=(20, 22, 26))
        cx = nx


def _draw_mini_qr(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, text: str) -> None:
    """Draw a deterministic compact 2D matrix code inside the order box."""
    n = 15
    cell = size // n
    digest = _det_hash(f"qr-{text}")
    draw.rectangle((x, y, x + n * cell, y + n * cell), fill=(252, 251, 248))

    def finder(fx: int, fy: int) -> None:
        draw.rectangle((x + fx * cell, y + fy * cell, x + (fx + 5) * cell - 1, y + (fy + 5) * cell - 1), fill=(24, 26, 30))
        draw.rectangle((x + (fx + 1) * cell, y + (fy + 1) * cell, x + (fx + 4) * cell - 1, y + (fy + 4) * cell - 1), fill=(252, 251, 248))
        draw.rectangle((x + (fx + 2) * cell, y + (fy + 2) * cell, x + (fx + 3) * cell - 1, y + (fy + 3) * cell - 1), fill=(24, 26, 30))

    finder(0, 0)
    finder(n - 5, 0)
    finder(0, n - 5)

    for r in range(n):
        for c in range(n):
            in_tl = r < 6 and c < 6
            in_tr = r < 6 and c >= n - 6
            in_bl = r >= n - 6 and c < 6
            if in_tl or in_tr or in_bl:
                continue
            byte = digest[(r * n + c) % len(digest)]
            if ((byte >> ((r + c) & 7)) & 1) == 1:
                draw.rectangle((x + c * cell, y + r * cell, x + (c + 1) * cell - 1, y + (r + 1) * cell - 1), fill=(30, 32, 36))


def _draw_footer_stamp(base: Image.Image, cx: int, cy: int, org: str, label: str, seed_text: str) -> None:
    """Overlay a distressed tilted red rubber warehouse seal in the footer."""
    size = 118
    stamp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    mid = size // 2
    red = (182, 34, 38, 205)
    d.ellipse((6, 6, size - 6, size - 6), outline=red, width=3)
    d.ellipse((12, 12, size - 12, size - 12), outline=red, width=1)
    f_org = _load_font(11, bold=True)
    f_lbl = _load_font(13, bold=True)
    f_star = _load_font(19, bold=True)
    d.text((mid, mid - 26), org, fill=red, font=f_org, anchor="mm")
    d.text((mid, mid - 2), "★", fill=red, font=f_star, anchor="mm")
    d.text((mid, mid + 22), label, fill=red, font=f_lbl, anchor="mm")

    # Apply speckled ink-dropout noise mask for authentic ink-pad press texture
    seed = int.from_bytes(_det_hash(f"stamp-{seed_text}")[:4], "little")
    rng = np.random.default_rng(seed)
    arr = np.array(stamp, dtype=np.float32)
    ink_mod = rng.uniform(0.55, 1.0, size=(size, size))
    specks = rng.random(size=(size, size)) < 0.14
    ink_mod[specks] *= rng.uniform(0.05, 0.35, size=int(specks.sum()))
    arr[..., 3] *= ink_mod
    stamp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    rotated = stamp.rotate(13, resample=Image.Resampling.BICUBIC)
    canvas = base.convert("RGBA")
    canvas.alpha_composite(rotated, (cx - mid, cy - mid))
    base.paste(canvas.convert("RGB"))


def _draw_blue_check(base: Image.Image, cx: int, cy: int, seed_text: str) -> None:
    """Draw a subtle realistic blue ballpoint-pen verification checkmark."""
    seed = int.from_bytes(_det_hash(f"chk-{seed_text}")[:4], "little")
    rng = np.random.default_rng(seed)
    ox = int(rng.integers(-3, 4))
    oy = int(rng.integers(-3, 4))
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    pen = (38, 72, 148, 175)
    pts = [
        (cx - 8 + ox, cy + 1 + oy),
        (cx - 2 + ox, cy + 7 + oy),
        (cx + 10 + ox, cy - 8 + oy),
    ]
    d.line(pts, fill=pen, width=2, joint="curve")
    merged = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    base.paste(merged)


def _draw_hand_signature(base: Image.Image, x: int, y: int, seed_text: str, *, blue: bool = False) -> None:
    """Draw a natural handwritten-style Chinese cursive signature flourish on a line."""
    seed = int.from_bytes(_det_hash(f"sig-{seed_text}")[:4], "little")
    rng = np.random.default_rng(seed)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    ink = (34, 64, 134, 190) if blue else (40, 44, 52, 180)

    # Two to three varied pen strokes mimicking quick Chinese cursive initials
    cx = float(x) + 4.0
    n_groups = int(rng.integers(2, 4))
    for _g in range(n_groups):
        pts: list[tuple[float, float]] = []
        gy = float(y) + float(rng.uniform(-2.0, 2.0))
        gx = cx
        n_pts = int(rng.integers(6, 10))
        for i in range(n_pts):
            step_x = float(rng.uniform(1.8, 7.6))
            if i == 0:
                dy = float(rng.uniform(-8.0, -2.0))
            elif i % 2 == 1:
                dy = float(rng.uniform(-11.0, 3.0))
            else:
                dy = float(rng.uniform(-1.0, 8.5))
            # Occasional slight backtrack loop
            if i == n_pts // 2 and rng.random() < 0.65:
                step_x = -float(rng.uniform(1.5, 4.0))
            gx += step_x
            pts.append((gx, gy + dy))
        d.line(pts, fill=ink, width=2, joint="curve")
        cx = gx + float(rng.uniform(5.0, 12.0))

    # Sweeping trailing underline stroke
    d.line(
        [(x + 2, y + 7 + float(rng.uniform(-1.5, 1.5))), (cx + float(rng.uniform(4, 14)), y + float(rng.uniform(1, 5)))],
        fill=(ink[0], ink[1], ink[2], 145),
        width=2,
    )
    merged = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    base.paste(merged)


def _draw_tape_seal(base: Image.Image, box: list[int], text: str = "防拆封箱 · QC SEALED") -> None:
    """Composite a realistically tilted translucent kraft-brown packing tape strip with torn edges."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    tw = (x2 - x1) + 46
    th = max(36, (y2 - y1) - 10)

    seed = int.from_bytes(_det_hash(f"tape-{x1}-{y1}-{x2}-{y2}")[:4], "little")
    rng = np.random.default_rng(seed)

    # Build kraft paper texture with longitudinal fiber lines
    arr = np.empty((th, tw, 4), dtype=np.float32)
    arr[..., 0] = 190.0
    arr[..., 1] = 148.0
    arr[..., 2] = 94.0
    arr[..., 3] = 248.0
    fiber = rng.normal(0.0, 5.5, size=(th, tw, 1)).astype(np.float32)
    streaks = rng.normal(0.0, 4.0, size=(th, 1, 1)).astype(np.float32)
    arr[..., :3] += fiber + streaks
    # Subtle crinkle sheen band across tape
    yy = np.linspace(-1.0, 1.0, th, dtype=np.float32)[:, None]
    sheen = 11.0 * np.exp(-((yy + 0.18) ** 2) / 0.12)
    arr[..., :3] += sheen[..., None]
    tape = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    td = ImageDraw.Draw(tape)
    # Subtle top/bottom adhesive edges
    td.line((0, 1, tw, 1), fill=(150, 110, 62, 200), width=1)
    td.line((0, th - 2, tw, th - 2), fill=(150, 110, 62, 200), width=1)
    # Faint repeating diagonal packing-tape text
    f_tape = _load_font(10, bold=True)
    td.text((tw // 2, th // 2 - 4), text, fill=(104, 68, 30, 130), font=f_tape, anchor="mm")
    td.text((tw // 2 - 18, th // 2 + 10), "QC SEALED · DO NOT OPEN", fill=(104, 68, 30, 92), font=_load_font(8, bold=True), anchor="mm")

    # Jagged torn left & right polygon mask
    left_pts = [(int(rng.integers(0, 7)), y) for y in range(0, th, 4)] + [(0, th - 1)]
    right_pts = [(tw - 1 - int(rng.integers(0, 7)), y) for y in range(th - 1, -1, -4)] + [(tw - 1, 0)]
    poly = left_pts + [(tw - 1, th - 1)] + right_pts[1:]
    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    tape.putalpha(Image.fromarray((np.array(tape.getchannel("A"), dtype=np.float32) * (np.array(mask, dtype=np.float32) / 255.0)).astype(np.uint8), mode="L"))

    # Soft drop shadow under tilted strip
    shadow = Image.new("RGBA", (tw + 14, th + 14), (0, 0, 0, 0))
    smask = Image.new("L", (tw + 14, th + 14), 0)
    smask.paste(mask, (7, 9))
    smask = smask.filter(ImageFilter.GaussianBlur(radius=2.6))
    shadow.paste((24, 18, 12, 72), (0, 0), smask)

    rot_tape = tape.rotate(-5.5, resample=Image.Resampling.BICUBIC, expand=True)
    rot_shadow = shadow.rotate(-5.5, resample=Image.Resampling.BICUBIC, expand=True)

    canvas = base.convert("RGBA")
    canvas.alpha_composite(rot_shadow, (cx - rot_shadow.width // 2, cy - rot_shadow.height // 2))
    canvas.alpha_composite(rot_tape, (cx - rot_tape.width // 2, cy - rot_tape.height // 2))
    base.paste(canvas.convert("RGB"))


def _draw_ink_smudge(base: Image.Image, box: list[int]) -> None:
    """Composite an organic multi-layered charcoal toner smear / water-ink blot."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    pad = 16
    w, h = (x2 - x1) + pad * 2, (y2 - y1) + pad * 2

    seed = int.from_bytes(_det_hash(f"smudge-{x1}-{y1}-{x2}-{y2}")[:4], "little")
    rng = np.random.default_rng(seed)

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Dense organic thumb-smear core blotches so underlying digit is truly illegible
    for _ in range(16):
        ox = int(rng.normal(w * 0.5, (x2 - x1) * 0.14))
        oy = int(rng.normal(h * 0.5, (y2 - y1) * 0.12))
        rx = int(rng.integers(16, 30))
        ry = int(rng.integers(9, 17))
        tone = int(rng.integers(24, 58))
        alpha = int(rng.integers(175, 240))
        d.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), fill=(tone, tone + 2, tone + 5, alpha))

    # Diagonal drag streaks
    for _ in range(20):
        sx = int(rng.integers(pad, w - pad))
        sy = int(rng.integers(pad, h - pad))
        dx = int(rng.integers(-28, 32))
        dy = int(rng.integers(-8, 10))
        tone = int(rng.integers(28, 72))
        alpha = int(rng.integers(140, 220))
        d.line((sx, sy, sx + dx, sy + dy), fill=(tone, tone + 1, tone + 4, alpha), width=int(rng.integers(2, 6)))

    blurred = layer.filter(ImageFilter.GaussianBlur(radius=2.8))

    # Add fine darker toner speckles so it doesn't look overly smooth
    arr = np.array(blurred, dtype=np.float32)
    speck = rng.normal(0.0, 14.0, size=(h, w, 1)).astype(np.float32)
    active = arr[..., 3:4] > 20.0
    arr[..., :3] = np.where(active, np.clip(arr[..., :3] + speck, 18, 140), arr[..., :3])
    smudge = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    canvas = base.convert("RGBA")
    canvas.alpha_composite(smudge, (cx - w // 2, cy - h // 2))
    base.paste(canvas.convert("RGB"))


def _make_batch_no(order_no: str, sku: str, row_idx: int) -> str:
    h = _det_hash(f"lot-{order_no}-{sku}-{row_idx}")
    day = 1 + (h[0] % 28)
    month = 10 + (h[1] % 3)
    return f"B26{month:02d}{day:02d}"


def _make_remark(item: dict[str, Any], row_idx: int) -> str:
    name = str(item.get("item_name") or "")
    if any(k in name for k in ("鲜奶", "酸奶", "冷")):
        return "冷链控温 2-6℃"
    if any(k in name for k in ("纸箱", "胶带")):
        return "防潮轻放"
    if any(k in name for k in ("茶", "咖啡")):
        return "干燥避光"
    return _REMARKS_DEFAULT[(row_idx + len(name)) % len(_REMARKS_DEFAULT)]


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
    """Render an authentic 1200x840 scanned Chinese ERP/WMS three-ply warehouse voucher."""
    is_out = doc_kind == "outbound"
    qty_header = "出库数量" if is_out else "实收数量"
    ink_dark = (22, 24, 28)
    ink_mid = (66, 70, 76)
    ink_muted = (112, 116, 122)
    rule_outer = (44, 48, 54)
    rule_inner = (138, 142, 148)
    hdr_fill = (232, 234, 237)
    lbl_fill = (238, 237, 232)

    img = _make_paper_canvas(f"{doc_kind}-{order_no}", is_out=is_out)
    d = ImageDraw.Draw(img)

    f_sys = _load_font(11)
    f_title = _load_font(31, bold=True)
    f_en = _load_font(11)
    f_lbl = _load_font(12, bold=True)
    f_meta = _load_font(13)
    f_no = _load_font(17, bold=True)
    f_th = _load_font(13, bold=True)
    f_sku = _load_font(14, bold=True)
    f_td = _load_font(13)
    f_mono = _load_font(12)
    f_qty = _load_font(17, bold=True)
    f_foot = _load_font(11)

    # Top ERP system meta line
    ply_txt = "第一联（出库存根联）" if is_out else "第二联（分仓实收核验联）"
    d.text((68, 26), f"ERP-WMS-V4.2   |   {ply_txt}", fill=ink_muted, font=f_sys)
    d.text((1132, 26), "单据模板：TR-STD-02   |   页码：第 1 页 / 共 1 页", fill=ink_muted, font=f_sys, anchor="ra")

    # Monochrome enterprise title + double underline
    display_title = title.replace("华东智慧仓配 ·", "华东智慧仓配中心 ·").replace("· 实收验收单", "· 调拨实收验收单")
    d.text((68, 62), display_title, fill=ink_dark, font=f_title)
    d.text((68, 107), subtitle_en, fill=ink_muted, font=f_en)
    d.line((68, 130, 720, 130), fill=rule_outer, width=3)
    d.line((68, 136, 720, 136), fill=rule_inner, width=1)

    # Right-side crisp black-ruled order box (Code-128 + mini QR + prominent order no)
    order_box = [752, 54, 1132, 152]
    d.rectangle(order_box, fill=(252, 251, 248), outline=rule_outer, width=2)
    _draw_barcode(d, 766, 65, 272, 42, order_no)
    _draw_mini_qr(d, 1046, 64, 75, order_no)
    d.line((762, 114, 1038, 114), fill=(208, 210, 214), width=1)
    d.text((766, 133), "调拨单号：", fill=ink_mid, font=f_lbl, anchor="lm")
    d.text((836, 133), order_no, fill=ink_dark, font=f_no, anchor="lm")

    # Deterministic wave & truck plate metadata
    dh = _det_hash(f"meta-{order_no[:15]}")
    wave_no = f"WV-261224-{1 + (dh[0] % 9):02d}"
    plate = f"浙A·{chr(65 + (dh[1] % 20))}{dh[2] % 10}{dh[3] % 10}{chr(65 + (dh[4] % 18))}{dh[5] % 10}"

    # 2-row x 4-col structured ERP metadata grid
    mx = [68, 154, 336, 422, 604, 690, 866, 952, 1132]
    my1, my3 = 166, 234
    meta_rows = [
        [("调出仓库", warehouse_from), ("调入分仓", warehouse_to), ("制单日期", doc_date), ("作业波次", wave_no)],
        [("业务类型", "仓间调拨"), ("承运车牌", plate), ("经办人员", operator), ("结算方式", "内部调拨核算")],
    ]
    d.rectangle((mx[0], my1, mx[-1], my3), fill=(252, 251, 248))
    for ri, pairs in enumerate(meta_rows):
        ry1 = my1 + ri * 34
        ry2 = ry1 + 34
        for ci, (k, v) in enumerate(pairs):
            lx1, lx2, vx2 = mx[ci * 2], mx[ci * 2 + 1], mx[ci * 2 + 2]
            d.rectangle((lx1, ry1, lx2, ry2), fill=lbl_fill, outline=rule_inner, width=1)
            d.rectangle((lx2, ry1, vx2, ry2), outline=rule_inner, width=1)
            d.text(((lx1 + lx2) // 2, (ry1 + ry2) // 2), k, fill=ink_mid, font=f_lbl, anchor="mm")
            d.text((lx2 + 10, (ry1 + ry2) // 2), v, fill=ink_dark, font=f_meta, anchor="lm")
    d.rectangle((mx[0], my1, mx[-1], my3), outline=rule_outer, width=2)

    # High-density 8-column black-ruled ERP form table (8 rows fit cleanly above footer)
    hy1, hy2 = 248, 288
    row_h = 46
    d.rectangle((COL_X[0], hy1, COL_X[-1], hy2), fill=hdr_fill)
    hdrs = [*COL_HEADERS[:6], qty_header, COL_HEADERS[7]]
    for i, lbl in enumerate(hdrs):
        d.line((COL_X[i], hy1, COL_X[i], hy2), fill=rule_inner, width=1)
        cx = (COL_X[i] + COL_X[i + 1]) // 2 if i in (0, 3, 4, 5, 6) else COL_X[i] + 10
        anchor = "mm" if i in (0, 3, 4, 5, 6) else "lm"
        d.text((cx, (hy1 + hy2) // 2), lbl, fill=ink_dark, font=f_th, anchor=anchor)

    row_boxes: dict[int, list[int]] = {}
    qty_boxes: dict[int, list[int]] = {}
    sku_row_boxes: dict[str, list[list[int]]] = {}
    sku_qty_boxes: dict[str, list[list[int]]] = {}

    display_rows = max(_MIN_TABLE_ROWS, len(rows))
    for idx in range(display_rows):
        y1 = hy2 + idx * row_h
        y2 = y1 + row_h
        bg = (252, 251, 248) if idx % 2 == 0 else (246, 245, 241)
        d.rectangle((COL_X[0], y1, COL_X[-1], y2), fill=bg, outline=rule_inner, width=1)
        for vx in COL_X[1:-1]:
            d.line((vx, y1, vx, y2), fill=rule_inner, width=1)

        if idx >= len(rows):
            if idx == len(rows):
                d.text((COL_X[2] + 10, (y1 + y2) // 2), "（以下空白）", fill=(154, 156, 160), font=f_td, anchor="lm")
            continue

        item = rows[idx]
        rno = int(item["row_index"])
        sku = str(item["sku_code"])
        spec_txt = f"  [{item['spec']}]" if item.get("spec") else ""
        desc = f"{item['item_name']}{spec_txt}"
        unit = str(item.get("unit") or ("箱" if item.get("spec") in ("箱", "瓶", "盒") else "件"))
        batch = _make_batch_no(order_no, sku, rno)
        remark = _make_remark(item, rno)
        qty_str = "" if item.get("qty") is None else str(item["qty"])

        d.text(((COL_X[0] + COL_X[1]) // 2, (y1 + y2) // 2), str(rno), fill=ink_mid, font=f_td, anchor="mm")
        d.text((COL_X[1] + 10, (y1 + y2) // 2), sku, fill=ink_dark, font=f_sku, anchor="lm")
        d.text((COL_X[2] + 10, (y1 + y2) // 2), desc, fill=ink_dark, font=f_td, anchor="lm")
        d.text(((COL_X[3] + COL_X[4]) // 2, (y1 + y2) // 2), batch, fill=ink_mid, font=f_mono, anchor="mm")
        d.text(((COL_X[4] + COL_X[5]) // 2, (y1 + y2) // 2), str(item.get("bin") or "-"), fill=ink_mid, font=f_td, anchor="mm")
        d.text(((COL_X[5] + COL_X[6]) // 2, (y1 + y2) // 2), unit, fill=ink_mid, font=f_td, anchor="mm")

        is_blur = bool(blur_rows and rno in blur_rows)
        is_seal = bool(seal_rows and rno in seal_rows)
        is_miss = bool(missing_rows and rno in missing_rows)

        if qty_str and not is_blur:
            d.text(((COL_X[6] + COL_X[7]) // 2, (y1 + y2) // 2), qty_str, fill=ink_dark, font=f_qty, anchor="mm")

        # Never print defect spoiler remarks — keep realistic logistics notes
        d.text((COL_X[7] + 10, (y1 + y2) // 2), remark, fill=ink_mid, font=f_td, anchor="lm")

        rb = [COL_X[0], y1, COL_X[-1], y2]
        qb = [COL_X[6], y1, COL_X[7], y2]
        row_boxes[rno] = rb
        qty_boxes[rno] = qb
        sku_row_boxes.setdefault(sku, []).append(rb)
        sku_qty_boxes.setdefault(sku, []).append(qb)

        # Authentic physical defects applied after base ink rendering
        if is_blur and qty_str:
            cell_patch = img.crop((COL_X[6] + 4, y1 + 4, COL_X[7] - 4, y2 - 4))
            pd = ImageDraw.Draw(cell_patch)
            pw, ph = cell_patch.size
            pd.text((pw // 2, ph // 2), qty_str, fill=(136, 140, 146), font=f_qty, anchor="mm")
            # Thermal print-head dropout vertical streaks for dramatic 2x zoom recovery
            for sx in (pw // 2 - 12, pw // 2 - 3, pw // 2 + 6, pw // 2 + 13):
                pd.line((sx, 4, sx, ph - 4), fill=bg, width=1)
            img.paste(cell_patch.filter(ImageFilter.GaussianBlur(radius=1.35)), (COL_X[6] + 4, y1 + 4))
            d = ImageDraw.Draw(img)
        if is_miss:
            _draw_ink_smudge(img, qb)
            d = ImageDraw.Draw(img)
        if is_seal:
            _draw_tape_seal(img, qb)
            d = ImageDraw.Draw(img)

        # Subtle blue ballpoint-pen checkmarks on normal rows of received slips
        if not is_out and not (is_blur or is_miss or is_seal):
            _draw_blue_check(img, COL_X[7] - 20, (y1 + y2) // 2, f"{order_no}-{rno}")
            d = ImageDraw.Draw(img)

    # Integrated table total row (合计)
    ty1 = hy2 + display_rows * row_h
    ty2 = ty1 + 38
    total_qty = sum(int(r["qty"]) for r in rows if type(r.get("qty")) is int)
    d.rectangle((COL_X[0], ty1, COL_X[-1], ty2), fill=hdr_fill, outline=rule_inner, width=1)
    d.line((COL_X[2], ty1, COL_X[2], ty2), fill=rule_inner, width=1)
    d.line((COL_X[6], ty1, COL_X[6], ty2), fill=rule_inner, width=1)
    d.line((COL_X[7], ty1, COL_X[7], ty2), fill=rule_inner, width=1)
    d.text(((COL_X[0] + COL_X[2]) // 2, (ty1 + ty2) // 2), "合   计", fill=ink_dark, font=f_th, anchor="mm")
    d.text((COL_X[2] + 10, (ty1 + ty2) // 2), f"共 {len(rows)} 项明细物料", fill=ink_mid, font=f_meta, anchor="lm")
    if is_out:
        d.text(((COL_X[6] + COL_X[7]) // 2, (ty1 + ty2) // 2), str(total_qty), fill=ink_dark, font=f_qty, anchor="mm")
        d.text((COL_X[7] + 10, (ty1 + ty2) // 2), "出库制单复核", fill=ink_mid, font=f_meta, anchor="lm")
    else:
        d.text(((COL_X[6] + COL_X[7]) // 2, (ty1 + ty2) // 2), "________", fill=ink_muted, font=f_meta, anchor="mm")
        d.text((COL_X[7] + 10, (ty1 + ty2) // 2), "以现场实收签收为准", fill=ink_mid, font=f_meta, anchor="lm")

    # Crisp 2px outer charcoal frame around header + body + total
    d.rectangle((COL_X[0], hy1, COL_X[-1], ty2), outline=rule_outer, width=2)
    d.line((COL_X[0], hy2, COL_X[-1], hy2), fill=rule_outer, width=1)
    d.line((COL_X[0], ty1, COL_X[-1], ty1), fill=rule_outer, width=1)

    # Footer signatures with organic pen strokes & distressed rubber stamp
    sig_y = 750
    d.text((68, sig_y), "发货复核：_______________", fill=ink_dark, font=f_meta, anchor="lm")
    d.text((342, sig_y), "承运签收：_______________", fill=ink_dark, font=f_meta, anchor="lm")
    d.text((616, sig_y), "收货验收：_______________", fill=ink_dark, font=f_meta, anchor="lm")
    _draw_hand_signature(img, 146, sig_y - 4, f"out-{order_no}", blue=False)
    if not is_out:
        _draw_hand_signature(img, 420, sig_y - 4, f"drv-{order_no}", blue=False)
        _draw_hand_signature(img, 694, sig_y - 4, f"rec-{order_no}", blue=True)

    # Deterministic varied print timestamp & terminal ID per order
    pt_h = 9 + (dh[6] % 3)
    pt_m = (dh[7] % 55) + 4
    pt_s = dh[8] % 60
    term_no = 1 + (dh[9] % 7)
    d = ImageDraw.Draw(img)
    d.text(
        (68, 792),
        f"打印时间：2026-12-24 {pt_h:02d}:{pt_m:02d}:{pt_s:02d}   ·   打印终端：WMS-PRT-HZ{term_no:02d}   ·   本单涂改无效，数量或单号异常须留存原单并报主管复核",
        fill=ink_muted,
        font=f_foot,
        anchor="lm",
    )
    _draw_footer_stamp(
        img,
        1048,
        766,
        "华东智慧仓配中心",
        "出库复核章" if is_out else "收货验收章",
        f"{doc_kind}-{order_no}",
    )

    # Final subtle optical scan micro-grain
    seed_f = int.from_bytes(_det_hash(f"scan-{doc_kind}-{order_no}")[:4], "little")
    rng_f = np.random.default_rng(seed_f)
    final_arr = np.array(img, dtype=np.int16)
    final_arr += rng_f.integers(-1, 2, size=(SLIP_H, SLIP_W, 1), dtype=np.int16)
    img = Image.fromarray(np.clip(final_arr, 0, 255).astype(np.uint8), mode="RGB")

    layout = {
        "order_box": order_box,
        "header_qty_box": [COL_X[6], hy1, COL_X[7], hy2],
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
        import json as _json

        stream = [
            {
                "agent": "8b", "role": "视觉解析专家", "model": "Qwen3-VL-8B-Instruct", "stage": 1, "latency": "0.52s",
                "title": "读取双单表头与条码单号", "body": "严格按原样字符串提取调拨单号并保留前导零。",
                "kv": [["出库单号", str(order_out)], ["实收单号", str(order_rec)]],
                "handoff": "表头单号 → totals()",
                "detail_label": "查看表头提取 JSON",
                "detail_code": _json.dumps({"outbound_order_no": order_out, "received_order_no": order_rec, "preserve_leading_zeros": True}, ensure_ascii=False, indent=2),
            },
            {
                "agent": "rule", "role": "规则对账引擎", "model": "totals()", "stage": 2, "latency": "0.01s",
                "title": "单号不一致，触发批次熔断", "body": "明细数量虽相同，但单号末两位颠倒，按分流规范立即路由至规划器取证并暂停自动放行。",
                "kv": [["校验策略", "原样字符串"], ["分流决定", "暂停本批次"]],
                "checks": [{"ok": False, "text": "单号精确一致"}, {"ok": True, "text": "明细件数核齐"}],
                "handoff": "批次异常工单 → 4B 规划",
                "detail_label": "查看分流规则判定",
                "detail_code": _json.dumps({"rule": "order_no_exact_match", "expected": order_out, "actual": order_rec, "route": "crop_order_no"}, ensure_ascii=False, indent=2),
            },
            {
                "agent": "4b", "role": "视觉取证规划器", "model": "Qwen3-VL-4B · GRPO-50", "stage": 3, "latency": "0.31s",
                "title": f"请求 {tool}", "body": f"选中表头条码与单号区域，执行 {tool}。",
                "thought": planner_thought,
                "tool": call,
                "kv": [["工具", tool], ["目标框", ", ".join(call["ids"])]],
                "checks": [{"ok": True, "text": "可信坐标白名单"}, {"ok": True, "text": "双侧同步裁剪"}],
                "handoff": "双侧单号证据图 → 8B 盲审",
                "detail_label": "查看工具调用报文",
                "detail_code": _json.dumps(call, ensure_ascii=False, indent=2),
            },
            {
                "agent": "8b", "role": "独立盲审专家", "model": "Qwen3-VL-8B-Instruct", "stage": 4, "latency": "0.49s",
                "title": "零锚定复核单号", "body": f"不接收初读数字，仅据双侧表头高清图确认：{order_out} ≠ {order_rec}。",
                "thought": f"逐位比对条码下方字符：出库末三位 {str(order_out)[-3:]}，实收末三位 {str(order_rec)[-3:]}，确认为末位颠倒。",
                "badge": "零锚定隔离盲审",
                "kv": [["复核出库", str(order_out)], ["复核实收", str(order_rec)]],
                "handoff": "独立复核 JSON → reconcile()",
                "detail_label": "查看盲审隔离 Prompt",
                "detail_code": bp,
            },
            {
                "agent": "rule", "role": "确定性终审引擎", "model": "reconcile()", "stage": 5, "latency": "0.01s",
                "title": "差异拦截 · 暂停批次", "body": reason, "verdict": "mismatch",
                "kv": [["双模型交叉核验", "✓ 结论一致"], ["最终处置", "mismatch"]],
                "checks": [{"ok": True, "text": "双模型交叉一致"}, {"ok": False, "text": "批次自动放行"}],
                "handoff": "归档至核单台账",
                "detail_label": "查看终审裁决 JSON",
                "detail_code": _json.dumps(ver, ensure_ascii=False, indent=2),
            },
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
    import json as _json

    planner_gates = [{"ok": True, "text": "可信坐标白名单"}]
    if tool == "zoom_qty_cell":
        planner_gates.append({"ok": True, "text": "首框绑定表头 (2×)"})
    elif tool == "collect_multi_rows":
        planner_gates.append({"ok": True, "text": "同 SKU 全量选齐"})
    else:
        planner_gates.append({"ok": True, "text": "完整行上下文"})

    verdict_gates = [
        {"ok": True, "text": "双模型交叉一致"},
        {"ok": status != "manual_review", "text": "行合计守恒" if status != "manual_review" else "零脑补置 null"},
    ]
    if status == "consistent":
        verdict_gates.append({"ok": True, "text": "自动放行"})

    stream = [
        {
            "agent": "8b", "role": "视觉解析专家", "model": "Qwen3-VL-8B-Instruct", "stage": 1, "latency": "0.61s",
            "title": f"逐行提取 {sku}", "body": "保留完整规格、批次与库位，不自行合并或猜数。",
            "kv": [["出库读数", f"{'+'.join(map(str, out_rows))} = {out_total}"], ["实收读数", "null (待确认)" if rec_total is None else f"{'+'.join(map(str, rec_rows))} = {rec_total}"]],
            "handoff": "结构化明细 → totals()",
            "detail_label": "查看初读结构化 JSON",
            "detail_code": _json.dumps(pre, ensure_ascii=False, indent=2),
        },
        {
            "agent": "rule", "role": "规则对账引擎", "model": "totals()", "stage": 2, "latency": "0.01s",
            "title": f"分流结果：{badge}", "body": f"按 (sku_code, spec) 精确分组求和，触发类型：{anomaly}。",
            "kv": [["差额(收−出)", "待核" if rec_total is None else str(rec_total - out_total)], ["路由", "路由至规划器取证" if status != "consistent" else "抽检核清"]],
            "checks": [{"ok": True, "text": "规格隔离键"}, {"ok": status == "consistent", "text": "账实相符" if status == "consistent" else f"触发 {anomaly}"}],
            "handoff": "异常工单 → 4B 规划" if status != "consistent" else "抽检请求 → 4B 规划",
            "detail_label": "查看分组求和快照",
            "detail_code": _json.dumps({"target": sku, "outbound_rows": out_rows, "received_rows": rec_rows, "anomaly": anomaly, "route_status": status}, ensure_ascii=False, indent=2),
        },
        {
            "agent": "4b", "role": "视觉取证规划器", "model": "Qwen3-VL-4B · GRPO-50", "stage": 3, "latency": "0.38s",
            "title": f"调用 {tool}", "body": tool_desc,
            "thought": planner_thought,
            "tool": call,
            "kv": [["工具", tool], ["执行策略", "2× 放大" if tool == "zoom_qty_cell" else "原比例裁剪"]],
            "checks": planner_gates,
            "handoff": "局部证据图 → 8B 盲审",
            "detail_label": "查看工具调用报文",
            "detail_code": _json.dumps(call, ensure_ascii=False, indent=2),
        },
        {
            "agent": "8b", "role": "独立盲审专家", "model": "Qwen3-VL-8B-Instruct", "stage": 4, "latency": "0.54s",
            "title": "基于局部证据图独立复核", "body": s4,
            "thought": f"盲审隔离验证完成：仅依据局部证据图重新读数（出库 {out_rows} / 实收 {rec_rows}），与初读结果零锚定交叉核对。",
            "badge": "零锚定隔离盲审",
            "kv": [["盲审出库", str(out_rows)], ["盲审实收", str(rec_rows)]],
            "handoff": "盲审结论 → reconcile()",
            "detail_label": "查看盲审隔离 Prompt",
            "detail_code": bp,
        },
        {
            "agent": "rule", "role": "确定性终审引擎", "model": "reconcile()", "stage": 5, "latency": "0.01s",
            "title": final_title, "body": reason, "verdict": status,
            "kv": [["双模型交叉核验", "✓ 严格一致"], ["最终判定", status]],
            "checks": verdict_gates,
            "handoff": "归档至核单台账",
            "detail_label": "查看终审裁决 JSON",
            "detail_code": _json.dumps({"audit": aud, "verdict": ver}, ensure_ascii=False, indent=2),
        },
    ]
    return _ItemAuditDetail(sku, sku, item_name, spec, out_total, rec_total, None if rec_total is None else rec_total - out_total, status, badge, bucket, anomaly, tool, call, pre, aud, bp, ver, reason, steps, stream, sample_query)


def _create_samples() -> list[_WarehouseSample]:
    samples: list[_WarehouseSample] = []

    # 01 综合差异（7 行高密度 + 同编码 M/L/XL 规格混淆干扰项）
    out_r1 = [
        {"row_index": 1, "sku_code": "SOCK-BLK-M", "item_name": "黑色运动袜", "spec": "M", "bin": "A-01", "unit": "双", "qty": 48},
        {"row_index": 2, "sku_code": "SOCK-WHT-L", "item_name": "白色运动袜", "spec": "L", "bin": "A-02", "unit": "双", "qty": 30},
        {"row_index": 3, "sku_code": "SOCK-GRY-M", "item_name": "灰色运动袜", "spec": "M", "bin": "A-04", "unit": "双", "qty": 12},
        {"row_index": 4, "sku_code": "SOCK-BLK-XL", "item_name": "黑色运动袜", "spec": "XL", "bin": "A-06", "unit": "双", "qty": 48},
        {"row_index": 5, "sku_code": "SOCK-BLU-L", "item_name": "蓝色运动袜", "spec": "L", "bin": "B-01", "unit": "双", "qty": 24},
        {"row_index": 6, "sku_code": "SOCK-WHT-M", "item_name": "白色运动袜", "spec": "M", "bin": "B-02", "unit": "双", "qty": 36},
        {"row_index": 7, "sku_code": "SOCK-BLK-L", "item_name": "黑色运动袜", "spec": "L", "bin": "B-03", "unit": "双", "qty": 20},
    ]
    rec_r1 = [
        {"row_index": 1, "sku_code": "SOCK-BLK-L", "item_name": "黑色运动袜", "spec": "L", "bin": "B-03", "unit": "双", "qty": 20},
        {"row_index": 2, "sku_code": "SOCK-WHT-M", "item_name": "白色运动袜", "spec": "M", "bin": "B-02", "unit": "双", "qty": 36},
        {"row_index": 3, "sku_code": "SOCK-BLU-L", "item_name": "蓝色运动袜", "spec": "L", "bin": "B-01", "unit": "双", "qty": 26},
        {"row_index": 4, "sku_code": "SOCK-GRY-M", "item_name": "灰色运动袜", "spec": "M", "bin": "A-04", "unit": "双", "qty": None, "issue": "blurry"},
        {"row_index": 5, "sku_code": "SOCK-BLK-XL", "item_name": "黑色运动袜", "spec": "XL", "bin": "A-06", "unit": "双", "qty": 48},
        {"row_index": 6, "sku_code": "SOCK-WHT-L", "item_name": "白色运动袜", "spec": "L", "bin": "A-02", "unit": "双", "qty": 30},
        {"row_index": 7, "sku_code": "SOCK-BLK-M", "item_name": "黑色运动袜", "spec": "M", "bin": "A-01", "unit": "双", "qty": 46},
    ]
    oi1, ol1 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="杭州城西电商仓", order_no="TR-00261224-001", doc_date="2026-12-24", operator="林志远", rows=out_r1)
    ri1, rl1 = _render_slip(doc_kind="received", title="杭州城西电商仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="杭州城西电商仓", order_no="TR-00261224-001", doc_date="2026-12-24", operator="陈晓敏", rows=rec_r1, missing_rows={4})
    cands1 = {
        "Q_BLK_M": {"label": "SOCK-BLK-M 数量格(2×)", "target": "SOCK-BLK-M", "tool": "zoom_qty_cell", "outbound": [ol1["header_qty_box"], ol1["qty_boxes"][1]], "received": [rl1["header_qty_box"], rl1["qty_boxes"][7]]},
        "R_BLK_M": {"label": "SOCK-BLK-M 整行", "target": "SOCK-BLK-M", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][1]], "received": [rl1["row_boxes"][7]]},
        "R_WHT_L": {"label": "SOCK-WHT-L 整行", "target": "SOCK-WHT-L", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][2]], "received": [rl1["row_boxes"][6]]},
        "R_GRY_M": {"label": "SOCK-GRY-M 整行(污损)", "target": "SOCK-GRY-M", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][3]], "received": [rl1["row_boxes"][4]]},
        "R_BLK_XL": {"label": "SOCK-BLK-XL 整行(干扰)", "target": "SOCK-BLK-XL", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][4]], "received": [rl1["row_boxes"][5]]},
        "R_BLU_L": {"label": "SOCK-BLU-L 整行", "target": "SOCK-BLU-L", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][5]], "received": [rl1["row_boxes"][3]]},
        "R_WHT_M": {"label": "SOCK-WHT-M 整行(干扰)", "target": "SOCK-WHT-M", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][6]], "received": [rl1["row_boxes"][2]]},
        "R_BLK_L": {"label": "SOCK-BLK-L 整行", "target": "SOCK-BLK-L", "tool": "crop_sku_rows", "outbound": [ol1["row_boxes"][7]], "received": [rl1["row_boxes"][1]]},
    }
    items1 = [
        _make_item_detail(sku="SOCK-BLK-M", item_name="黑色运动袜", spec="M", out_rows=[48], rec_rows=[46], anomaly="数量差异", tool="zoom_qty_cell", call={"tool": "zoom_qty_cell", "ids": ["Q_BLK_M"]}, reason="跨 7 行倒序对齐并排除同值干扰项 SOCK-BLK-XL(48)：出库第 1 行 48 双，实收第 7 行 46 双，少收 2 件。", sample_query="SOCK-BLK-M 为什么少了 2 件?", planner_thought="单内同时存在同款 M/L/XL（XL 恰好也为 48）且行序完全倒置，调用 zoom_qty_cell 带表头 2× 放大避免串读。"),
        _make_item_detail(sku="SOCK-WHT-L", item_name="白色运动袜", spec="L", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_WHT_L"]}, reason="与同款 M 码隔离，跨行序匹配一致：双方均为 30 双。", sample_query="SOCK-WHT-L 数量一致吗?", planner_thought="裁剪双侧完整商品行确认规格列为 L 码。"),
        _make_item_detail(sku="SOCK-GRY-M", item_name="灰色运动袜", spec="M", out_rows=[12], rec_rows=[None], anomaly="缺值遮挡", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_GRY_M"]}, reason="实收数量栏被炭黑墨渍完全涂抹无法辨认，零脑补置 null 并保留双侧局部图交人工复核。", sample_query="SOCK-GRY-M 的实收数量能确认吗?", planner_thought="初读标明 issue='blurry'，请求整行裁剪保留上下文供盲审确认是否可辨认，严禁猜测。"),
        _make_item_detail(sku="SOCK-BLK-XL", item_name="黑色运动袜", spec="XL", out_rows=[48], rec_rows=[48], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLK_XL"]}, reason="与 SOCK-BLK-M(48→46) 严格隔离，XL 码账实相符均为 48 双。", sample_query="SOCK-BLK-XL 和 M 码混淆了吗?", planner_thought="同款 XL 数量恰与 M 码出库相等，裁剪整行复核零混淆。"),
        _make_item_detail(sku="SOCK-BLU-L", item_name="蓝色运动袜", spec="L", out_rows=[24], rec_rows=[26], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLU_L"]}, reason="裁剪双侧行核清：出库 24 双，实收 26 双，多收 2 件。", sample_query="SOCK-BLU-L 实收多了几件?", planner_thought="请求 crop_sku_rows 精确核验实收多发数量，防止漏记入账。"),
        _make_item_detail(sku="SOCK-WHT-M", item_name="白色运动袜", spec="M", out_rows=[36], rec_rows=[36], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_WHT_M"]}, reason="与 L 码隔离核验一致：双方均为 36 双。", sample_query="SOCK-WHT-M 一致吗?", planner_thought="整行复核规格列为 M 码且数值一致。"),
        _make_item_detail(sku="SOCK-BLK-L", item_name="黑色运动袜", spec="L", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLK_L"]}, reason="与 M/XL 码严格隔离核对：L 码双方均为 20 双。", sample_query="SOCK-BLK-L 与 M 码区分开了吗?", planner_thought="裁剪整行确认规格列为 L 码，避免与 M/XL 混淆。"),
    ]
    samples.append(_WarehouseSample("01", "TR-00261224-001 · 杭州城西电商仓", "华东智慧总仓 → 杭州城西电商仓 · 2026-12-24 · 7 项明细待核验", "TR-00261224-001", "TR-00261224-001", False, oi1, ri1, ol1, rl1, _doc_from_rows("outbound", "TR-00261224-001", out_r1), _doc_from_rows("received", "TR-00261224-001", rec_r1), cands1, items1, "SOCK-BLK-M", "SOCK-BLU-L 实收多了几件?", {"extract": 1.42, "rules": 0.01, "plan_crop": 0.68, "audit": 1.15}))

    # 02 少收差异（7 行 + 相邻同值干扰项 SKU-1042-S=42 + 热敏断针淡字）
    out_r2 = [
        {"row_index": 1, "sku_code": "SKU-1011", "item_name": "矿泉水 550ml×24", "spec": "箱", "bin": "A-01", "unit": "箱", "qty": 30},
        {"row_index": 2, "sku_code": "SKU-1042-S", "item_name": "无糖乌龙茶", "spec": "S", "bin": "A-07", "unit": "箱", "qty": 42},
        {"row_index": 3, "sku_code": "SKU-1042-M", "item_name": "无糖乌龙茶", "spec": "M", "bin": "A-08", "unit": "箱", "qty": 48},
        {"row_index": 4, "sku_code": "SKU-1042-L", "item_name": "无糖乌龙茶", "spec": "L", "bin": "A-09", "unit": "箱", "qty": 20},
        {"row_index": 5, "sku_code": "SKU-1055", "item_name": "电解质水 500ml×24", "spec": "箱", "bin": "B-01", "unit": "箱", "qty": 35},
        {"row_index": 6, "sku_code": "SKU-1078", "item_name": "原味苏打水", "spec": "箱", "bin": "B-02", "unit": "箱", "qty": 16},
        {"row_index": 7, "sku_code": "SKU-1091", "item_name": "气泡苏打水 330ml×24", "spec": "箱", "bin": "B-04", "unit": "箱", "qty": 24},
    ]
    rec_r2 = [
        {"row_index": 1, "sku_code": "SKU-1011", "item_name": "矿泉水 550ml×24", "spec": "箱", "bin": "A-01", "unit": "箱", "qty": 30},
        {"row_index": 2, "sku_code": "SKU-1042-S", "item_name": "无糖乌龙茶", "spec": "S", "bin": "A-07", "unit": "箱", "qty": 42},
        {"row_index": 3, "sku_code": "SKU-1042-M", "item_name": "无糖乌龙茶", "spec": "M", "bin": "A-08", "unit": "箱", "qty": 42},
        {"row_index": 4, "sku_code": "SKU-1042-L", "item_name": "无糖乌龙茶", "spec": "L", "bin": "A-09", "unit": "箱", "qty": 20},
        {"row_index": 5, "sku_code": "SKU-1055", "item_name": "电解质水 500ml×24", "spec": "箱", "bin": "B-01", "unit": "箱", "qty": 35},
        {"row_index": 6, "sku_code": "SKU-1078", "item_name": "原味苏打水", "spec": "箱", "bin": "B-02", "unit": "箱", "qty": 16},
        {"row_index": 7, "sku_code": "SKU-1091", "item_name": "气泡苏打水 330ml×24", "spec": "箱", "bin": "B-04", "unit": "箱", "qty": 24},
    ]
    oi2, ol2 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="杭州西湖商超仓", order_no="TR-00261224-002", doc_date="2026-12-24", operator="周明轩", rows=out_r2)
    ri2, rl2 = _render_slip(doc_kind="received", title="杭州西湖商超仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="杭州西湖商超仓", order_no="TR-00261224-002", doc_date="2026-12-24", operator="张雨晴", rows=rec_r2, blur_rows={3})
    cands2 = {
        "Q_1042M": {"label": "SKU-1042-M 数量格(2×)", "target": "SKU-1042-M", "tool": "zoom_qty_cell", "outbound": [ol2["header_qty_box"], ol2["qty_boxes"][3]], "received": [rl2["header_qty_box"], rl2["qty_boxes"][3]]},
        "R_1011": {"label": "SKU-1011 整行", "target": "SKU-1011", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][1]], "received": [rl2["row_boxes"][1]]},
        "R_1042S": {"label": "SKU-1042-S 整行(邻行)", "target": "SKU-1042-S", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][2]], "received": [rl2["row_boxes"][2]]},
        "R_1042L": {"label": "SKU-1042-L 整行", "target": "SKU-1042-L", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][4]], "received": [rl2["row_boxes"][4]]},
        "R_1055": {"label": "SKU-1055 整行", "target": "SKU-1055", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][5]], "received": [rl2["row_boxes"][5]]},
        "R_1078": {"label": "SKU-1078 整行", "target": "SKU-1078", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][6]], "received": [rl2["row_boxes"][6]]},
        "R_1091": {"label": "SKU-1091 整行", "target": "SKU-1091", "tool": "crop_sku_rows", "outbound": [ol2["row_boxes"][7]], "received": [rl2["row_boxes"][7]]},
    }
    items2 = [
        _make_item_detail(sku="SKU-1011", item_name="矿泉水 550ml×24", spec="箱", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1011"]}, reason="双方均为 30 箱，核对一致。", sample_query="SKU-1011 数量对吗?", planner_thought="裁剪整行复核无异常。"),
        _make_item_detail(sku="SKU-1042-S", item_name="无糖乌龙茶", spec="S", out_rows=[42], rec_rows=[42], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1042S"]}, reason="紧邻 M 码淡字行，S 码双方均为 42 箱，未发生串行。", sample_query="SKU-1042-S 一致吗?", planner_thought="确认邻行 S 码读数 42 清晰无误。"),
        _make_item_detail(sku="SKU-1042-M", item_name="无糖乌龙茶", spec="M", out_rows=[48], rec_rows=[42], anomaly="数量差异", tool="zoom_qty_cell", call={"tool": "zoom_qty_cell", "ids": ["Q_1042M"]}, reason="实收数字热敏断针偏淡且夹在 S(42)/L(20) 之间，2× 放大确认出库 48 箱 vs 实收 42 箱，少收 6 件。", sample_query="SKU-1042-M 少收了几件?", planner_thought="热敏打印偏淡且紧邻 S/L 同品行，调用 zoom_qty_cell 带表头 2× 放大核清数字 42。"),
        _make_item_detail(sku="SKU-1042-L", item_name="无糖乌龙茶", spec="L", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1042L"]}, reason="L 码双方均为 20 箱。", sample_query="SKU-1042-L 一致吗?", planner_thought="确认 L 码与 M 码严格隔离。"),
        _make_item_detail(sku="SKU-1055", item_name="电解质水 500ml×24", spec="箱", out_rows=[35], rec_rows=[35], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1055"]}, reason="双方均为 35 箱。", sample_query="SKU-1055 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1078", item_name="原味苏打水", spec="箱", out_rows=[16], rec_rows=[16], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1078"]}, reason="双方均为 16 箱。", sample_query="SKU-1078 有差异吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1091", item_name="气泡苏打水 330ml×24", spec="箱", out_rows=[24], rec_rows=[24], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1091"]}, reason="双方均为 24 箱。", sample_query="SKU-1091 一致吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("02", "TR-00261224-002 · 杭州西湖商超仓", "华东智慧总仓 → 杭州西湖商超仓 · 2026-12-24 · 7 项明细待核验", "TR-00261224-002", "TR-00261224-002", False, oi2, ri2, ol2, rl2, _doc_from_rows("outbound", "TR-00261224-002", out_r2), _doc_from_rows("received", "TR-00261224-002", rec_r2), cands2, items2, "SKU-1042-M", "SKU-1042-M 少收了几件?", {"extract": 1.18, "rules": 0.01, "plan_crop": 0.54, "audit": 0.96}))

    # 03 多收差异（7 行 + M/L 同品干扰项 SKU-1108-M=18）
    out_r3 = [
        {"row_index": 1, "sku_code": "SKU-1108-M", "item_name": "浓缩洗衣凝珠 36颗/盒", "spec": "盒", "bin": "C-01", "unit": "盒", "qty": 18},
        {"row_index": 2, "sku_code": "SKU-1108-L", "item_name": "浓缩洗衣凝珠 52颗/盒", "spec": "盒", "bin": "C-02", "unit": "盒", "qty": 18},
        {"row_index": 3, "sku_code": "SKU-1122", "item_name": "抽纸 3 层×6", "spec": "提", "bin": "C-05", "unit": "提", "qty": 40},
        {"row_index": 4, "sku_code": "SKU-1139", "item_name": "厨房湿巾 80 抽", "spec": "包", "bin": "C-09", "unit": "包", "qty": 25},
        {"row_index": 5, "sku_code": "SKU-1154", "item_name": "除菌洗洁精 1.2kg", "spec": "瓶", "bin": "C-10", "unit": "瓶", "qty": 20},
        {"row_index": 6, "sku_code": "SKU-1168", "item_name": "柔顺留香珠 200g", "spec": "瓶", "bin": "C-12", "unit": "瓶", "qty": 24},
        {"row_index": 7, "sku_code": "SKU-1180", "item_name": "家用消毒液 1L", "spec": "瓶", "bin": "C-15", "unit": "瓶", "qty": 18},
    ]
    rec_r3 = [
        {**r, "qty": 22 if r["sku_code"] == "SKU-1108-L" else r["qty"]}
        for r in out_r3
    ]
    oi3, ol3 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="宁波北仑保税仓", order_no="TR-00261224-003", doc_date="2026-12-24", operator="王海涛", rows=out_r3)
    ri3, rl3 = _render_slip(doc_kind="received", title="宁波北仑保税仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="宁波北仑保税仓", order_no="TR-00261224-003", doc_date="2026-12-24", operator="李思琪", rows=rec_r3)
    cands3 = {
        "Q_1108": {"label": "SKU-1108-L 数量格(2×)", "target": "SKU-1108-L", "tool": "zoom_qty_cell", "outbound": [ol3["header_qty_box"], ol3["qty_boxes"][2]], "received": [rl3["header_qty_box"], rl3["qty_boxes"][2]]},
        "R_1108M": {"label": "SKU-1108-M 整行(邻行)", "target": "SKU-1108-M", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][1]], "received": [rl3["row_boxes"][1]]},
        "R_1122": {"label": "SKU-1122 整行", "target": "SKU-1122", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][3]], "received": [rl3["row_boxes"][3]]},
        "R_1139": {"label": "SKU-1139 整行", "target": "SKU-1139", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][4]], "received": [rl3["row_boxes"][4]]},
        "R_1154": {"label": "SKU-1154 整行", "target": "SKU-1154", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][5]], "received": [rl3["row_boxes"][5]]},
        "R_1168": {"label": "SKU-1168 整行", "target": "SKU-1168", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][6]], "received": [rl3["row_boxes"][6]]},
        "R_1180": {"label": "SKU-1180 整行", "target": "SKU-1180", "tool": "crop_sku_rows", "outbound": [ol3["row_boxes"][7]], "received": [rl3["row_boxes"][7]]},
    }
    items3 = [
        _make_item_detail(sku="SKU-1108-M", item_name="浓缩洗衣凝珠 36颗/盒", spec="盒", out_rows=[18], rec_rows=[18], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1108M"]}, reason="同品 36 颗装双方均为 18 盒，未与 52 颗装混淆。", sample_query="SKU-1108-M 一致吗?", planner_thought="核对同系列相邻规格无差异。"),
        _make_item_detail(sku="SKU-1108-L", item_name="浓缩洗衣凝珠 52颗/盒", spec="盒", out_rows=[18], rec_rows=[22], anomaly="数量差异", tool="zoom_qty_cell", call={"tool": "zoom_qty_cell", "ids": ["Q_1108"]}, reason="2× 放大核清出库 18 盒、实收 22 盒，多收 4 件，需发起补单或退回。", sample_query="SKU-1108-L 实收多了几件?", planner_thought="请求 zoom_qty_cell 核实 52 颗装实收多发 4 盒，排除与邻行 18 混淆。"),
        _make_item_detail(sku="SKU-1122", item_name="抽纸 3 层×6", spec="提", out_rows=[40], rec_rows=[40], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1122"]}, reason="双方均为 40 提。", sample_query="SKU-1122 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1139", item_name="厨房湿巾 80 抽", spec="包", out_rows=[25], rec_rows=[25], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1139"]}, reason="双方均为 25 包。", sample_query="SKU-1139 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1154", item_name="除菌洗洁精 1.2kg", spec="瓶", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1154"]}, reason="双方均为 20 瓶。", sample_query="SKU-1154 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1168", item_name="柔顺留香珠 200g", spec="瓶", out_rows=[24], rec_rows=[24], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1168"]}, reason="双方均为 24 瓶。", sample_query="SKU-1168 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-1180", item_name="家用消毒液 1L", spec="瓶", out_rows=[18], rec_rows=[18], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_1180"]}, reason="双方均为 18 瓶。", sample_query="SKU-1180 一致吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("03", "TR-00261224-003 · 宁波北仑保税仓", "华东智慧总仓 → 宁波北仑保税仓 · 2026-12-24 · 7 项明细待核验", "TR-00261224-003", "TR-00261224-003", False, oi3, ri3, ol3, rl3, _doc_from_rows("outbound", "TR-00261224-003", out_r3), _doc_from_rows("received", "TR-00261224-003", rec_r3), cands3, items3, "SKU-1108-L", "SKU-1108-L 实收多了几件?", {"extract": 1.05, "rules": 0.01, "plan_crop": 0.49, "audit": 0.88}))

    # 04 行序完全打乱（7 行零误报）
    out_r4 = [
        {"row_index": 1, "sku_code": "TEA-GRN-S", "item_name": "龙井绿茶礼盒", "spec": "盒", "bin": "E-01", "unit": "盒", "qty": 12},
        {"row_index": 2, "sku_code": "TEA-BLK-M", "item_name": "正山小种红茶", "spec": "罐", "bin": "E-03", "unit": "罐", "qty": 28},
        {"row_index": 3, "sku_code": "TEA-OOL-L", "item_name": "大红袍乌龙茶", "spec": "罐", "bin": "E-06", "unit": "罐", "qty": 15},
        {"row_index": 4, "sku_code": "TEA-JSM-S", "item_name": "茉莉花茶", "spec": "袋", "bin": "E-08", "unit": "袋", "qty": 36},
        {"row_index": 5, "sku_code": "TEA-GRN-L", "item_name": "龙井绿茶礼盒", "spec": "L盒", "bin": "E-02", "unit": "盒", "qty": 18},
        {"row_index": 6, "sku_code": "TEA-PUH-M", "item_name": "陈年普洱熟茶饼", "spec": "饼", "bin": "E-10", "unit": "饼", "qty": 22},
        {"row_index": 7, "sku_code": "TEA-WHT-S", "item_name": "福鼎白毫银针", "spec": "罐", "bin": "E-12", "unit": "罐", "qty": 14},
    ]
    perm4 = [4, 1, 6, 0, 5, 2, 3]  # [5, 2, 7, 1, 6, 3, 4] 1-indexed
    rec_r4 = [{**out_r4[src_i], "row_index": i + 1} for i, src_i in enumerate(perm4)]
    oi4, ol4 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="苏州园区精益仓", order_no="TR-00261224-004", doc_date="2026-12-24", operator="林志远", rows=out_r4)
    ri4, rl4 = _render_slip(doc_kind="received", title="苏州园区精益仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="苏州园区精益仓", order_no="TR-00261224-004", doc_date="2026-12-24", operator="陈晓敏", rows=rec_r4)
    cands4 = {
        "R_GRN": {"label": "TEA-GRN-S 跨行对齐", "target": "TEA-GRN-S", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][1]], "received": [rl4["row_boxes"][4]]},
        "R_BLK": {"label": "TEA-BLK-M 整行", "target": "TEA-BLK-M", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][2]], "received": [rl4["row_boxes"][2]]},
        "R_OOL": {"label": "TEA-OOL-L 跨行对齐", "target": "TEA-OOL-L", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][3]], "received": [rl4["row_boxes"][6]]},
        "R_JSM": {"label": "TEA-JSM-S 跨行对齐", "target": "TEA-JSM-S", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][4]], "received": [rl4["row_boxes"][7]]},
        "R_GRNL": {"label": "TEA-GRN-L 跨行对齐", "target": "TEA-GRN-L", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][5]], "received": [rl4["row_boxes"][1]]},
        "R_PUH": {"label": "TEA-PUH-M 跨行对齐", "target": "TEA-PUH-M", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][6]], "received": [rl4["row_boxes"][5]]},
        "R_WHT": {"label": "TEA-WHT-S 跨行对齐", "target": "TEA-WHT-S", "tool": "crop_sku_rows", "outbound": [ol4["row_boxes"][7]], "received": [rl4["row_boxes"][3]]},
    }
    items4 = [
        _make_item_detail(sku="TEA-GRN-S", item_name="龙井绿茶礼盒", spec="盒", out_rows=[12], rec_rows=[12], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_GRN"]}, reason="出库第 1 行对齐实收第 4 行，均为 12 盒，零误报。", sample_query="TEA-GRN-S 行序打乱后数量一致吗?", planner_thought="跨 7 行乱序对齐出库第 1 行与实收第 4 行验证一致。"),
        _make_item_detail(sku="TEA-BLK-M", item_name="正山小种红茶", spec="罐", out_rows=[28], rec_rows=[28], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BLK"]}, reason="双方均为 28 罐。", sample_query="TEA-BLK-M 数量对吗?", planner_thought="对齐验证一致。"),
        _make_item_detail(sku="TEA-OOL-L", item_name="大红袍乌龙茶", spec="罐", out_rows=[15], rec_rows=[15], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_OOL"]}, reason="出库第 3 行对齐实收第 6 行，均为 15 罐。", sample_query="TEA-OOL-L 数量一致吗?", planner_thought="跨行序对齐验证一致。"),
        _make_item_detail(sku="TEA-JSM-S", item_name="茉莉花茶", spec="袋", out_rows=[36], rec_rows=[36], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_JSM"]}, reason="出库第 4 行对齐实收第 7 行，均为 36 袋。", sample_query="TEA-JSM-S 数量一致吗?", planner_thought="跨行序对齐验证一致。"),
        _make_item_detail(sku="TEA-GRN-L", item_name="龙井绿茶礼盒", spec="L盒", out_rows=[18], rec_rows=[18], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_GRNL"]}, reason="出库第 5 行对齐实收第 1 行，与 S 盒严格隔离，均为 18 盒。", sample_query="TEA-GRN-L 一致吗?", planner_thought="跨行序对齐验证一致。"),
        _make_item_detail(sku="TEA-PUH-M", item_name="陈年普洱熟茶饼", spec="饼", out_rows=[22], rec_rows=[22], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_PUH"]}, reason="出库第 6 行对齐实收第 5 行，均为 22 饼。", sample_query="TEA-PUH-M 一致吗?", planner_thought="跨行序对齐验证一致。"),
        _make_item_detail(sku="TEA-WHT-S", item_name="福鼎白毫银针", spec="罐", out_rows=[14], rec_rows=[14], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_WHT"]}, reason="出库第 7 行对齐实收第 3 行，均为 14 罐。", sample_query="TEA-WHT-S 一致吗?", planner_thought="跨行序对齐验证一致。"),
    ]
    samples.append(_WarehouseSample("04", "TR-00261224-004 · 苏州园区精益仓", "华东智慧总仓 → 苏州园区精益仓 · 2026-12-24 · 7 项明细待核验", "TR-00261224-004", "TR-00261224-004", False, oi4, ri4, ol4, rl4, _doc_from_rows("outbound", "TR-00261224-004", out_r4), _doc_from_rows("received", "TR-00261224-004", rec_r4), cands4, items4, "TEA-GRN-S", "TEA-GRN-S 行序打乱后数量一致吗?", {"extract": 1.24, "rules": 0.01, "plan_crop": 0.0, "audit": 0.0}))

    # 05 同码跨温区/库位分行（出库 7 行 / 实收 8 行满表！）
    out_r5 = [
        {"row_index": 1, "sku_code": "SKU-2081-L", "item_name": "低温巴氏鲜奶 950ml", "spec": "瓶", "bin": "C1-03", "unit": "瓶", "qty": 15},
        {"row_index": 2, "sku_code": "SKU-2110", "item_name": "低温酸奶 180g×4", "spec": "组", "bin": "C1-05", "unit": "组", "qty": 24},
        {"row_index": 3, "sku_code": "SKU-2081-M", "item_name": "低温巴氏鲜奶 450ml", "spec": "瓶", "bin": "C1-08", "unit": "瓶", "qty": 20},
        {"row_index": 4, "sku_code": "SKU-2081-L", "item_name": "低温巴氏鲜奶 950ml", "spec": "瓶", "bin": "C2-11", "unit": "瓶", "qty": 25},
        {"row_index": 5, "sku_code": "SKU-2156", "item_name": "全脂纯牛奶 1L", "spec": "箱", "bin": "C2-14", "unit": "箱", "qty": 18},
        {"row_index": 6, "sku_code": "SKU-2172", "item_name": "淡奶油 1L（冷链）", "spec": "盒", "bin": "C3-02", "unit": "盒", "qty": 16},
        {"row_index": 7, "sku_code": "SKU-2190", "item_name": "马苏里拉奶酪 450g", "spec": "袋", "bin": "C3-09", "unit": "袋", "qty": 30},
    ]
    rec_r5 = [
        {"row_index": 1, "sku_code": "SKU-2081-L", "item_name": "低温巴氏鲜奶 950ml", "spec": "瓶", "bin": "C1-03", "unit": "瓶", "qty": 10},
        {"row_index": 2, "sku_code": "SKU-2110", "item_name": "低温酸奶 180g×4", "spec": "组", "bin": "C1-05", "unit": "组", "qty": 24},
        {"row_index": 3, "sku_code": "SKU-2081-M", "item_name": "低温巴氏鲜奶 450ml", "spec": "瓶", "bin": "C1-08", "unit": "瓶", "qty": 20},
        {"row_index": 4, "sku_code": "SKU-2081-L", "item_name": "低温巴氏鲜奶 950ml", "spec": "瓶", "bin": "C2-11", "unit": "瓶", "qty": 18},
        {"row_index": 5, "sku_code": "SKU-2156", "item_name": "全脂纯牛奶 1L", "spec": "箱", "bin": "C2-14", "unit": "箱", "qty": 18},
        {"row_index": 6, "sku_code": "SKU-2172", "item_name": "淡奶油 1L（冷链）", "spec": "盒", "bin": "C3-02", "unit": "盒", "qty": 16},
        {"row_index": 7, "sku_code": "SKU-2081-L", "item_name": "低温巴氏鲜奶 950ml", "spec": "瓶", "bin": "C3-05", "unit": "瓶", "qty": 12},
        {"row_index": 8, "sku_code": "SKU-2190", "item_name": "马苏里拉奶酪 450g", "spec": "袋", "bin": "C3-09", "unit": "袋", "qty": 30},
    ]
    oi5, ol5 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="南京江宁冷链仓", order_no="TR-00261224-005", doc_date="2026-12-24", operator="赵建国", rows=out_r5)
    ri5, rl5 = _render_slip(doc_kind="received", title="南京江宁冷链仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="南京江宁冷链仓", order_no="TR-00261224-005", doc_date="2026-12-24", operator="孙嘉豪", rows=rec_r5)
    cands5 = {
        "M_GRP1": {"label": "SKU-2081-L 分行组 A", "target": "SKU-2081-L", "tool": "collect_multi_rows", "outbound": [ol5["row_boxes"][1]], "received": [rl5["row_boxes"][1]]},
        "M_GRP2": {"label": "SKU-2081-L 分行组 B", "target": "SKU-2081-L", "tool": "collect_multi_rows", "outbound": [ol5["row_boxes"][4]], "received": [rl5["row_boxes"][4], rl5["row_boxes"][7]]},
        "R_2110": {"label": "SKU-2110 整行", "target": "SKU-2110", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][2]], "received": [rl5["row_boxes"][2]]},
        "R_2081M": {"label": "SKU-2081-M 整行(规格干扰)", "target": "SKU-2081-M", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][3]], "received": [rl5["row_boxes"][3]]},
        "R_2156": {"label": "SKU-2156 整行", "target": "SKU-2156", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][5]], "received": [rl5["row_boxes"][5]]},
        "R_2172": {"label": "SKU-2172 整行", "target": "SKU-2172", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][6]], "received": [rl5["row_boxes"][6]]},
        "R_2190": {"label": "SKU-2190 整行", "target": "SKU-2190", "tool": "crop_sku_rows", "outbound": [ol5["row_boxes"][7]], "received": [rl5["row_boxes"][8]]},
    }
    items5 = [
        _make_item_detail(sku="SKU-2081-L", item_name="低温巴氏鲜奶 950ml", spec="瓶", out_rows=[15, 25], rec_rows=[10, 18, 12], anomaly="同 SKU 分行", tool="collect_multi_rows", call={"tool": "collect_multi_rows", "ids": ["M_GRP1", "M_GRP2"]}, reason="跨 C1/C2/C3 三个冷库位多行拼接核清（排除 450ml 规格 SKU-2081-M）：出库 15+25=40，实收 10+18+12=40，一致自动放行。", sample_query="SKU-2081-L 分多行记录，总数一致吗?", planner_thought="同 SKU 分散在 C1-03/C2-11/C3-05 三个冷库位，协议要求一次性选全 M_GRP1 与 M_GRP2（漏选将被拦截）。"),
        _make_item_detail(sku="SKU-2110", item_name="低温酸奶 180g×4", spec="组", out_rows=[24], rec_rows=[24], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2110"]}, reason="核对一致：24 组。", sample_query="SKU-2110 数量对吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-2081-M", item_name="低温巴氏鲜奶 450ml", spec="瓶", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2081M"]}, reason="与 950ml 装严格隔离，双方均为 20 瓶。", sample_query="SKU-2081-M 和 950ml 混了吗?", planner_thought="裁剪确认 450ml 规格独立核算。"),
        _make_item_detail(sku="SKU-2156", item_name="全脂纯牛奶 1L", spec="箱", out_rows=[18], rec_rows=[18], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2156"]}, reason="核对一致：18 箱。", sample_query="SKU-2156 数量对吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-2172", item_name="淡奶油 1L（冷链）", spec="盒", out_rows=[16], rec_rows=[16], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2172"]}, reason="核对一致：16 盒。", sample_query="SKU-2172 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="SKU-2190", item_name="马苏里拉奶酪 450g", spec="袋", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_2190"]}, reason="核对一致：30 袋。", sample_query="SKU-2190 一致吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("05", "TR-00261224-005 · 南京江宁冷链仓", "华东智慧总仓 → 南京江宁冷链仓 · 2026-12-24 · 6 项明细（实收 8 行）", "TR-00261224-005", "TR-00261224-005", False, oi5, ri5, ol5, rl5, _doc_from_rows("outbound", "TR-00261224-005", out_r5), _doc_from_rows("received", "TR-00261224-005", rec_r5), cands5, items5, "SKU-2081-L", "SKU-2081-L 分多行记录，总数一致吗?", {"extract": 1.31, "rules": 0.01, "plan_crop": 0.62, "audit": 1.08}))

    # 06 单号冲突（6 行全一致，仅末两位颠倒触发熔断）
    out_r6 = [
        {"row_index": 1, "sku_code": "SKU-4001", "item_name": "烘焙咖啡豆 1kg", "spec": "袋", "bin": "D-01", "unit": "袋", "qty": 10},
        {"row_index": 2, "sku_code": "SKU-4022", "item_name": "可可粉 500g", "spec": "罐", "bin": "D-04", "unit": "罐", "qty": 16},
        {"row_index": 3, "sku_code": "SKU-4058", "item_name": "海盐焦糖糖浆", "spec": "瓶", "bin": "D-07", "unit": "瓶", "qty": 12},
        {"row_index": 4, "sku_code": "SKU-4064", "item_name": "香草风味糖浆 750ml", "spec": "瓶", "bin": "D-08", "unit": "瓶", "qty": 14},
        {"row_index": 5, "sku_code": "SKU-4079", "item_name": "燕麦奶 1L×6", "spec": "箱", "bin": "D-11", "unit": "箱", "qty": 20},
        {"row_index": 6, "sku_code": "SKU-4091", "item_name": "手冲滤纸 V60（100张）", "spec": "盒", "bin": "D-14", "unit": "盒", "qty": 32},
    ]
    oi6, ol6 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="无锡太湖分仓", order_no="TR-00261224-006", doc_date="2026-12-24", operator="王海涛", rows=out_r6)
    ri6, rl6 = _render_slip(doc_kind="received", title="无锡太湖分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="无锡太湖分仓", order_no="TR-00261224-060", doc_date="2026-12-24", operator="李思琪", rows=out_r6)
    cands6 = {
        "HDR_NO": {"label": "表头条码与调拨单号区", "target": "transfer_order_no", "tool": "crop_order_no", "outbound": [ol6["order_box"]], "received": [rl6["order_box"]]},
        "R_4001": {"label": "SKU-4001 整行", "target": "SKU-4001", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][1]], "received": [rl6["row_boxes"][1]]},
        "R_4022": {"label": "SKU-4022 整行", "target": "SKU-4022", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][2]], "received": [rl6["row_boxes"][2]]},
        "R_4058": {"label": "SKU-4058 整行", "target": "SKU-4058", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][3]], "received": [rl6["row_boxes"][3]]},
        "R_4064": {"label": "SKU-4064 整行", "target": "SKU-4064", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][4]], "received": [rl6["row_boxes"][4]]},
        "R_4079": {"label": "SKU-4079 整行", "target": "SKU-4079", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][5]], "received": [rl6["row_boxes"][5]]},
        "R_4091": {"label": "SKU-4091 整行", "target": "SKU-4091", "tool": "crop_sku_rows", "outbound": [ol6["row_boxes"][6]], "received": [rl6["row_boxes"][6]]},
    }
    items6 = [
        _make_item_detail(sku="transfer_order_no", item_name="调拨单号（保留前导零）", spec=None, out_rows=[], rec_rows=[], anomaly="单号冲突", tool="crop_order_no", call={"tool": "crop_order_no", "ids": ["HDR_NO"]}, order_no="TR-00261224-006", order_out="TR-00261224-006", order_rec="TR-00261224-060", reason="6 项明细件数全部一致，但单号末两位颠倒（006 ≠ 060），按分流规则暂停本批次核对。", sample_query="两张单据的调拨单号一致吗?", planner_thought="请求 crop_order_no 裁剪双侧条码与单号框，严格按原样字符串复核。"),
        _make_item_detail(sku="SKU-4001", item_name="烘焙咖啡豆 1kg", spec="袋", out_rows=[10], rec_rows=[10], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4001"]}, reason="单品数量均为 10 袋（批次因单号冲突暂停）。", sample_query="SKU-4001 数量一致吗?", planner_thought="批次已挂起，仅核验单品数值一致。"),
        _make_item_detail(sku="SKU-4022", item_name="可可粉 500g", spec="罐", out_rows=[16], rec_rows=[16], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4022"]}, reason="单品数量均为 16 罐（批次因单号冲突暂停）。", sample_query="SKU-4022 数量一致吗?", planner_thought="整行复核数值一致。"),
        _make_item_detail(sku="SKU-4058", item_name="海盐焦糖糖浆", spec="瓶", out_rows=[12], rec_rows=[12], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4058"]}, reason="单品数量均为 12 瓶（批次因单号冲突暂停）。", sample_query="SKU-4058 数量一致吗?", planner_thought="整行复核数值一致。"),
        _make_item_detail(sku="SKU-4064", item_name="香草风味糖浆 750ml", spec="瓶", out_rows=[14], rec_rows=[14], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4064"]}, reason="单品数量均为 14 瓶（批次因单号冲突暂停）。", sample_query="SKU-4064 一致吗?", planner_thought="整行复核数值一致。"),
        _make_item_detail(sku="SKU-4079", item_name="燕麦奶 1L×6", spec="箱", out_rows=[20], rec_rows=[20], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4079"]}, reason="单品数量均为 20 箱（批次因单号冲突暂停）。", sample_query="SKU-4079 一致吗?", planner_thought="整行复核数值一致。"),
        _make_item_detail(sku="SKU-4091", item_name="手冲滤纸 V60（100张）", spec="盒", out_rows=[32], rec_rows=[32], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_4091"]}, reason="单品数量均为 32 盒（批次因单号冲突暂停）。", sample_query="SKU-4091 一致吗?", planner_thought="整行复核数值一致。"),
    ]
    samples.append(_WarehouseSample("06", "TR-00261224-006 · 无锡太湖分仓", "华东智慧总仓 → 无锡太湖分仓 · 2026-12-24 · 6 项明细待核验", "TR-00261224-006", "TR-00261224-060", True, oi6, ri6, ol6, rl6, _doc_from_rows("outbound", "TR-00261224-006", out_r6), _doc_from_rows("received", "TR-00261224-060", out_r6), cands6, items6, "transfer_order_no", "两张单据的调拨单号一致吗?", {"extract": 1.12, "rules": 0.01, "plan_crop": 0.45, "audit": 0.89}))

    # 07 封签遮挡（7 行高密度包装耗材，BOX-L 牛皮纸封签完全覆盖）
    out_r7 = [
        {"row_index": 1, "sku_code": "BOX-S", "item_name": "小号纸箱 30×20cm", "spec": "个", "bin": "P-01", "unit": "个", "qty": 30},
        {"row_index": 2, "sku_code": "BOX-M", "item_name": "中号纸箱 40×30cm", "spec": "个", "bin": "P-02", "unit": "个", "qty": 25},
        {"row_index": 3, "sku_code": "BOX-L", "item_name": "五层加厚瓦楞箱 50×40cm", "spec": "个", "bin": "P-05", "unit": "个", "qty": 20},
        {"row_index": 4, "sku_code": "BOX-XL", "item_name": "特大号瓦楞箱 60×40cm", "spec": "个", "bin": "P-06", "unit": "个", "qty": 15},
        {"row_index": 5, "sku_code": "TAPE-48", "item_name": "封箱透明胶带 48mm", "spec": "卷", "bin": "P-08", "unit": "卷", "qty": 50},
        {"row_index": 6, "sku_code": "BBL-50M", "item_name": "缓冲气泡膜 50m", "spec": "卷", "bin": "P-11", "unit": "卷", "qty": 12},
        {"row_index": 7, "sku_code": "LBL-100", "item_name": "热敏面单纸 100×150", "spec": "卷", "bin": "P-14", "unit": "卷", "qty": 40},
    ]
    rec_r7 = [
        {**r, "qty": None, "issue": "occluded"} if r["sku_code"] == "BOX-L" else r
        for r in out_r7
    ]
    oi7, ol7 = _render_slip(doc_kind="outbound", title="华东智慧仓配 · 调拨出库单", subtitle_en="EAST-CHINA SMART FULFILLMENT · OUTBOUND TRANSFER SLIP", warehouse_from="华东智慧总仓", warehouse_to="城南包装分仓", order_no="TR-00261224-007", doc_date="2026-12-24", operator="林志远", rows=out_r7)
    ri7, rl7 = _render_slip(doc_kind="received", title="城南包装分仓 · 实收验收单", subtitle_en="EAST-CHINA SMART FULFILLMENT · GOODS RECEIPT VERIFICATION", warehouse_from="华东智慧总仓", warehouse_to="城南包装分仓", order_no="TR-00261224-007", doc_date="2026-12-24", operator="陈晓敏", rows=rec_r7, seal_rows={3})
    cands7 = {
        "R_BOX_S": {"label": "BOX-S 整行", "target": "BOX-S", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][1]], "received": [rl7["row_boxes"][1]]},
        "R_BOX_M": {"label": "BOX-M 整行", "target": "BOX-M", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][2]], "received": [rl7["row_boxes"][2]]},
        "R_BOX_L": {"label": "BOX-L 整行（封签遮挡）", "target": "BOX-L", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][3]], "received": [rl7["row_boxes"][3]]},
        "R_BOX_XL": {"label": "BOX-XL 整行", "target": "BOX-XL", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][4]], "received": [rl7["row_boxes"][4]]},
        "R_TAPE": {"label": "TAPE-48 整行", "target": "TAPE-48", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][5]], "received": [rl7["row_boxes"][5]]},
        "R_BBL": {"label": "BBL-50M 整行", "target": "BBL-50M", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][6]], "received": [rl7["row_boxes"][6]]},
        "R_LBL": {"label": "LBL-100 整行", "target": "LBL-100", "tool": "crop_sku_rows", "outbound": [ol7["row_boxes"][7]], "received": [rl7["row_boxes"][7]]},
    }
    items7 = [
        _make_item_detail(sku="BOX-S", item_name="小号纸箱 30×20cm", spec="个", out_rows=[30], rec_rows=[30], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_S"]}, reason="双方均为 30 个，一致。", sample_query="BOX-S 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="BOX-M", item_name="中号纸箱 40×30cm", spec="个", out_rows=[25], rec_rows=[25], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_M"]}, reason="双方均为 25 个，一致。", sample_query="BOX-M 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="BOX-L", item_name="五层加厚瓦楞箱 50×40cm", spec="个", out_rows=[20], rec_rows=[None], anomaly="缺值遮挡", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_L"]}, reason="牛皮纸封签挡住了实收件数。模型严守零脑补原则未猜数，保留双侧局部图供人工核对。", sample_query="BOX-L 的实收数量能确认吗?", planner_thought="识别到牛皮纸封签覆盖实收格，调用 crop_sku_rows 留存双侧完整证据行供人工查验。"),
        _make_item_detail(sku="BOX-XL", item_name="特大号瓦楞箱 60×40cm", spec="个", out_rows=[15], rec_rows=[15], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BOX_XL"]}, reason="双方均为 15 个，一致。", sample_query="BOX-XL 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="TAPE-48", item_name="封箱透明胶带 48mm", spec="卷", out_rows=[50], rec_rows=[50], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_TAPE"]}, reason="双方均为 50 卷，一致。", sample_query="TAPE-48 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="BBL-50M", item_name="缓冲气泡膜 50m", spec="卷", out_rows=[12], rec_rows=[12], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_BBL"]}, reason="双方均为 12 卷，一致。", sample_query="BBL-50M 一致吗?", planner_thought="整行复核一致。"),
        _make_item_detail(sku="LBL-100", item_name="热敏面单纸 100×150", spec="卷", out_rows=[40], rec_rows=[40], anomaly="数量差异", tool="crop_sku_rows", call={"tool": "crop_sku_rows", "ids": ["R_LBL"]}, reason="双方均为 40 卷，一致。", sample_query="LBL-100 一致吗?", planner_thought="整行复核一致。"),
    ]
    samples.append(_WarehouseSample("07", "TR-00261224-007 · 城南包装分仓", "华东智慧总仓 → 城南包装分仓 · 2026-12-24 · 7 项明细待核验", "TR-00261224-007", "TR-00261224-007", False, oi7, ri7, ol7, rl7, _doc_from_rows("outbound", "TR-00261224-007", out_r7), _doc_from_rows("received", "TR-00261224-007", rec_r7), cands7, items7, "BOX-L", "BOX-L 的实收数量能确认吗?", {"extract": 1.21, "rules": 0.01, "plan_crop": 0.58, "audit": 0.94}))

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
            raise ValueError("示例单据不支持通过 Web 表单修改。")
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
            raise ValueError("示例单据不可删除。")
        return self.library.delete_custom(case_id)

    def get_library_run_inputs(
        self, case_id: str
    ) -> tuple[Image.Image, Image.Image, dict[str, dict[str, Any]] | None, dict[str, Any]]:
        if case_id in self._samples:
            sc = self._require(case_id)
            return sc.outbound_img.copy(), sc.received_img.copy(), sc.candidates, {"order_no": sc.order_no_out, "label": sc.dropdown_label}
        return self.library.load_custom_images(case_id)
