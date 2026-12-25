"""Data loading, curated filtering, live Protocol v2.1 rendering, and optional remote API."""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from rlmtc.tools.visual import (
    MAX_EDIT_REGIONS,
    MAX_KEEP_REGIONS,
    VALID_TOOLS,
    apply_edit,
    extract_answer,
    parse,
    prompt,
    question_text,
    reader_prompt,
    regions,
    reward,
)

DEFAULT_SPLITS = ("chart_test", "table_test")
FLAGSHIP_IDS: dict[str, str] = {
    "chart_test": "chart_test-80",
    "table_test": "table_test-8",
}


def default_collab_dir() -> Path:
    """Prefer outputs/collab_v2 when present, falling back to legacy outputs/collab."""
    v2 = Path("outputs/collab_v2")
    return v2 if v2.is_dir() else Path("outputs/collab")

_SOURCE_LABELS: dict[str, str] = {
    "chartqa_h_bar": "横向柱图",
    "chartqa_v_bar": "纵向柱图",
    "vtabfact": "vTabFact 表格核验",
    "vwtq": "vWTQ 表格问答",
    "vwtq_syn": "vWTQ 合成表格",
}

_FILTER_LABELS: dict[str, str] = {
    "visual_rescue_rl": "视觉纠错",
    "visual_rescue_base": "Base 视觉纠错",
    "rl_beats_base": "RL 优于基座",
    "tool_called": "触发视觉工具",
    "all": "全部题目",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(image: Image.Image) -> str:
    encoded = base64.b64encode(_png_bytes(image)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _format_reader_entry(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    final_text = str(row.get("final") or "")
    return {
        "answer": extract_answer(final_text),
        "final": final_text,
        "first": str(row.get("first") or ""),
        "correct": bool(row.get("correct", 0)),
        "seconds": round(float(row.get("seconds") or 0.0), 3),
        "tool": row.get("tool"),
    }


def _validate_edit_error(
    tool: str,
    ids: list[str],
    boxes: dict[str, list[Any]],
) -> str:
    if tool not in VALID_TOOLS:
        return f"不支持的工具类型 {tool!r}，仅允许: {', '.join(VALID_TOOLS)}。"
    if not ids:
        return "请至少选择 1 个候选区域 ID。"
    missing = [key for key in ids if key not in boxes]
    if missing:
        return f"包含无效区域 ID: {', '.join(missing)}。"
    deduped = list(dict.fromkeys(ids))
    limit = MAX_KEEP_REGIONS if tool == "keep" else MAX_EDIT_REGIONS
    if len(deduped) > limit:
        return f"工具 {tool!r} 最多允许选择 {limit} 个唯一区域，当前选择了 {len(deduped)} 个。"
    axes = {key[0] for key in deduped}
    if len(axes) > 1 and not (tool in ("box", "highlight") and axes == {"R", "C"}):
        return (
            "协议 v2.1 禁止跨轴混选该工具：仅表格上的 box/highlight 允许同时组合行 (R) 与列 (C)，"
            "图表与 keep 工具必须保持同轴。"
        )
    return "工具参数不符合协议 v2.1 校验规则。"


@dataclass(slots=True)
class _SplitBundle:
    split: str
    items: dict[str, dict[str, Any]]
    order: list[str]
    collab: dict[str, dict[str, dict[str, Any]]]
    eval_grpo354: dict[str, dict[str, Any]]
    p1_summary: dict[str, dict[str, Any]]
    summary: dict[str, Any]
    curated: dict[str, list[str]]


class DemoStore:
    """In-memory index over test datasets, saved collab outputs, and live PIL rendering."""

    def __init__(
        self,
        data_dir: Path = Path("data/vtool"),
        collab_dir: Path | None = None,
        eval_dir: Path = Path("outputs/eval"),
        splits: tuple[str, ...] = DEFAULT_SPLITS,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.collab_dir = Path(collab_dir) if collab_dir is not None else default_collab_dir()
        self.eval_dir = Path(eval_dir)
        self._splits: dict[str, _SplitBundle] = {}
        for split in splits:
            bundle = self._load_split(split)
            if bundle is not None:
                self._splits[split] = bundle

    def _load_split(self, split: str) -> _SplitBundle | None:
        dataset_path = self.data_dir / f"{split}.jsonl"
        rows = _read_jsonl(dataset_path)
        if not rows:
            return None
        items = {str(r["id"]): r for r in rows}
        order = [str(r["id"]) for r in rows]

        split_collab = self.collab_dir / split
        collab: dict[str, dict[str, dict[str, Any]]] = {}
        for key in ("direct", "base", "base_text", "rl", "rl_text"):
            records = _read_jsonl(split_collab / f"{key}.jsonl")
            collab[key] = {str(r["id"]): r for r in records}

        summary_path = split_collab / "summary.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.is_file()
            else {}
        )

        p1_summary: dict[str, dict[str, Any]] = {}
        eval_grpo354: dict[str, dict[str, Any]] = {}
        for key in ("base", "sft", "grpo50", "grpo354"):
            recs = _read_jsonl(self.eval_dir / split / f"{key}.jsonl")
            if key == "grpo354":
                eval_grpo354 = {str(r["id"]): r for r in recs}
            if recs:
                n = len(recs)
                p1_summary[key] = {
                    "n": n,
                    "accuracy": sum(float(bool(r.get("correct", 0))) for r in recs) / n,
                    "tool_rate": sum(1.0 for r in recs if r.get("tool")) / n,
                    "seconds": sum(float(r.get("seconds") or 0.0) for r in recs) / n,
                }

        visual_rescue_rl: list[str] = []
        visual_rescue_base: list[str] = []
        rl_beats_base: list[str] = []
        tool_called: list[str] = []
        for item_id in order:
            d = collab["direct"].get(item_id)
            rt = collab["rl_text"].get(item_id)
            r = collab["rl"].get(item_id)
            bt = collab["base_text"].get(item_id)
            b = collab["base"].get(item_id)
            if r and r.get("tool"):
                tool_called.append(item_id)
            if d and rt and r and not d.get("correct") and not rt.get("correct") and r.get("correct"):
                visual_rescue_rl.append(item_id)
            if d and bt and b and not d.get("correct") and not bt.get("correct") and b.get("correct"):
                visual_rescue_base.append(item_id)
            if b and r and not b.get("correct") and r.get("correct") and r.get("tool"):
                rl_beats_base.append(item_id)

        curated = {
            "visual_rescue_rl": visual_rescue_rl,
            "visual_rescue_base": visual_rescue_base,
            "rl_beats_base": rl_beats_base,
            "tool_called": tool_called,
            "all": order,
        }
        return _SplitBundle(
            split=split,
            items=items,
            order=order,
            collab=collab,
            eval_grpo354=eval_grpo354,
            p1_summary=p1_summary,
            summary=summary,
            curated=curated,
        )

    def _require_split(self, split: str) -> _SplitBundle:
        bundle = self._splits.get(split)
        if bundle is None:
            raise KeyError(f"Unknown or unavailable split: {split}")
        return bundle

    def _require_item(self, split: str, item_id: str) -> tuple[_SplitBundle, dict[str, Any]]:
        bundle = self._require_split(split)
        row = bundle.items.get(item_id)
        if row is None:
            raise KeyError(f"Unknown item {item_id!r} in split {split!r}")
        return bundle, row

    def _open_image(self, row: dict[str, Any]) -> Image.Image:
        img_path = (self.data_dir / str(row["images"][0])).resolve(strict=True)
        with Image.open(img_path) as img:
            return img.convert("RGB")

    def overview(self) -> dict[str, Any]:
        splits_info: dict[str, Any] = {}
        for split, bundle in self._splits.items():
            default_id = FLAGSHIP_IDS.get(split)
            if not default_id or default_id not in bundle.items:
                default_id = (
                    bundle.curated["visual_rescue_rl"][0]
                    if bundle.curated["visual_rescue_rl"]
                    else bundle.order[0]
                )
            splits_info[split] = {
                "split": split,
                "label": "图表测试集" if "chart" in split else "表格测试集",
                "total": len(bundle.order),
                "default_id": default_id,
                "p1_summary": bundle.p1_summary,
                "summary": bundle.summary,
                "filters": [
                    {
                        "key": key,
                        "label": _FILTER_LABELS[key],
                        "count": len(bundle.curated[key]),
                    }
                    for key in ("visual_rescue_rl", "rl_beats_base", "tool_called", "all")
                    if key != "rl_beats_base" or bundle.curated[key]
                ],
            }
        return {"splits": splits_info}

    def list_cases(
        self,
        split: str,
        filter_name: str = "visual_rescue_rl",
        query: str = "",
        offset: int = 0,
        limit: int = 60,
    ) -> dict[str, Any]:
        bundle = self._require_split(split)
        ids = bundle.curated.get(filter_name, bundle.order)
        needle = query.strip().casefold()
        matched: list[str] = []
        for item_id in ids:
            row = bundle.items[item_id]
            if needle:
                hay = " ".join(
                    (
                        item_id,
                        question_text(row),
                        str(row.get("solution") or ""),
                        str(row.get("source") or ""),
                    )
                ).casefold()
                if needle not in hay:
                    continue
            matched.append(item_id)

        safe_offset = max(0, offset)
        safe_limit = min(max(1, limit), 200)
        page_ids = matched[safe_offset : safe_offset + safe_limit]

        cases: list[dict[str, Any]] = []
        for item_id in page_ids:
            row = bundle.items[item_id]
            d = bundle.collab["direct"].get(item_id)
            rt = bundle.collab["rl_text"].get(item_id)
            r = bundle.collab["rl"].get(item_id)
            b = bundle.collab["base"].get(item_id)
            tool = r.get("tool") if r else None
            cases.append(
                {
                    "id": item_id,
                    "source": str(row.get("source") or ""),
                    "source_label": _SOURCE_LABELS.get(str(row.get("source") or ""), str(row.get("source") or "")),
                    "question": question_text(row),
                    "solution": str(row.get("solution") or ""),
                    "tool": tool,
                    "status": {
                        "direct": bool(d and d.get("correct")),
                        "rl_text": bool(rt and rt.get("correct")),
                        "rl": bool(r and r.get("correct")),
                        "base": bool(b and b.get("correct")),
                    },
                }
            )
        return {
            "split": split,
            "filter": filter_name,
            "total": len(matched),
            "offset": safe_offset,
            "limit": safe_limit,
            "cases": cases,
        }

    def get_case(self, split: str, item_id: str) -> dict[str, Any]:
        bundle, row = self._require_item(split, item_id)
        boxes = regions(row)
        with self._open_image(row) as img:
            width, height = img.size

        region_list = [
            {
                "id": key,
                "axis": key[0],
                "label": str(val[0]),
                "bbox": [round(float(c), 1) for c in val[1]],
            }
            for key, val in boxes.items()
        ]

        planners: dict[str, Any] = {}
        for pkey in ("rl", "base"):
            rec = bundle.collab[pkey].get(item_id)
            call = rec.get("tool") if rec else None
            mapped = (
                {kid: str(boxes[kid][0]) for kid in call["ids"] if kid in boxes}
                if isinstance(call, dict) and isinstance(call.get("ids"), list)
                else {}
            )
            planners[pkey] = {
                "name": "GRPO-50" if pkey == "rl" else "Base (v2.1)",
                "first": str(rec.get("first") or "") if rec else "",
                "tool": call,
                "mapped_labels": mapped,
                "seconds": round(float(rec.get("seconds") or 0.0), 3) if rec else 0.0,
                "reader_prompt_visual": reader_prompt(row, call, include_edit=True) if rec else "",
                "reader_prompt_text": reader_prompt(row, call, include_edit=False) if rec else "",
            }

        source = str(row.get("source") or "")
        return {
            "id": item_id,
            "split": split,
            "source": source,
            "source_label": _SOURCE_LABELS.get(source, source),
            "question": question_text(row),
            "solution": str(row.get("solution") or ""),
            "is_table": row.get("metadata", {}).get("type") == "table",
            "image_size": {"width": width, "height": height},
            "regions": region_list,
            "planners": planners,
            "readers": {
                "direct": _format_reader_entry(bundle.collab["direct"].get(item_id)),
                "rl_text": _format_reader_entry(bundle.collab["rl_text"].get(item_id)),
                "rl": _format_reader_entry(bundle.collab["rl"].get(item_id)),
                "base_text": _format_reader_entry(bundle.collab["base_text"].get(item_id)),
                "base": _format_reader_entry(bundle.collab["base"].get(item_id)),
            },
            "prompt_direct": reader_prompt(row, None),
            "eval_grpo354": _format_reader_entry(bundle.eval_grpo354.get(item_id)),
        }

    def render_original_png(self, split: str, item_id: str) -> bytes:
        _, row = self._require_item(split, item_id)
        return _png_bytes(self._open_image(row))

    def render_regions_png(self, split: str, item_id: str) -> bytes:
        _, row = self._require_item(split, item_id)
        boxes = regions(row)
        canvas = self._open_image(row).convert("RGBA")
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for key, (_, coords) in boxes.items():
            x1, y1, x2, y2 = (float(c) for c in coords)
            is_alt = key[0] in ("X", "C")
            stroke = (13, 148, 136, 220) if is_alt else (37, 99, 235, 220)
            fill = (13, 148, 136, 22) if is_alt else (37, 99, 235, 22)
            draw.rectangle((x1, y1, x2, y2), outline=stroke, fill=fill, width=2)
            tag_w = max(24, len(key) * 7 + 8)
            tx = max(0, min(canvas.width - tag_w, int(x1)))
            ty = max(0, min(canvas.height - 15, int(y1)))
            draw.rectangle((tx, ty, tx + tag_w, ty + 15), fill=stroke)
            draw.text((tx + 4, ty + 2), key, fill=(255, 255, 255, 255))
        merged = Image.alpha_composite(canvas, overlay).convert("RGB")
        return _png_bytes(merged)

    def render_edit_png(
        self,
        split: str,
        item_id: str,
        tool: str,
        ids: list[str],
    ) -> tuple[bytes, dict[str, Any]]:
        _, row = self._require_item(split, item_id)
        boxes = regions(row)
        raw = json.dumps({"tool": tool, "ids": ids}, ensure_ascii=False)
        valid_call = parse(raw, boxes)
        if valid_call is None:
            raise ValueError(_validate_edit_error(tool, ids, boxes))
        with self._open_image(row) as image:
            with apply_edit(image, boxes, valid_call) as edited:
                return _png_bytes(edited), valid_call

    def render_planner_edit_png(
        self,
        split: str,
        item_id: str,
        planner: str = "rl",
    ) -> tuple[bytes, dict[str, Any] | None]:
        if planner not in ("rl", "base"):
            raise ValueError(f"Unsupported planner: {planner}")
        bundle, row = self._require_item(split, item_id)
        rec = bundle.collab[planner].get(item_id)
        call = rec.get("tool") if rec else None
        if not call:
            return _png_bytes(self._open_image(row)), None
        boxes = regions(row)
        with self._open_image(row) as image:
            with apply_edit(image, boxes, call) as edited:
                return _png_bytes(edited), call

    def run_remote_live(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run live 4B planner -> local apply_edit -> 8B reader against an OpenAI-compatible API."""
        base_url = str(payload.get("base_url") or "").strip().rstrip("/")
        api_key = str(payload.get("api_key") or "").strip()
        planner_model = str(payload.get("planner_model") or "").strip()
        reader_model = str(payload.get("reader_model") or "").strip()
        if not (base_url.startswith(("http://", "https://")) and planner_model and reader_model):
            raise ValueError("请填写有效的 API Base URL（http/https）、规划模型名与读数模型名。")

        endpoint = (
            base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        )

        def call_vlm(model: str, text: str, images: list[Image.Image]) -> str:
            content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": _data_url(im)}} for im in images
            ]
            content.append({"type": "text", "text": text})
            body = json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0.0,
                    "max_tokens": 512,
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise ValueError(f"远端 API 返回 HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                raise ValueError(f"无法连接远端 API: {exc.reason}") from exc
            choices = data.get("choices") or []
            if not choices:
                raise ValueError("远端 API 返回为空（缺少 choices）。")
            return str(choices[0]["message"]["content"])

        split = str(payload.get("split") or "")
        item_id = str(payload.get("item_id") or "")
        custom_image = str(payload.get("custom_image_base64") or "").strip()
        custom_question = str(payload.get("question") or "").strip()

        if custom_image:
            if not custom_question:
                raise ValueError("使用自定义上传图片时请填写问题。")
            raw_b64 = custom_image.split(",", 1)[-1]
            with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as uploaded:
                image = uploaded.convert("RGB")
            direct_ans = call_vlm(reader_model, custom_question, [image])
            return {
                "mode": "custom_image",
                "note": "自定义图片不含外部标注区域框，已直接调用读数模型完成推理。",
                "planner_first": "",
                "tool": None,
                "edited_image_data_url": None,
                "direct": {"answer": extract_answer(direct_ans), "final": direct_ans},
                "visual": None,
            }

        _, row = self._require_item(split, item_id)
        boxes = regions(row)
        image = self._open_image(row)
        first_out = call_vlm(planner_model, prompt(row).removeprefix("<image>"), [image])
        call = parse(first_out, boxes)
        direct_out = call_vlm(reader_model, reader_prompt(row, None), [image])
        edited_url: str | None = None
        visual_out: str
        if call is not None:
            with apply_edit(image, boxes, call) as edited:
                edited_url = _data_url(edited)
                visual_out = call_vlm(
                    reader_model, reader_prompt(row, call, include_edit=True), [image, edited]
                )
        else:
            visual_out = direct_out

        gold = row["solution"]
        return {
            "mode": "dataset_item",
            "id": item_id,
            "solution": str(gold),
            "planner_first": first_out,
            "tool": call,
            "edited_image_data_url": edited_url,
            "direct": {
                "answer": extract_answer(direct_out),
                "final": direct_out,
                "correct": bool(reward(direct_out, gold)),
            },
            "visual": {
                "answer": extract_answer(visual_out),
                "final": visual_out,
                "correct": bool(reward(visual_out, gold)),
            },
        }
