"""Complete 5-stage dual-model warehouse dual-document auditing engine, ledger, and CLI."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import uuid
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image

from rlmtc.warehouse.backends import BackendConfig, BackendMode, VisionClient, build_dual_clients
from rlmtc.warehouse.checks import (
    PROMPTS,
    TOOLS,
    blind_prompt,
    crop_evidence,
    reconcile,
    totals,
)

DEFAULT_RUNS_DIR = Path("outputs/warehouse_runs")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw: str | None) -> dict[str, Any] | None:
    """Strictly extract the first valid JSON object from model output without eval/exec."""
    text = (raw or "").strip()
    if not text:
        return None
    candidates: list[str] = [text]
    fenced = _FENCE_RE.findall(text)
    candidates.extend(fenced)
    # Fallback: slice from first '{' to last '}'
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for item in candidates:
        try:
            obj = json.loads(item)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _is_valid_tool_call(obj: dict[str, Any] | None) -> bool:
    if not isinstance(obj, dict):
        return False
    if set(obj) != {"tool", "ids"}:
        return False
    tool = obj.get("tool")
    ids = obj.get("ids")
    return isinstance(tool, str) and tool in TOOLS and isinstance(ids, list) and bool(ids)


def _normalize_order_no(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() == "null":
        return None
    return cleaned


def _count_rows_by_key(doc: dict[str, Any]) -> dict[tuple[str, Any], int]:
    counts: dict[tuple[str, Any], int] = {}
    for item in doc.get("items", []):
        key = (item["sku_code"], item.get("spec"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _build_diff_and_anomalies(
    outbound_doc: dict[str, Any],
    received_doc: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Run deterministic Stage 2 rule checks and return (diff_rows, anomalies, fatal_error)."""
    try:
        out_totals = totals(outbound_doc)
        rec_totals = totals(received_doc)
    except ValueError as exc:
        return [], [], f"规则引擎校验异常（必须转人工复核）：{exc}"

    anomalies: list[dict[str, Any]] = []
    out_no = _normalize_order_no(outbound_doc.get("transfer_order_no"))
    rec_no = _normalize_order_no(received_doc.get("transfer_order_no"))
    if (
        out_no is None
        or rec_no is None
        or outbound_doc.get("doc_issue")
        or received_doc.get("doc_issue")
        or out_no != rec_no
    ):
        anomalies.append(
            {
                "target": "transfer_order_no",
                "anomaly": "单号冲突",
                "order_number": True,
                "default_tool": "crop_order_no",
                "summary": f"调拨单号不一致或缺失：出库={out_no!r} vs 实收={rec_no!r}",
            }
        )

    names: dict[tuple[str, Any], str] = {}
    for item in [*outbound_doc.get("items", []), *received_doc.get("items", [])]:
        names.setdefault((item["sku_code"], item.get("spec")), str(item.get("item_name") or ""))

    out_counts = _count_rows_by_key(outbound_doc)
    rec_counts = _count_rows_by_key(received_doc)
    keys = list(dict.fromkeys([*out_totals.keys(), *rec_totals.keys()]))
    diff_rows: list[dict[str, Any]] = []
    for sku, spec in keys:
        ov: Decimal | None = out_totals.get((sku, spec), Decimal(0)) if (sku, spec) in out_totals else Decimal(0)
        rv: Decimal | None = rec_totals.get((sku, spec), Decimal(0)) if (sku, spec) in rec_totals else Decimal(0)
        # Preserve None if key explicitly exists with None total
        if (sku, spec) in out_totals and out_totals[(sku, spec)] is None:
            ov = None
        if (sku, spec) in rec_totals and rec_totals[(sku, spec)] is None:
            rv = None

        target = f"{sku}/{spec}" if spec else str(sku)
        diff = None if (ov is None or rv is None) else str(rv - ov)
        is_multi = out_counts.get((sku, spec), 0) > 1 or rec_counts.get((sku, spec), 0) > 1

        status = "一致"
        anomaly_info: dict[str, Any] | None = None
        if ov is None or rv is None:
            status = "缺值/遮挡"
            anomaly_info = {
                "target": target,
                "anomaly": "缺值遮挡",
                "order_number": False,
                "default_tool": "crop_sku_rows",
                "summary": f"{target} 存在模糊/空白/遮挡导致数量无法确认（出库={ov}, 实收={rv}）",
            }
        elif ov != rv:
            status = "数量差异"
            anomaly_info = {
                "target": target,
                "anomaly": "数量差异",
                "order_number": False,
                "default_tool": "zoom_qty_cell",
                "summary": f"{target} 出库合计={ov}, 实收合计={rv}, 差额={diff}",
            }
        elif is_multi:
            status = "同 SKU 多行"
            anomaly_info = {
                "target": target,
                "anomaly": "同 SKU 分行",
                "order_number": False,
                "default_tool": "collect_multi_rows",
                "summary": (
                    f"{target} 出库 {out_counts.get((sku, spec), 0)} 行 / 实收 "
                    f"{rec_counts.get((sku, spec), 0)} 行，汇总均为 {ov}，触发多行防漏算复核"
                ),
            }

        if anomaly_info is not None:
            anomalies.append(anomaly_info)

        diff_rows.append(
            {
                "key": target,
                "sku_code": sku,
                "item_name": names.get((sku, spec), ""),
                "spec": spec,
                "outbound_total": None if ov is None else str(ov),
                "received_total": None if rv is None else str(rv),
                "difference": diff,
                "status": status,
                "is_target": anomaly_info is not None,
            }
        )
    return diff_rows, anomalies, None


def _aggregate_verdict(findings: list[dict[str, Any]]) -> str:
    if not findings:
        return "consistent"
    verdicts = {f["verdict"]["verdict"] for f in findings}
    if "manual_review" in verdicts:
        return "manual_review"
    if "mismatch" in verdicts:
        return "mismatch"
    return "consistent"


def _make_ticket(run_id: str, verdict: str, findings: list[dict[str, Any]]) -> str:
    if verdict == "consistent":
        return f"核单通过 [{run_id}]：全单单号与商品明细核对一致，自动放行结算。"
    if verdict == "mismatch":
        targets = ", ".join(
            f["target"] for f in findings if f["verdict"]["verdict"] == "mismatch"
        )
        return f"差异拦截 [{run_id}]：检测到明确不符项（{targets}），冻结结算并生成差异工单。"
    targets = ", ".join(
        f["target"] for f in findings if f["verdict"]["verdict"] == "manual_review"
    )
    return f"转人工复核 [{run_id}]：存在遮挡、解析异常或双盲分歧（{targets}），已强制挂起。"


class AuditLedger:
    """Persistent filesystem ledger for completed warehouse dual-document audit runs."""

    def __init__(self, runs_dir: Path = DEFAULT_RUNS_DIR) -> None:
        self.runs_dir = Path(runs_dir)

    def _safe_run_dir(self, run_id: str) -> Path:
        if not _RUN_ID_RE.match(run_id):
            raise KeyError(f"Invalid run_id: {run_id!r}")
        root = self.runs_dir.resolve()
        candidate = (root / run_id).resolve()
        if candidate.parent != root or not candidate.is_dir():
            raise KeyError(f"Unknown audit run: {run_id!r}")
        return candidate

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.runs_dir.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for child in sorted(self.runs_dir.iterdir(), reverse=True):
            report_path = child / "report.json"
            if not child.is_dir() or not report_path.is_file():
                continue
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            entries.append(
                {
                    "run_id": report.get("run_id", child.name),
                    "created_at": report.get("created_at", ""),
                    "title": report.get("title", child.name),
                    "verdict": report.get("overall_verdict", "manual_review"),
                    "backend": report.get("backends", {}),
                    "anomaly_count": len(report.get("findings", [])),
                    "outbound_no": (report.get("outbound_doc") or {}).get("transfer_order_no"),
                    "received_no": (report.get("received_doc") or {}).get("transfer_order_no"),
                    "total_seconds": report.get("timings", {}).get("total_seconds", 0.0),
                }
            )
        return entries

    def load_run(self, run_id: str) -> dict[str, Any]:
        run_dir = self._safe_run_dir(run_id)
        report_path = run_dir / "report.json"
        if not report_path.is_file():
            raise KeyError(f"Report missing for run: {run_id!r}")
        return json.loads(report_path.read_text(encoding="utf-8"))

    def read_artifact(self, run_id: str, rel_path: str) -> tuple[bytes, str]:
        run_dir = self._safe_run_dir(run_id)
        target = (run_dir / rel_path).resolve()
        if run_dir not in target.parents or not target.is_file():
            raise KeyError(f"Artifact not found: {rel_path!r}")
        suffix = target.suffix.lower()
        ctype = (
            "image/png"
            if suffix == ".png"
            else ("application/json; charset=utf-8" if suffix == ".json" else "application/octet-stream")
        )
        return target.read_bytes(), ctype

    def delete_run(self, run_id: str) -> None:
        """Delete a single persisted audit run directory safely."""
        run_dir = self._safe_run_dir(run_id)
        if not run_dir.is_dir() or not (run_dir / "report.json").is_file():
            raise KeyError(f"Audit run not found: {run_id!r}")
        shutil.rmtree(run_dir)

    def clear_runs(self) -> int:
        """Delete all valid persisted audit run directories and return deleted count."""
        if not self.runs_dir.is_dir():
            return 0
        count = 0
        for child in list(self.runs_dir.iterdir()):
            if not child.is_dir() or not (child / "report.json").is_file():
                continue
            try:
                safe = self._safe_run_dir(child.name)
            except KeyError:
                continue
            shutil.rmtree(safe)
            count += 1
        return count


class WarehouseAuditPipeline:
    """End-to-end 5-stage dual-model warehouse auditing pipeline with ledger persistence."""

    def __init__(
        self,
        planner_client: VisionClient,
        reader_client: VisionClient,
        *,
        runs_dir: Path = DEFAULT_RUNS_DIR,
    ) -> None:
        self.planner = planner_client
        self.reader = reader_client
        self.runs_dir = Path(runs_dir)

    def run(
        self,
        outbound_img: Image.Image,
        received_img: Image.Image,
        *,
        candidates: dict[str, dict[str, Any]] | None = None,
        run_name: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (run_name or "").strip()).strip("-")
        run_id = f"{stamp}-{slug}" if slug else f"{stamp}-{uuid.uuid4().hex[:6]}"
        run_dir = self.runs_dir / run_id
        ev_dir = run_dir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)

        out_rgb = outbound_img.convert("RGB")
        rec_rgb = received_img.convert("RGB")
        out_rgb.save(run_dir / "outbound.png", format="PNG")
        rec_rgb.save(run_dir / "received.png", format="PNG")

        cand_map = candidates or {}
        timings: dict[str, float] = {}

        # ---------------- Stage 1: 8B Extract ----------------
        s1_start = time.perf_counter()
        raw_out = self.reader.generate(PROMPTS["extract"], [out_rgb])
        raw_rec = self.reader.generate(PROMPTS["extract"], [rec_rgb])
        timings["stage1_extract_s"] = round(time.perf_counter() - s1_start, 3)

        out_doc = extract_json_object(raw_out)
        rec_doc = extract_json_object(raw_rec)

        findings: list[dict[str, Any]] = []
        diff_rows: list[dict[str, Any]] = []
        fatal_error: str | None = None

        if (
            out_doc is None
            or rec_doc is None
            or not isinstance(out_doc.get("items"), list)
            or not isinstance(rec_doc.get("items"), list)
        ):
            fatal_error = "阶段 1 失败：8B 初读提取 JSON 格式无效或缺少 items 字段，整单转人工复核。"
            findings.append(
                {
                    "target": "document",
                    "anomaly": "初读解析异常",
                    "order_number": False,
                    "summary": fatal_error,
                    "evidence_mode": "none",
                    "planner_raw": "",
                    "planner_call": None,
                    "guard_error": None,
                    "evidence_files": {},
                    "preliminary": None,
                    "blind_prompt": "",
                    "audit_raw": "",
                    "audit": None,
                    "verdict": {"verdict": "manual_review", "difference": None},
                }
            )
        else:
            # ---------------- Stage 2: Deterministic Rule Engine ----------------
            s2_start = time.perf_counter()
            diff_rows, anomalies, rule_err = _build_diff_and_anomalies(out_doc, rec_doc)
            timings["stage2_rules_s"] = round(time.perf_counter() - s2_start, 4)

            if rule_err is not None:
                fatal_error = rule_err
                findings.append(
                    {
                        "target": "document",
                        "anomaly": "规则校验异常",
                        "order_number": False,
                        "summary": rule_err,
                        "evidence_mode": "none",
                        "planner_raw": "",
                        "planner_call": None,
                        "guard_error": None,
                        "evidence_files": {},
                        "preliminary": None,
                        "blind_prompt": "",
                        "audit_raw": "",
                        "audit": None,
                        "verdict": {"verdict": "manual_review", "difference": None},
                    }
                )
            elif anomalies:
                # Release 8B GPU memory before loading 4B on single-GPU local_hf mode.
                self.reader.unload()

                # ---------------- Stage 3: 4B Visual Tool Planning & Evidence Review ----------------
                s3_start = time.perf_counter()
                staged: list[dict[str, Any]] = []
                for idx, item in enumerate(anomalies, start=1):
                    target = item["target"]
                    anomaly = item["anomaly"]
                    regions_ui = {
                        k: {"label": v.get("label", k), "tool": v.get("tool"), "target": v.get("target")}
                        for k, v in cand_map.items()
                        if v.get("target") == target
                    }
                    plan_prompt = (
                        PROMPTS["plan"]
                        .replace("{anomaly_type}", anomaly)
                        .replace("{target_sku_or_field}", target)
                        .replace("{rule_engine_summary}", item["summary"])
                        .replace("{regions_json}", json.dumps(regions_ui, ensure_ascii=False))
                    )
                    plan_raw = self.planner.generate(plan_prompt, [out_rgb, rec_rgb])
                    plan_obj = extract_json_object(plan_raw)

                    call: dict[str, Any] | None = None
                    ev_files: dict[str, str] = {}
                    ev_imgs: tuple[Image.Image, Image.Image] | None = None
                    guard_err: str | None = None
                    evidence_mode = "full_image"
                    preliminary: dict[str, Any] | None = None

                    if _is_valid_tool_call(plan_obj) and plan_obj is not None:
                        call = {"tool": plan_obj["tool"], "ids": plan_obj["ids"]}
                        if cand_map:
                            try:
                                pair = crop_evidence(out_rgb, rec_rgb, target, call, cand_map)
                                out_name = f"{idx}_{call['tool']}_outbound.png"
                                rec_name = f"{idx}_{call['tool']}_received.png"
                                pair["outbound"].save(ev_dir / out_name, format="PNG")
                                pair["received"].save(ev_dir / rec_name, format="PNG")
                                ev_files = {
                                    "outbound": f"evidence/{out_name}",
                                    "received": f"evidence/{rec_name}",
                                    "outbound_size": f"{pair['outbound'].width}x{pair['outbound'].height}",
                                    "received_size": f"{pair['received'].width}x{pair['received'].height}",
                                }
                                ev_imgs = (pair["outbound"], pair["received"])
                                evidence_mode = "cropped_evidence"
                                review_prompt = (
                                    PROMPTS["review"]
                                    .replace("{tool}", call["tool"])
                                    .replace("{target_sku_or_field}", target)
                                )
                                review_raw = self.planner.generate(review_prompt, [pair["outbound"], pair["received"]])
                                preliminary = extract_json_object(review_raw)
                                plan_raw = f"[PLAN]\n{plan_raw}\n\n[REVIEW]\n{review_raw}"
                            except ValueError as exc:
                                guard_err = f"crop_evidence() 协议拦截：{exc}"
                                evidence_mode = "guard_rejected"
                        else:
                            evidence_mode = "no_trusted_regions"
                    else:
                        preliminary = plan_obj

                    staged.append(
                        {
                            "item": item,
                            "plan_prompt": plan_prompt,
                            "planner_raw": plan_raw,
                            "planner_call": call,
                            "guard_error": guard_err,
                            "evidence_mode": evidence_mode,
                            "evidence_files": ev_files,
                            "ev_imgs": ev_imgs,
                            "preliminary": preliminary,
                        }
                    )
                timings["stage3_plan_crop_s"] = round(time.perf_counter() - s3_start, 3)

                # Release 4B before reloading 8B for blind audit (single-GPU safe).
                self.planner.unload()

                # ---------------- Stage 4 & 5: 8B Blind Audit & Reconcile ----------------
                s4_start = time.perf_counter()
                for entry in staged:
                    item = entry["item"]
                    target = item["target"]
                    anomaly = item["anomaly"]
                    call = entry["planner_call"]
                    tool_for_prompt = call["tool"] if call is not None else item["default_tool"]

                    if entry["guard_error"] is not None:
                        findings.append(
                            {
                                "target": target,
                                "anomaly": anomaly,
                                "order_number": item["order_number"],
                                "summary": item["summary"],
                                "evidence_mode": entry["evidence_mode"],
                                "plan_prompt": entry["plan_prompt"],
                                "planner_raw": entry["planner_raw"],
                                "planner_call": call,
                                "guard_error": entry["guard_error"],
                                "evidence_files": {},
                                "preliminary": entry["preliminary"],
                                "blind_prompt": "",
                                "audit_raw": "",
                                "audit": None,
                                "verdict": {"verdict": "manual_review", "difference": None},
                            }
                        )
                        continue

                    b_prompt = blind_prompt(target, anomaly, tool_for_prompt)
                    verify_imgs = (
                        [out_rgb, rec_rgb, entry["ev_imgs"][0], entry["ev_imgs"][1]]
                        if entry["ev_imgs"] is not None
                        else [out_rgb, rec_rgb]
                    )
                    audit_raw = self.reader.generate(b_prompt, verify_imgs)
                    audit_obj = extract_json_object(audit_raw)

                    verdict = reconcile(
                        target,
                        entry["preliminary"] or {},
                        audit_obj or {},
                        order_number=bool(item["order_number"]),
                    )
                    findings.append(
                        {
                            "target": target,
                            "anomaly": anomaly,
                            "order_number": item["order_number"],
                            "summary": item["summary"],
                            "evidence_mode": entry["evidence_mode"],
                            "plan_prompt": entry["plan_prompt"],
                            "planner_raw": entry["planner_raw"],
                            "planner_call": call,
                            "guard_error": None,
                            "evidence_files": entry["evidence_files"],
                            "preliminary": entry["preliminary"],
                            "blind_prompt": b_prompt,
                            "audit_raw": audit_raw,
                            "audit": audit_obj,
                            "verdict": verdict,
                        }
                    )
                timings["stage4_5_audit_s"] = round(time.perf_counter() - s4_start, 3)

        self.reader.unload()
        self.planner.unload()

        overall = _aggregate_verdict(findings)
        timings["total_seconds"] = round(time.perf_counter() - t0, 3)

        report: dict[str, Any] = {
            "run_id": run_id,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "title": title or f"核单任务 {run_id}",
            "metadata": metadata or {},
            "backends": {
                "planner": self.planner.describe(),
                "reader": self.reader.describe(),
            },
            "extract_prompt": PROMPTS["extract"],
            "raw_extract": {"outbound": raw_out, "received": raw_rec},
            "outbound_doc": out_doc,
            "received_doc": rec_doc,
            "diff_rows": diff_rows,
            "fatal_error": fatal_error,
            "has_trusted_regions": bool(cand_map),
            "findings": findings,
            "overall_verdict": overall,
            "action_ticket": _make_ticket(run_id, overall, findings),
            "timings": timings,
            "artifacts": {"outbound": "outbound.png", "received": "received.png", "report": "report.json"},
        }
        (run_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-stage dual-model warehouse document auditing")
    parser.add_argument("--outbound", type=Path, required=True, help="Path to outbound slip image")
    parser.add_argument("--received", type=Path, required=True, help="Path to received slip image")
    parser.add_argument("--regions", type=Path, default=None, help="Optional trusted regions JSON")
    parser.add_argument("--backend", choices=("openai", "local_hf", "mock"), default="openai")
    parser.add_argument("--planner-url", default="")
    parser.add_argument("--reader-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--planner-model", default="")
    parser.add_argument("--reader-model", default="")
    parser.add_argument("--adapter", default="outputs/full/full-cot-v2.1/grpo/checkpoint-50")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--title", default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = BackendConfig.from_env(mode=args.backend)
    if args.planner_url:
        cfg.planner_url = args.planner_url
    if args.reader_url:
        cfg.reader_url = args.reader_url
    if args.api_key:
        cfg.planner_api_key = args.api_key
        cfg.reader_api_key = args.api_key
    if args.planner_model:
        cfg.planner_model = args.planner_model
    if args.reader_model:
        cfg.reader_model = args.reader_model
    if args.adapter:
        cfg.planner_adapter = args.adapter

    candidates: dict[str, dict[str, Any]] | None = None
    if args.regions is not None:
        candidates = json.loads(args.regions.read_text(encoding="utf-8"))

    planner_client, reader_client = build_dual_clients(cfg)
    pipe = WarehouseAuditPipeline(planner_client, reader_client, runs_dir=args.runs_dir)

    with Image.open(args.outbound) as ob, Image.open(args.received) as rc:
        report = pipe.run(ob, rc, candidates=candidates, title=args.title)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[AUDIT] {report['run_id']} | verdict={report['overall_verdict']} "
        f"| findings={len(report['findings'])} | {report['timings']['total_seconds']}s"
    )
    print(f"[TICKET] {report['action_ticket']}")


def run_mode_type_check(mode: BackendMode) -> BackendMode:
    return mode


if __name__ == "__main__":
    main()
