"""Zero-dependency HTTP server for the RL-MTC 4B+8B collaborative visual tool demo."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image

from rlmtc.demo.store import DemoStore, default_collab_dir
from rlmtc.demo.warehouse_sim import WarehouseDemoStore
from rlmtc.warehouse.backends import BackendConfig, BackendMode, build_dual_clients
from rlmtc.warehouse.library import DEFAULT_LIBRARY_DIR
from rlmtc.warehouse.pipeline import DEFAULT_RUNS_DIR, AuditLedger, WarehouseAuditPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
_CASE_RE = re.compile(r"^/api/case/([^/]+)/([^/]+)$")
_IMAGE_RE = re.compile(r"^/api/image/([^/]+)/([^/]+)/(original|regions|edit)$")
_WH_CASE_RE = re.compile(r"^/api/warehouse/case/([^/]+)$")
_WH_EXPORT_RE = re.compile(r"^/api/warehouse/export/([^/]+)\.csv$")
_WH_IMAGE_RE = re.compile(r"^/api/warehouse/image/([^/]+)/([^/]+)$")
_WH_EVIDENCE_RE = re.compile(r"^/api/warehouse/evidence/([^/]+)/(outbound|received)$")
_WH_RUN_RE = re.compile(r"^/api/warehouse/runs/([^/]+)$")
_WH_RUN_CSV_RE = re.compile(r"^/api/warehouse/runs/([^/]+)/export\.csv$")
_WH_RUN_FILE_RE = re.compile(r"^/api/warehouse/runs/([^/]+)/file/(.+)$")
_MAX_BODY_BYTES = 24 * 1024 * 1024


def _decode_data_url_image(raw: str, label: str) -> Image.Image:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"缺少{label}图片。")
    b64 = cleaned.split(",", 1)[-1]
    try:
        data = base64.b64decode(b64)
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"无法解析{label}图片：{exc}") from exc


class DemoHandler(BaseHTTPRequestHandler):
    """Serve static frontend assets and JSON/PNG demo API endpoints."""

    server_version = "RLMTCDemo/2.0"

    def __init__(
        self,
        *args: Any,
        store: DemoStore,
        warehouse: WarehouseDemoStore,
        ledger: AuditLedger,
        **kwargs: Any,
    ) -> None:
        self.store = store
        self.warehouse = warehouse
        self.ledger = ledger
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(payload, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            index_path = STATIC_DIR / "index.html"
            if not index_path.is_file():
                self._send_json({"error": "Frontend index.html not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(index_path.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/warehouse/runs":
            self._send_json({"runs": self.ledger.list_runs()})
            return

        wh_run_csv = _WH_RUN_CSV_RE.match(path)
        if wh_run_csv:
            run_id = unquote(wh_run_csv.group(1))
            try:
                report = self.ledger.load_run(run_id)
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(["任务ID", "出库单号", "实收单号", "商品编码/规格", "品名", "出库合计", "实收合计", "差额", "状态"])
                o_no = (report.get("outbound_doc") or {}).get("transfer_order_no") or "-"
                r_no = (report.get("received_doc") or {}).get("transfer_order_no") or "-"
                for row in report.get("diff_rows") or []:
                    writer.writerow([
                        run_id,
                        o_no,
                        r_no,
                        row.get("key", ""),
                        row.get("item_name", ""),
                        row.get("outbound_total") if row.get("outbound_total") is not None else "-",
                        row.get("received_total") if row.get("received_total") is not None else "待确认",
                        row.get("difference") if row.get("difference") is not None else "-",
                        row.get("status", ""),
                    ])
                data = ("\ufeff" + buf.getvalue()).encode("utf-8")
                self._send_bytes(
                    data,
                    "text/csv; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="audit_{run_id}.csv"'
                    },
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        wh_run_file = _WH_RUN_FILE_RE.match(path)
        if wh_run_file:
            run_id, rel_path = (unquote(part) for part in wh_run_file.groups())
            try:
                data, ctype = self.ledger.read_artifact(run_id, rel_path)
                self._send_bytes(data, ctype)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        wh_run = _WH_RUN_RE.match(path)
        if wh_run:
            run_id = unquote(wh_run.group(1))
            try:
                self._send_json(self.ledger.load_run(run_id))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        if path == "/api/warehouse/cases":
            self._send_json(self.warehouse.list_cases())
            return

        wh_case = _WH_CASE_RE.match(path)
        if wh_case:
            case_id = unquote(wh_case.group(1))
            try:
                self._send_json(self.warehouse.get_case(case_id))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        wh_export = _WH_EXPORT_RE.match(path)
        if wh_export:
            case_id = unquote(wh_export.group(1))
            try:
                data = self.warehouse.export_csv(case_id)
                self._send_bytes(
                    data,
                    "text/csv; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="warehouse_diff_{case_id}.csv"'
                    },
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        wh_img = _WH_IMAGE_RE.match(path)
        if wh_img:
            case_id, side = (unquote(part) for part in wh_img.groups())
            annotated = qs.get("annotated", ["0"])[0] in ("1", "true", "yes")
            sku = qs.get("sku", [""])[0].strip() or None
            download = qs.get("download", ["0"])[0] in ("1", "true", "yes")
            try:
                png = self.warehouse.render_document_png(case_id, side, sku=sku, annotated=annotated)
                headers = (
                    {"Content-Disposition": f'attachment; filename="warehouse_{case_id}_{side}.png"'}
                    if download
                    else None
                )
                self._send_bytes(png, "image/png", extra_headers=headers)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        wh_ev = _WH_EVIDENCE_RE.match(path)
        if wh_ev:
            case_id, side = (unquote(part) for part in wh_ev.groups())
            target = qs.get("target", [""])[0].strip() or None
            has_custom = ("tool" in qs) or ("ids" in qs)
            tool = qs.get("tool", [""])[0].strip() if has_custom else None
            raw_ids = qs.get("ids", [""])[0].strip() if has_custom else None
            ids = (
                [tok.strip() for tok in raw_ids.split(",") if tok.strip()]
                if raw_ids is not None
                else None
            )
            try:
                png, meta = self.warehouse.render_evidence_png(
                    case_id, side, target=target, tool=tool, ids=ids
                )
                headers = {"X-RLMTC-Evidence": json.dumps(meta, ensure_ascii=True)}
                self._send_bytes(png, "image/png", extra_headers=headers)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": f"crop_evidence() 协议拦截：{exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/overview":
            self._send_json(self.store.overview())
            return

        if path == "/api/cases":
            split = qs.get("split", ["chart_test"])[0]
            filter_name = qs.get("filter", ["visual_rescue_rl"])[0]
            query = qs.get("q", [""])[0]
            try:
                offset = int(qs.get("offset", ["0"])[0])
                limit = int(qs.get("limit", ["60"])[0])
                self._send_json(self.store.list_cases(split, filter_name, query, offset, limit))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        case_match = _CASE_RE.match(path)
        if case_match:
            split, item_id = (unquote(part) for part in case_match.groups())
            try:
                self._send_json(self.store.get_case(split, item_id))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return

        img_match = _IMAGE_RE.match(path)
        if img_match:
            split, item_id, kind = (unquote(part) for part in img_match.groups())
            try:
                if kind == "original":
                    png = self.store.render_original_png(split, item_id)
                    self._send_bytes(png, "image/png")
                elif kind == "regions":
                    png = self.store.render_regions_png(split, item_id)
                    self._send_bytes(png, "image/png")
                else:
                    tool = qs.get("tool", [""])[0].strip()
                    raw_ids = qs.get("ids", [""])[0].strip()
                    if tool or raw_ids:
                        ids = [tok.strip() for tok in raw_ids.split(",") if tok.strip()]
                        png, call = self.store.render_edit_png(split, item_id, tool, ids)
                    else:
                        planner = qs.get("planner", ["rl"])[0].strip()
                        png, call = self.store.render_planner_edit_png(split, item_id, planner)
                    headers = {"X-RLMTC-Tool": json.dumps(call, ensure_ascii=True)}
                    self._send_bytes(png, "image/png", extra_headers=headers)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def _handle_warehouse_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_backend = payload.get("backend")
        backend_raw: dict[str, Any] = raw_backend if isinstance(raw_backend, dict) else {}
        mode_raw = str(backend_raw.get("mode") or "openai").strip()
        if mode_raw not in ("openai", "local_hf", "mock"):
            raise ValueError(f"不支持的模型后端模式: {mode_raw!r}")
        mode: BackendMode = mode_raw  # type: ignore[assignment]

        cfg = BackendConfig.from_env(mode=mode)
        if backend_raw.get("planner_url"):
            cfg.planner_url = str(backend_raw["planner_url"]).strip()
        if backend_raw.get("reader_url"):
            cfg.reader_url = str(backend_raw["reader_url"]).strip()
        if backend_raw.get("api_key"):
            shared = str(backend_raw["api_key"]).strip()
            cfg.planner_api_key = shared
            cfg.reader_api_key = shared
        if backend_raw.get("planner_api_key"):
            cfg.planner_api_key = str(backend_raw["planner_api_key"]).strip()
        if backend_raw.get("reader_api_key"):
            cfg.reader_api_key = str(backend_raw["reader_api_key"]).strip()
        if backend_raw.get("planner_model"):
            cfg.planner_model = str(backend_raw["planner_model"]).strip()
        if backend_raw.get("reader_model"):
            cfg.reader_model = str(backend_raw["reader_model"]).strip()
        if backend_raw.get("base_4b"):
            cfg.base_4b = str(backend_raw["base_4b"]).strip()
        if backend_raw.get("base_8b"):
            cfg.base_8b = str(backend_raw["base_8b"]).strip()
        if "planner_adapter" in backend_raw:
            cfg.planner_adapter = str(backend_raw.get("planner_adapter") or "").strip() or None

        preset_id = str(payload.get("preset_case_id") or "").strip()
        library_id = str(payload.get("library_case_id") or "").strip()
        candidates: dict[str, dict[str, Any]] | None = None
        mock_planner: dict[str, Any] | None = None
        mock_reader: dict[str, Any] | None = None
        if preset_id:
            outbound_img, received_img, preset_cands, mock_planner, mock_reader = (
                self.warehouse.get_preset_inputs(preset_id)
            )
            candidates = preset_cands
            run_name = preset_id.lower()
            title = str(payload.get("title") or "").strip() or f"实测核单 · {preset_id}"
        elif library_id:
            outbound_img, received_img, lib_cands, lib_meta = (
                self.warehouse.get_library_run_inputs(library_id)
            )
            candidates = lib_cands
            run_name = library_id.lower()
            title = str(payload.get("title") or "").strip() or f"{lib_meta.get('order_no', library_id)} · 核验"
        else:
            outbound_img = _decode_data_url_image(
                str(payload.get("outbound_image") or ""), "出库单"
            )
            received_img = _decode_data_url_image(
                str(payload.get("received_image") or ""), "实收明细"
            )
            raw_cands = payload.get("candidates")
            if isinstance(raw_cands, str) and raw_cands.strip():
                parsed_cands = json.loads(raw_cands)
                if not isinstance(parsed_cands, dict):
                    raise ValueError("可信区域标注 JSON 必须是对象（dict）。")
                candidates = parsed_cands
            elif isinstance(raw_cands, dict):
                candidates = raw_cands
            run_name = "upload"
            title = str(payload.get("title") or "").strip() or "上传双单核验任务"

        planner_client, reader_client = build_dual_clients(
            cfg,
            mock_planner_responses=mock_planner,
            mock_reader_responses=mock_reader,
        )
        pipe = WarehouseAuditPipeline(
            planner_client,
            reader_client,
            runs_dir=self.ledger.runs_dir,
        )
        return pipe.run(
            outbound_img,
            received_img,
            candidates=candidates,
            run_name=run_name,
            title=title,
            metadata={"preset_case_id": preset_id or None, "library_case_id": library_id or None, "backend_mode": mode},
        )

    def _parse_regions_field(self, raw_regions: Any) -> dict[str, Any] | None:
        if raw_regions is None or raw_regions == "":
            return None
        if isinstance(raw_regions, dict):
            return raw_regions
        if isinstance(raw_regions, str):
            text = raw_regions.strip()
            if not text:
                return None
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("可信区域标注 JSON 必须是对象（dict）。")
            return parsed
        raise ValueError("可信区域标注 JSON 格式无效。")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > _MAX_BODY_BYTES:
            raise ValueError("Request body empty or too large")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in (
            "/api/live",
            "/api/warehouse/reconcile",
            "/api/warehouse/reread",
            "/api/warehouse/run",
            "/api/warehouse/cases",
        ):
            self._send_json({"error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)
            return
        try:
            payload = self._read_json_body()
            if parsed.path == "/api/warehouse/cases":
                out_img = _decode_data_url_image(str(payload.get("outbound_image") or ""), "出库单")
                rec_img = _decode_data_url_image(str(payload.get("received_image") or ""), "实收单")
                regions = self._parse_regions_field(payload.get("regions"))
                created = self.warehouse.create_custom_case(
                    order_no=str(payload.get("order_no") or ""),
                    warehouse_to=str(payload.get("warehouse_to") or ""),
                    outbound_img=out_img,
                    received_img=rec_img,
                    warehouse_from=str(payload.get("warehouse_from") or "华东智慧总仓"),
                    doc_date=str(payload.get("doc_date") or "").strip() or None,
                    regions=regions,
                )
                self._send_json(created, HTTPStatus.CREATED)
            elif parsed.path == "/api/warehouse/run":
                self._send_json(self._handle_warehouse_run(payload))
            elif parsed.path == "/api/warehouse/reread":
                self._send_json(self.warehouse.reread_item(payload))
            elif parsed.path == "/api/warehouse/reconcile":
                self._send_json(self.warehouse.run_reconcile(payload))
            else:
                self._send_json(self.store.run_remote_live(payload))
        except KeyError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_GATEWAY)

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        wh_case = _WH_CASE_RE.match(parsed.path)
        if not wh_case:
            self._send_json({"error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)
            return
        case_id = unquote(wh_case.group(1))
        try:
            payload = self._read_json_body()
            out_img = (
                _decode_data_url_image(str(payload["outbound_image"]), "出库单")
                if str(payload.get("outbound_image") or "").strip()
                else None
            )
            rec_img = (
                _decode_data_url_image(str(payload["received_image"]), "实收单")
                if str(payload.get("received_image") or "").strip()
                else None
            )
            regions = self._parse_regions_field(payload.get("regions")) if "regions" in payload else None
            updated = self.warehouse.update_custom_case(
                case_id,
                order_no=str(payload["order_no"]) if "order_no" in payload else None,
                warehouse_to=str(payload["warehouse_to"]) if "warehouse_to" in payload else None,
                warehouse_from=str(payload["warehouse_from"]) if "warehouse_from" in payload else None,
                doc_date=str(payload["doc_date"]) if "doc_date" in payload else None,
                outbound_img=out_img,
                received_img=rec_img,
                regions=regions,
                clear_regions=bool(payload.get("clear_regions", False)),
            )
            self._send_json(updated)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/warehouse/runs":
            count = self.ledger.clear_runs()
            self._send_json({"deleted_count": count})
            return
        wh_run = _WH_RUN_RE.match(parsed.path)
        if wh_run:
            run_id = unquote(wh_run.group(1))
            try:
                self.ledger.delete_run(run_id)
                self._send_json({"deleted": run_id})
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        wh_case = _WH_CASE_RE.match(parsed.path)
        if wh_case:
            case_id = unquote(wh_case.group(1))
            try:
                deleted = self.warehouse.delete_custom_case(case_id)
                self._send_json({"deleted": deleted})
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json({"error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    data_dir: Path = Path("data/vtool"),
    collab_dir: Path | None = None,
    eval_dir: Path = Path("outputs/eval"),
    runs_dir: Path = DEFAULT_RUNS_DIR,
    library_dir: Path = DEFAULT_LIBRARY_DIR,
) -> ThreadingHTTPServer:
    store = DemoStore(data_dir=data_dir, collab_dir=collab_dir, eval_dir=eval_dir)
    warehouse = WarehouseDemoStore(library_dir=library_dir)
    ledger = AuditLedger(runs_dir=runs_dir)
    handler = partial(DemoHandler, store=store, warehouse=warehouse, ledger=ledger)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the RL-MTC dual-model warehouse auditing system")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/vtool"))
    parser.add_argument("--collab-dir", type=Path, default=default_collab_dir())
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--library-dir", type=Path, default=DEFAULT_LIBRARY_DIR)
    args = parser.parse_args()

    httpd = create_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        collab_dir=args.collab_dir,
        eval_dir=args.eval_dir,
        runs_dir=args.runs_dir,
        library_dir=args.library_dir,
    )
    print(f"[DEMO ] RL-MTC 仓配双智能体核单平台已启动: http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[DEMO ] 已停止服务", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
