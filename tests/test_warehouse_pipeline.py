"""End-to-end tests for the 5-stage dual-model warehouse auditing system."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from rlmtc.demo.server import create_server
from rlmtc.warehouse.backends import BackendConfig, ScriptedMockClient, build_dual_clients
from rlmtc.warehouse.pipeline import AuditLedger, WarehouseAuditPipeline, extract_json_object


def _slip_pair() -> tuple[Image.Image, Image.Image, dict[str, dict]]:
    out = Image.new("RGB", (200, 120), "white")
    rec = Image.new("RGB", (200, 120), "white")
    cands = {
        "Q1": {
            "label": "SKU-1/M qty",
            "target": "SKU-1/M",
            "tool": "zoom_qty_cell",
            "outbound": [[0, 0, 50, 20], [0, 20, 50, 40]],
            "received": [[0, 0, 50, 20], [0, 20, 50, 40]],
        },
        "M1": {
            "label": "row group 1",
            "target": "SKU-2/L",
            "tool": "collect_multi_rows",
            "outbound": [[0, 0, 100, 20]],
            "received": [[0, 0, 100, 20]],
        },
        "M2": {
            "label": "row group 2",
            "target": "SKU-2/L",
            "tool": "collect_multi_rows",
            "outbound": [[0, 20, 100, 40]],
            "received": [[0, 20, 100, 40]],
        },
    }
    return out, rec, cands


class WarehousePipelineTests(unittest.TestCase):
    def test_extract_json_object(self) -> None:
        self.assertEqual(extract_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json_object('prefix {"ok": true} suffix'), {"ok": True})
        self.assertIsNone(extract_json_object("no json here"))

    def test_consistent_clean_order_skips_planning(self) -> None:
        out, rec, cands = _slip_pair()
        doc = {
            "doc_type": "outbound",
            "transfer_order_no": "001",
            "doc_issue": None,
            "items": [{"row_index": 1, "sku_code": "SKU-1", "spec": "M", "qty": 10}],
        }
        planner = ScriptedMockClient(role="4b")
        reader = ScriptedMockClient(role="8b", responses={"extract": [doc, {**doc, "doc_type": "received"}]})
        with tempfile.TemporaryDirectory() as tmp:
            report = WarehouseAuditPipeline(planner, reader, runs_dir=Path(tmp)).run(
                out, rec, candidates=cands, run_name="clean"
            )
            self.assertEqual(report["overall_verdict"], "consistent")
            self.assertEqual(report["findings"], [])
            self.assertEqual(planner.calls, [])
            ledger = AuditLedger(Path(tmp))
            self.assertEqual(len(ledger.list_runs()), 1)

    def test_quantity_mismatch_zoom_and_reconcile(self) -> None:
        out, rec, cands = _slip_pair()
        out_doc = {
            "doc_type": "outbound",
            "transfer_order_no": "002",
            "doc_issue": None,
            "items": [{"row_index": 1, "sku_code": "SKU-1", "spec": "M", "qty": 48}],
        }
        rec_doc = {
            "doc_type": "received",
            "transfer_order_no": "002",
            "doc_issue": None,
            "items": [{"row_index": 1, "sku_code": "SKU-1", "spec": "M", "qty": 42}],
        }
        planner = ScriptedMockClient(
            role="4b",
            responses={
                "plan": {"tool": "zoom_qty_cell", "ids": ["Q1"]},
                "review": {
                    "target": "SKU-1/M",
                    "outbound_value": 48,
                    "received_value": 42,
                    "status": "mismatch",
                },
            },
        )
        reader = ScriptedMockClient(
            role="8b",
            responses={
                "extract": [out_doc, rec_doc],
                "verify": {
                    "target": "SKU-1/M",
                    "outbound_rows": [48],
                    "received_rows": [42],
                    "outbound_total": 48,
                    "received_total": 42,
                    "verdict": "mismatch",
                },
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            report = WarehouseAuditPipeline(planner, reader, runs_dir=Path(tmp)).run(
                out, rec, candidates=cands, run_name="mismatch"
            )
            self.assertEqual(report["overall_verdict"], "mismatch")
            f = report["findings"][0]
            self.assertEqual(f["verdict"], {"verdict": "mismatch", "difference": "-6"})
            self.assertEqual(f["evidence_mode"], "cropped_evidence")
            self.assertNotIn("48", f["blind_prompt"])
            self.assertEqual(f["evidence_files"]["outbound_size"], "100x80")

    def test_guard_and_conflict_downgrade_to_manual_review(self) -> None:
        out, rec, cands = _slip_pair()
        doc_m = {
            "doc_type": "outbound",
            "transfer_order_no": "003",
            "doc_issue": None,
            "items": [
                {"row_index": 1, "sku_code": "SKU-2", "spec": "L", "qty": 5},
                {"row_index": 2, "sku_code": "SKU-2", "spec": "L", "qty": 5},
            ],
        }
        # Incomplete collect_multi_rows selection (only M1, missing M2) -> guard rejects
        planner_bad = ScriptedMockClient(
            role="4b",
            responses={"plan": {"tool": "collect_multi_rows", "ids": ["M1"]}},
        )
        reader_ok = ScriptedMockClient(role="8b", responses={"extract": [doc_m, doc_m]})
        with tempfile.TemporaryDirectory() as tmp:
            report = WarehouseAuditPipeline(planner_bad, reader_ok, runs_dir=Path(tmp)).run(
                out, rec, candidates=cands
            )
            self.assertEqual(report["overall_verdict"], "manual_review")
            self.assertIn("crop_evidence()", report["findings"][0]["guard_error"])

        # Malformed 8B extract JSON -> whole-order manual_review
        reader_bad = ScriptedMockClient(role="8b", responses={"extract": ["NOT JSON", "ALSO BAD"]})
        with tempfile.TemporaryDirectory() as tmp:
            report2 = WarehouseAuditPipeline(planner_bad, reader_bad, runs_dir=Path(tmp)).run(out, rec)
            self.assertEqual(report2["overall_verdict"], "manual_review")
            self.assertIsNotNone(report2["fatal_error"])

    def test_ledger_path_traversal_blocked_and_http_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            library_dir = root / "warehouse_lib"
            httpd = create_server(
                "127.0.0.1",
                0,
                data_dir=root / "empty_data",
                collab_dir=root / "empty_collab",
                eval_dir=root / "empty_eval",
                runs_dir=runs_dir,
                library_dir=library_dir,
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                req = urllib.request.Request(
                    base + "/api/warehouse/run",
                    data=json.dumps(
                        {"preset_case_id": "02", "backend": {"mode": "mock"}}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    report = json.loads(resp.read())
                self.assertEqual(report["overall_verdict"], "mismatch")
                run_id = report["run_id"]

                listed = json.loads(urllib.request.urlopen(base + "/api/warehouse/runs", timeout=5).read())
                self.assertEqual(listed["runs"][0]["run_id"], run_id)

                csv_bytes = urllib.request.urlopen(
                    base + f"/api/warehouse/runs/{run_id}/export.csv", timeout=5
                ).read()
                self.assertIn("SKU-1042-M", csv_bytes.decode("utf-8-sig"))

                ev_rel = report["findings"][0]["evidence_files"]["outbound"]
                png = urllib.request.urlopen(
                    base + f"/api/warehouse/runs/{run_id}/file/{ev_rel}", timeout=5
                ).read()
                self.assertTrue(png.startswith(b"\x89PNG"))

                # Path traversal must fail safely
                with self.assertRaises(KeyError):
                    AuditLedger(runs_dir).read_artifact(run_id, "../report.json")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(
                        base + f"/api/warehouse/runs/{run_id}/file/..%2F..%2Fetc%2Fpasswd", timeout=5
                    )
                self.assertEqual(ctx.exception.code, 404)

                # Ledger delete single run + clear all
                del_req = urllib.request.Request(base + f"/api/warehouse/runs/{run_id}", method="DELETE")
                with urllib.request.urlopen(del_req, timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read())["deleted"], run_id)
                listed_after = json.loads(urllib.request.urlopen(base + "/api/warehouse/runs", timeout=5).read())
                self.assertEqual(listed_after["runs"], [])

                # Create another run and clear all
                with urllib.request.urlopen(
                    urllib.request.Request(
                        base + "/api/warehouse/run",
                        data=json.dumps({"preset_case_id": "02", "backend": {"mode": "mock"}}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    ),
                    timeout=10,
                ):
                    pass
                with urllib.request.urlopen(
                    urllib.request.Request(base + "/api/warehouse/runs", method="DELETE"), timeout=5
                ) as resp:
                    self.assertEqual(json.loads(resp.read())["deleted_count"], 1)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2)

    def test_document_library_materialization_and_http_crud(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (320, 220), "white").save(buf, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library_dir = root / "warehouse_lib"
            httpd = create_server(
                "127.0.0.1",
                0,
                data_dir=root / "empty_data",
                collab_dir=root / "empty_collab",
                eval_dir=root / "empty_eval",
                runs_dir=root / "runs",
                library_dir=library_dir,
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Built-ins materialized on disk
                for i in range(1, 8):
                    d = library_dir / "builtin" / f"{i:02d}"
                    for fname in ("outbound.png", "received.png", "regions.json", "meta.json"):
                        self.assertTrue((d / fname).is_file(), f"Missing {d / fname}")

                # 2. Cannot delete built-in
                with self.assertRaises(urllib.error.HTTPError) as ctx_bi:
                    urllib.request.urlopen(
                        urllib.request.Request(base + "/api/warehouse/case/01", method="DELETE"), timeout=5
                    )
                self.assertEqual(ctx_bi.exception.code, 400)

                # 3. Create custom order via POST
                create_req = urllib.request.Request(
                    base + "/api/warehouse/cases",
                    data=json.dumps(
                        {
                            "order_no": "TR-TEST-101",
                            "warehouse_to": "上海虹桥分仓",
                            "outbound_image": data_url,
                            "received_image": data_url,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(create_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 201)
                    created = json.loads(resp.read())
                doc_id = created["id"]
                self.assertEqual(created["source"], "custom")
                self.assertEqual(created["outbound_size"], [320, 220])
                self.assertTrue((library_dir / "custom" / doc_id / "outbound.png").is_file())

                # 4. List & detail & image
                listed = json.loads(urllib.request.urlopen(base + "/api/warehouse/cases", timeout=5).read())
                self.assertEqual(listed["cases"][0]["id"], doc_id)
                detail = json.loads(urllib.request.urlopen(base + f"/api/warehouse/case/{doc_id}", timeout=5).read())
                self.assertEqual(detail["order_no_out"], "TR-TEST-101")
                img_bytes = urllib.request.urlopen(
                    base + f"/api/warehouse/image/{doc_id}/outbound", timeout=5
                ).read()
                self.assertTrue(img_bytes.startswith(b"\x89PNG"))

                # 5. Update custom order via PUT
                upd_req = urllib.request.Request(
                    base + f"/api/warehouse/case/{doc_id}",
                    data=json.dumps({"warehouse_to": "上海浦东分仓"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PUT",
                )
                with urllib.request.urlopen(upd_req, timeout=5) as resp:
                    updated = json.loads(resp.read())
                self.assertEqual(updated["warehouse_to"], "上海浦东分仓")

                # 6. Delete custom order via DELETE -> 404 on subsequent GET
                del_req = urllib.request.Request(base + f"/api/warehouse/case/{doc_id}", method="DELETE")
                with urllib.request.urlopen(del_req, timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read())["deleted"], doc_id)
                self.assertFalse((library_dir / "custom" / doc_id).exists())
                with self.assertRaises(urllib.error.HTTPError) as ctx_404:
                    urllib.request.urlopen(base + f"/api/warehouse/case/{doc_id}", timeout=5)
                self.assertEqual(ctx_404.exception.code, 404)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2)

    def test_build_dual_clients_validation(self) -> None:
        p, r = build_dual_clients(BackendConfig(mode="mock"))
        self.assertTrue(p.describe().startswith("mock:"))
        self.assertTrue(r.describe().startswith("mock:"))
        with self.assertRaises(ValueError):
            build_dual_clients(BackendConfig(mode="openai", planner_url="", reader_url=""))


if __name__ == "__main__":
    unittest.main()
