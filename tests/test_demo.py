from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from rlmtc.demo.server import create_server
from rlmtc.demo.store import DemoStore


def _make_fixture(root: Path) -> tuple[Path, Path, Path]:
    data_dir = root / "data"
    collab_dir = root / "collab"
    eval_dir = root / "eval"
    (data_dir / "images").mkdir(parents=True)
    (collab_dir / "chart_test").mkdir(parents=True)
    (eval_dir / "chart_test").mkdir(parents=True)

    img = Image.new("RGB", (200, 120), "white")
    img.save(data_dir / "images" / "c1.png")

    row = {
        "id": "chart_test-1",
        "source": "chartqa_h_bar",
        "figure_id": "fig1",
        "images": ["images/c1.png"],
        "messages": [{"role": "user", "content": "<image>Which bar is lower?"}],
        "solution": "1",
        "metadata": {
            "x_values": [],
            "y_values": ["A", "B"],
            "x_values_bbox": {"x1": [], "y1": [], "x2": [], "y2": []},
            "y_values_bbox": {
                "x1": [10, 10],
                "y1": [10, 60],
                "x2": [150, 150],
                "y2": [40, 90],
            },
            "figure_bbox": {"x1": 0, "y1": 0, "x2": 200, "y2": 120},
        },
    }
    (data_dir / "chart_test.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def write_jsonl(path: Path, recs: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    call = {"tool": "highlight", "ids": ["Y1"]}
    write_jsonl(
        collab_dir / "chart_test" / "direct.jsonl",
        [{"id": "chart_test-1", "final": "<answer>2</answer>", "correct": 0.0, "seconds": 0.5}],
    )
    write_jsonl(
        collab_dir / "chart_test" / "rl_text.jsonl",
        [{"id": "chart_test-1", "final": "<answer>3</answer>", "tool": call, "correct": 0.0, "seconds": 0.6}],
    )
    write_jsonl(
        collab_dir / "chart_test" / "rl.jsonl",
        [{"id": "chart_test-1", "first": json.dumps(call), "final": "<answer>1</answer>", "tool": call, "correct": 1.0, "seconds": 0.8}],
    )
    write_jsonl(
        collab_dir / "chart_test" / "base_text.jsonl",
        [{"id": "chart_test-1", "final": "<answer>2</answer>", "tool": call, "correct": 0.0, "seconds": 0.5}],
    )
    write_jsonl(
        collab_dir / "chart_test" / "base.jsonl",
        [{"id": "chart_test-1", "first": json.dumps(call), "final": "<answer>2</answer>", "tool": call, "correct": 0.0, "seconds": 0.7}],
    )
    (collab_dir / "chart_test" / "summary.json").write_text(
        json.dumps({"direct": {"accuracy": 0.0}, "rl": {"accuracy": 1.0}}),
        encoding="utf-8",
    )
    write_jsonl(
        eval_dir / "chart_test" / "grpo354.jsonl",
        [{"id": "chart_test-1", "final": "<answer>1</answer>", "correct": 1.0, "seconds": 0.4}],
    )
    return data_dir, collab_dir, eval_dir


class DemoTests(unittest.TestCase):
    def test_store_filters_and_live_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, collab_dir, eval_dir = _make_fixture(Path(tmp))
            store = DemoStore(data_dir, collab_dir, eval_dir, splits=("chart_test",))
            ov = store.overview()
            self.assertEqual(ov["splits"]["chart_test"]["total"], 1)
            self.assertEqual(ov["splits"]["chart_test"]["p1_summary"]["grpo354"]["accuracy"], 1.0)

            listed = store.list_cases("chart_test", "visual_rescue_rl")
            self.assertEqual(listed["total"], 1)
            self.assertEqual(listed["cases"][0]["id"], "chart_test-1")

            detail = store.get_case("chart_test", "chart_test-1")
            self.assertEqual(detail["solution"], "1")
            self.assertTrue(detail["readers"]["rl"]["correct"])
            self.assertFalse(detail["readers"]["rl_text"]["correct"])

            png, call = store.render_edit_png("chart_test", "chart_test-1", "box", ["Y1", "Y2"])
            self.assertTrue(png.startswith(b"\x89PNG"))
            self.assertEqual(call, {"tool": "box", "ids": ["Y1", "Y2"]})

            with self.assertRaises(ValueError):
                store.render_edit_png("chart_test", "chart_test-1", "keep", [])
            with self.assertRaises(ValueError):
                store.render_edit_png("chart_test", "chart_test-1", "highlight", ["BAD_ID"])

    def test_store_v2_without_base_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, collab_dir, eval_dir = _make_fixture(Path(tmp))
            (collab_dir / "chart_test" / "base.jsonl").unlink()
            (collab_dir / "chart_test" / "base_text.jsonl").unlink()
            store = DemoStore(data_dir, collab_dir, eval_dir, splits=("chart_test",))
            ov = store.overview()
            filter_keys = [f["key"] for f in ov["splits"]["chart_test"]["filters"]]
            self.assertNotIn("rl_beats_base", filter_keys)
            detail = store.get_case("chart_test", "chart_test-1")
            self.assertIsNone(detail["readers"]["base"])
            self.assertIsNone(detail["readers"]["base_text"])
            self.assertIsNotNone(detail["readers"]["direct"])
            self.assertIsNotNone(detail["readers"]["rl_text"])
            self.assertTrue(detail["readers"]["rl"]["correct"])

    def test_http_server_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, collab_dir, eval_dir = _make_fixture(Path(tmp))
            httpd = create_server(
                "127.0.0.1",
                0,
                data_dir,
                collab_dir,
                eval_dir,
                runs_dir=Path(tmp) / "runs",
                library_dir=Path(tmp) / "warehouse_lib",
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                for path, ctype in [
                    ("/", "text/html"),
                    ("/api/overview", "application/json"),
                    ("/api/cases?split=chart_test&filter=visual_rescue_rl", "application/json"),
                    ("/api/case/chart_test/chart_test-1", "application/json"),
                    ("/api/image/chart_test/chart_test-1/original", "image/png"),
                    ("/api/image/chart_test/chart_test-1/regions", "image/png"),
                    ("/api/image/chart_test/chart_test-1/edit?planner=rl", "image/png"),
                    ("/api/image/chart_test/chart_test-1/edit?tool=box&ids=Y1,Y2", "image/png"),
                ]:
                    with urllib.request.urlopen(base + path, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn(ctype, resp.headers.get("Content-Type", ""))
                        self.assertGreater(len(resp.read()), 0)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(
                        base + "/api/image/chart_test/chart_test-1/edit?tool=keep&ids=NOPE",
                        timeout=5,
                    )
                self.assertEqual(ctx.exception.code, 400)

                # Warehouse canonical 7 business scenarios (matches mid-term deck Slides 8-9)
                with urllib.request.urlopen(base + "/api/warehouse/cases", timeout=5) as resp:
                    wh_list = json.loads(resp.read())
                self.assertEqual(len(wh_list["cases"]), 7)
                for item in wh_list["cases"]:
                    cid = item["id"]
                    with urllib.request.urlopen(base + f"/api/warehouse/case/{cid}", timeout=5) as r:
                        detail = json.loads(r.read())
                    self.assertIn("geometry", detail)
                    self.assertIn("items", detail)
                    self.assertTrue(detail["items"][0]["agent_stream"])
                    self.assertIn("boxes", detail["items"][0])
                    for side in ("outbound", "received"):
                        with urllib.request.urlopen(
                            base + f"/api/warehouse/image/{cid}/{side}?sku={detail['default_target']}",
                            timeout=5,
                        ) as r:
                            self.assertTrue(r.read().startswith(b"\x89PNG"))
                        with urllib.request.urlopen(
                            base + f"/api/warehouse/evidence/{cid}/{side}?target={detail['default_target']}",
                            timeout=5,
                        ) as r:
                            self.assertTrue(r.read().startswith(b"\x89PNG"))

                # CSV export for 01
                with urllib.request.urlopen(base + "/api/warehouse/export/01.csv", timeout=5) as resp:
                    csv_text = resp.read().decode("utf-8-sig")
                self.assertIn("SOCK-BLK-M", csv_text)

                # Natural-language reread endpoint (Slide 9 BOX-L example)
                rr_req = urllib.request.Request(
                    base + "/api/warehouse/reread",
                    data=json.dumps({"case_id": "07", "query": "BOX-L 的实收数量能确认吗?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(rr_req, timeout=5) as resp:
                    rr = json.loads(resp.read())
                self.assertEqual(rr["target"], "BOX-L")
                self.assertEqual(rr["status"], "manual_review")
                self.assertEqual(rr["tool"], "crop_sku_rows")

                # Incomplete collect_multi_rows selection must be rejected with HTTP 400
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(
                        base + "/api/warehouse/evidence/05/outbound?target=SKU-2081-L&tool=collect_multi_rows&ids=M_GRP1",
                        timeout=5,
                    )
                self.assertEqual(ctx2.exception.code, 400)

                # Risk-control reconcile tamper must downgrade to manual_review
                req = urllib.request.Request(
                    base + "/api/warehouse/reconcile",
                    data=json.dumps(
                        {
                            "case_id": "02",
                            "target": "SKU-1042-M",
                            "audit": {
                                "target": "SKU-1042-M",
                                "outbound_rows": [48],
                                "received_rows": [42],
                                "outbound_total": 999,
                                "received_total": 42,
                                "verdict": "mismatch",
                            },
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    rec_out = json.loads(resp.read())
                self.assertEqual(rec_out["result"]["verdict"], "manual_review")
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
