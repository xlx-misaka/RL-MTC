"""Warehouse reconciliation and paired evidence cropping tests."""

from unittest import TestCase

from PIL import Image

from rlmtc.warehouse.checks import blind_prompt, crop_evidence, reconcile, totals


class WarehouseChecks(TestCase):
    def test_crops(self):
        with (
            Image.new("RGB", (12, 12), "red") as left,
            Image.new("RGB", (12, 12), "blue") as right,
        ):
            for tool in (
                "crop_sku_rows",
                "collect_multi_rows",
                "zoom_qty_cell",
                "crop_order_no",
            ):
                boxes = [[0, 0, 4, 2]]
                if tool == "zoom_qty_cell":
                    boxes.append([0, 4, 4, 6])
                region = {
                    "target": "A",
                    "tool": tool,
                    "outbound": boxes,
                    "received": boxes,
                }
                candidates = {"r": region}
                call = {"tool": tool, "ids": ["r"]}
                pair = crop_evidence(left, right, "A", call, candidates)
                self.assertEqual(pair["outbound"].getpixel((0, 0)), (255, 0, 0))
                self.assertEqual(pair["received"].getpixel((0, 0)), (0, 0, 255))
                self.assertEqual(
                    pair["received"].size, (8, 8) if tool == "zoom_qty_cell" else (4, 2)
                )
                self.assertRaises(ValueError, crop_evidence, left, right, "B", call, candidates)
                if tool == "collect_multi_rows":
                    candidates["s"] = region
                    self.assertRaises(ValueError, crop_evidence, left, right, "A", call, candidates)
                    call["ids"].append("s")
                    pair = crop_evidence(left, right, "A", call, candidates)
                    self.assertEqual(pair["outbound"].height, 4)
                region["received"] = [[-1, 0, 12, 12]]
                self.assertRaises(ValueError, crop_evidence, left, right, "A", call, candidates)

    def test_duplicate_lines(self):
        row = {"sku_code": "A", "spec": "M", "row_index": 1, "qty": 2}
        with self.assertRaisesRegex(ValueError, "manual review"):
            totals({"items": [row, row]})
        self.assertEqual(totals({"items": [row, {**row, "row_index": 2}]})[("A", "M")], 4)

    def test_blind(self):
        first = {
            "target": "A",
            "outbound_value": 12,
            "received_value": 10,
            "status": "mismatch",
        }
        audit = {
            "target": "A",
            "outbound_rows": [4, 8],
            "received_rows": [10],
            "outbound_total": 12,
            "received_total": 10,
            "verdict": "mismatch",
        }
        self.assertEqual(reconcile("A", first, audit)["difference"], "-2")
        for patch_data in (
            {"received_rows": [None]},
            {"outbound_rows": [4, 7]},
            {"verdict": "manual_review"},
            {"target": "B"},
        ):
            self.assertEqual(
                reconcile("A", first, audit | patch_data)["verdict"], "manual_review"
            )
        self.assertNotIn("12", blind_prompt("A", "数量差异", "crop_sku_rows"))
        self.assertRaises(ValueError, blind_prompt, "A", "数量差异 12", "crop_sku_rows")
        items = [{"sku_code": "A", "spec": "M", "qty": n} for n in (2, None)]
        self.assertIsNone(totals({"items": items})[("A", "M")])
