import csv
import json
import os
import tempfile
import unittest

import numpy as np

from shelf_detector.models import SCHEMA_VERSION, Detection, Report
from shelf_detector.report import (
    CSV_FIELDS,
    csv_safe_cell,
    load_json,
    save_all,
    save_csv,
    save_json,
    save_summary_csv,
)

BOM = b"\xef\xbb\xbf"


def sample_report() -> Report:
    detections = [
        Detection("sku-a", "橙味汽水", 10, 20, 100, 150, 0.91, layer=1, row=1),
        Detection("sku-a", "橙味汽水", 130, 20, 100, 150, 0.87, layer=1, row=1),
        Detection("sku-b", "绿茶", 10, 190, 100, 150, 0.78, layer=2, row=2),
    ]
    return Report(
        image="shelf.jpg",
        width=400,
        height=400,
        detections=detections,
        elapsed_ms=123.45,
        params={"backend": "template", "scales": [1.0]},
    )


class JsonTest(unittest.TestCase):
    def test_schema_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_json(sample_report(), os.path.join(tmp, "report.json"))
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
            self.assertEqual(payload["detection_count"], 3)
            self.assertAlmostEqual(payload["elapsed_ms"], 123.5, places=1)
            self.assertEqual(payload["params"]["backend"], "template")
            self.assertEqual(len(payload["summary"]), 2)

    def test_creates_missing_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_json(sample_report(), os.path.join(tmp, "a", "b", "r.json"))
            self.assertTrue(os.path.isfile(path))

    def test_chinese_is_written_unscaped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_json(sample_report(), os.path.join(tmp, "report.json"))
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("橙味汽水", text)
            self.assertNotIn("\\u", text)

    def test_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_json(sample_report(), os.path.join(tmp, "report.json"))
            self.assertEqual(load_json(path)["image"], "shelf.jpg")

    def test_summary_is_sorted_by_count(self) -> None:
        payload = sample_report().to_dict()
        self.assertEqual(payload["summary"][0]["sku_id"], "sku-a")
        self.assertEqual(payload["summary"][0]["count"], 2)
        self.assertAlmostEqual(payload["summary"][0]["share"], 2 / 3, places=3)


class CsvTest(unittest.TestCase):
    def test_bom_is_written_for_excel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_csv(sample_report(), os.path.join(tmp, "report.csv"))
            with open(path, "rb") as handle:
                self.assertTrue(handle.read(len(BOM)) == BOM)

    def test_header_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_csv(sample_report(), os.path.join(tmp, "report.csv"))
            with open(path, encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(list(rows[0].keys()), CSV_FIELDS)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["sku_name"], "橙味汽水")
            self.assertEqual(rows[0]["layer"], "1")
            self.assertEqual(float(rows[0]["score"]), 0.91)

    def test_empty_report_still_writes_the_header(self) -> None:
        report = Report(image="empty.jpg", width=10, height=10, detections=[])
        with tempfile.TemporaryDirectory() as tmp:
            path = save_csv(report, os.path.join(tmp, "report.csv"))
            with open(path, encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows, [CSV_FIELDS])

    def test_summary_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_summary_csv(
                sample_report().summary, os.path.join(tmp, "summary.csv")
            )
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(len(BOM)), BOM)
            with open(path, encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["sku_id"], "sku-a")
            self.assertEqual(rows[0]["count"], "2")
            self.assertEqual(rows[0]["layers"], "1")


class SaveAllTest(unittest.TestCase):
    def test_writes_every_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_all(sample_report(), tmp, annotated=np.zeros((4, 4, 3), np.uint8))
            self.assertEqual(
                set(paths), {"annotated", "json", "csv", "summary_csv"}
            )
            for path in paths.values():
                self.assertTrue(os.path.isfile(path), path)

    def test_skips_the_image_when_not_provided(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_all(sample_report(), tmp)
            self.assertNotIn("annotated", paths)


class CsvFormulaInjectionTest(unittest.TestCase):
    def test_formula_like_cells_are_neutralised(self) -> None:
        for value in ("=2+2", "+cmd", "-cmd", "@SUM(A1)", "\t=2+2", " =2+2"):
            self.assertTrue(csv_safe_cell(value).startswith("'"), value)

    def test_plain_and_numeric_cells_unchanged(self) -> None:
        self.assertEqual(csv_safe_cell("橙味汽水"), "橙味汽水")
        self.assertEqual(csv_safe_cell(-1.5), -1.5)
        self.assertEqual(csv_safe_cell(""), "")

    def test_exported_csv_escapes_sku_name(self) -> None:
        report = Report(
            image="shelf.jpg",
            width=10,
            height=10,
            detections=[Detection("=evil", "=HYPERLINK(1)", 0, 0, 5, 5, 0.9)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = save_csv(report, os.path.join(tmp, "report.csv"))
            with open(path, encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["sku_id"], "'=evil")
            self.assertEqual(rows[0]["sku_name"], "'=HYPERLINK(1)")


if __name__ == "__main__":
    unittest.main()
