import csv
import json
import os
import tempfile
import unittest

from shelf_detector.models import Detection, Report
from shelf_detector.report import save_csv, save_json


class ReportExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.report = Report(
            image="shelf.jpg",
            width=1200,
            height=780,
            detections=[
                Detection("sku-a", "Orange Soda", 10, 20, 170, 230, 0.92)
            ],
        )

    def test_json_roundtrip(self) -> None:
        path = os.path.join(self.tmp.name, "report.json")
        save_json(self.report, path)
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertEqual(data["detection_count"], 1)
        self.assertEqual(data["detections"][0]["sku_id"], "sku-a")

    def test_csv_roundtrip(self) -> None:
        path = os.path.join(self.tmp.name, "report.csv")
        save_csv(self.report, path)
        with open(path, encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sku_id"], "sku-a")


if __name__ == "__main__":
    unittest.main()
