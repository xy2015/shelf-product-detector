import tempfile
import unittest

import cv2

from shelf_detector.demo_data import PRODUCTS, generate_demo
from shelf_detector.detector import Detector, nms
from shelf_detector.models import Detection
from shelf_detector.sku_library import SkuLibrary


class DetectionDemoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = generate_demo(self.tmp.name)
        self.library = SkuLibrary.load(self.paths["metadata"])
        self.image = cv2.imread(self.paths["shelf"], cv2.IMREAD_COLOR)

    def test_detects_every_demo_product(self) -> None:
        detections = Detector().detect(self.image, self.library)
        detected_ids = sorted(detection.sku_id for detection in detections)
        expected_ids = sorted(product["id"] for product in PRODUCTS)
        self.assertEqual(detected_ids, expected_ids)
        for detection in detections:
            self.assertGreaterEqual(detection.score, 0.70)

    def test_nms_keeps_highest_score_box(self) -> None:
        duplicates = [
            Detection("sku-a", "Orange Soda", 10, 10, 100, 100, 0.90),
            Detection("sku-a", "Orange Soda", 12, 12, 100, 100, 0.85),
        ]
        kept = nms(duplicates)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].score, 0.90)


if __name__ == "__main__":
    unittest.main()
