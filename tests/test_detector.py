import tempfile
import unittest
from collections import Counter

import cv2
import numpy as np

from shelf_detector.config import TemplateConfig
from shelf_detector.demo_data import CARD_H, CARD_W, PRODUCTS, generate_demo
from shelf_detector.detector import Detector, TemplateDetector
from shelf_detector.models import Detection
from shelf_detector.sku_library import SkuLibrary, SkuLibraryError


class DemoDetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths = generate_demo(cls.tmp.name)
        cls.library = SkuLibrary.load(cls.paths["metadata"])
        cls.image = cv2.imread(cls.paths["shelf"], cv2.IMREAD_COLOR)
        cls.detector = TemplateDetector()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_detects_every_demo_product_exactly_once(self) -> None:
        detections = self.detector.detect(self.image, self.library)
        detected = Counter(detection.sku_id for detection in detections)
        expected = Counter(str(product["id"]) for product in PRODUCTS)
        self.assertEqual(detected, expected)

    def test_scores_are_above_threshold(self) -> None:
        detections = self.detector.detect(self.image, self.library)
        for detection in detections:
            self.assertGreaterEqual(detection.score, 0.70)
            self.assertLessEqual(detection.score, 1.0)

    def test_boxes_match_the_known_layout(self) -> None:
        detections = self.detector.detect(self.image, self.library)
        for detection in detections:
            self.assertAlmostEqual(detection.w, CARD_W, delta=3)
            self.assertAlmostEqual(detection.h, CARD_H, delta=3)
            self.assertGreaterEqual(detection.x, 0)
            self.assertGreaterEqual(detection.y, 0)
            self.assertLessEqual(detection.x2, self.image.shape[1])
            self.assertLessEqual(detection.y2, self.image.shape[0])

    def test_results_are_sorted_by_score(self) -> None:
        scores = [item.score for item in self.detector.detect(self.image, self.library)]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_detect_file_matches_detect(self) -> None:
        from_file = self.detector.detect_file(self.paths["shelf"], self.library)
        from_array = self.detector.detect(self.image, self.library)
        self.assertEqual(len(from_file), len(from_array))
        self.assertEqual(
            sorted(item.sku_id for item in from_file),
            sorted(item.sku_id for item in from_array),
        )

    def test_legacy_detector_alias_and_kwargs(self) -> None:
        detector = Detector(scales=(0.9, 1.0, 1.12), iou_threshold=0.3)
        self.assertIsInstance(detector, TemplateDetector)
        self.assertEqual(detector.config.iou_threshold, 0.3)
        self.assertEqual(detector.config.effective_scales, (0.9, 1.0, 1.12))

    def test_cache_is_reusable_between_images(self) -> None:
        detector = TemplateDetector()
        first = detector.detect(self.image, self.library)
        cached = len(detector._gray_templates)  # noqa: SLF001 - white-box check
        second = detector.detect(self.image, self.library)
        self.assertEqual(len(first), len(second))
        self.assertEqual(cached, len(detector._gray_templates))  # noqa: SLF001
        detector.clear_cache()
        self.assertEqual(len(detector._gray_templates), 0)  # noqa: SLF001


class RepeatedFacingTest(unittest.TestCase):
    """A real shelf repeats each SKU; the old top-N candidate cut lost them."""

    def test_twelve_facings_of_two_skus(self) -> None:
        layout = [["sku-a", "sku-a", "sku-a"], ["sku-b", "sku-b", "sku-b"]] * 2
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp, layout=layout)
            library = SkuLibrary.load(paths["metadata"])
            image = cv2.imread(paths["shelf"], cv2.IMREAD_COLOR)
            detections = TemplateDetector().detect(image, library)
            found = Counter(item.sku_id for item in detections)
            self.assertEqual(found, Counter({"sku-a": 6, "sku-b": 6}))

    def test_twenty_five_dense_facings(self) -> None:
        ids = ["sku-a", "sku-b", "sku-c", "sku-d", "sku-e", "sku-f"]
        layout = [[ids[(row + col) % len(ids)] for col in range(5)] for row in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp, layout=layout, gap_x=12, gap_y=12)
            library = SkuLibrary.load(paths["metadata"])
            image = cv2.imread(paths["shelf"], cv2.IMREAD_COLOR)
            detections = TemplateDetector().detect(image, library)
            self.assertEqual(len(detections), 25)
            self.assertEqual(Counter(item.sku_id for item in detections),
                             Counter(item for row in layout for item in row))

    def test_scaled_shelf_still_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            library = SkuLibrary.load(paths["metadata"])
            image = cv2.imread(paths["shelf"], cv2.IMREAD_COLOR)
            for factor in (0.8, 1.15):
                resized = cv2.resize(
                    image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA
                )
                detections = TemplateDetector().detect(resized, library)
                self.assertEqual(len(detections), 6, f"scale {factor}")


class DetectorValidationTest(unittest.TestCase):
    def test_rejects_bad_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            library = SkuLibrary.load(paths["metadata"])
            detector = TemplateDetector()
            with self.assertRaises(ValueError):
                detector.detect(None, library)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                detector.detect(np.zeros((4, 4, 3), np.uint8), library)
            with self.assertRaises(ValueError):
                detector.detect(np.zeros((100, 100, 4), np.uint8), library)

    def test_grayscale_image_is_promoted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            library = SkuLibrary.load(paths["metadata"])
            image = cv2.imread(paths["shelf"], cv2.IMREAD_GRAYSCALE)
            detections = TemplateDetector().detect(image, library)
            self.assertEqual(len(detections), 6)

    def test_flat_reference_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            flat = np.full((CARD_H, CARD_W, 3), 180, np.uint8)
            cv2.imwrite(f"{paths['references_dir']}/sku-a.png", flat)
            library = SkuLibrary.load(paths["metadata"])
            with self.assertRaises(SkuLibraryError):
                TemplateDetector().detect(
                    cv2.imread(paths["shelf"], cv2.IMREAD_COLOR), library
                )

    def test_flat_reference_can_be_skipped_instead(self) -> None:
        config = TemplateConfig(strict_templates=False)
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            cv2.imwrite(
                f"{paths['references_dir']}/sku-a.png",
                np.full((CARD_H, CARD_W, 3), 180, np.uint8),
            )
            library = SkuLibrary.load(paths["metadata"])
            detector = TemplateDetector(config)
            detections = detector.detect(
                cv2.imread(paths["shelf"], cv2.IMREAD_COLOR), library
            )
            self.assertNotIn("sku-a", {item.sku_id for item in detections})
            self.assertTrue(any("flat" in warning for warning in detector.last_warnings))

    def test_empty_library_raises(self) -> None:
        image = np.zeros((200, 200, 3), np.uint8)
        with self.assertRaises(SkuLibraryError):
            TemplateDetector().detect(image, SkuLibrary([], "."))

    def test_threshold_override_can_suppress_everything(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            library = SkuLibrary.load(paths["metadata"])
            detections = TemplateDetector().detect(
                cv2.imread(paths["shelf"], cv2.IMREAD_COLOR), library, threshold=0.9999
            )
            self.assertEqual(detections, [])

    def test_detection_model_helpers(self) -> None:
        detection = Detection("sku-a", "A", 10, 20, 100, 50, 0.5)
        self.assertEqual(detection.xyxy, [10, 20, 110, 70])
        self.assertEqual(detection.center, (60.0, 45.0))
        self.assertEqual(detection.area, 5000)
        self.assertAlmostEqual(detection.aspect_ratio, 2.0)
        payload = detection.to_dict()
        self.assertEqual(payload["bbox"], [10, 20, 100, 50])
        self.assertEqual(payload["center"], [60.0, 45.0])


if __name__ == "__main__":
    unittest.main()
