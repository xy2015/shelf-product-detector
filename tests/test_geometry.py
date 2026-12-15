import time
import unittest

import numpy as np

from shelf_detector.geometry import (
    box_iou,
    box_overlap_small,
    clamp_box_to_image,
    intersection_area,
    letterbox,
    local_maxima,
    map_box_to_original,
    nms_boxes,
    resize_for_search,
)
from shelf_detector.models import Detection


class BoxMathTest(unittest.TestCase):
    def test_intersection_and_iou(self) -> None:
        a = (0, 0, 10, 10)
        b = (5, 5, 10, 10)
        self.assertEqual(intersection_area(a, b), 25)
        self.assertAlmostEqual(box_iou(a, b), 25 / 175, places=6)

    def test_iou_is_symmetric_and_bounded(self) -> None:
        a = (3, 4, 20, 30)
        b = (17, 21, 12, 9)
        self.assertAlmostEqual(box_iou(a, b), box_iou(b, a), places=9)
        self.assertEqual(box_iou(a, a), 1.0)
        self.assertEqual(box_iou(a, (100, 100, 5, 5)), 0.0)

    def test_degenerate_boxes_do_not_divide_by_zero(self) -> None:
        self.assertEqual(box_iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)
        self.assertEqual(box_overlap_small((0, 0, 0, 0), (1, 1, 2, 2)), 0.0)

    def test_small_box_overlap_flags_scale_variants(self) -> None:
        big = (0, 0, 100, 100)
        small = (25, 25, 50, 50)  # same object, half the size
        self.assertAlmostEqual(box_iou(big, small), 0.25, places=6)
        self.assertAlmostEqual(box_overlap_small(big, small), 1.0, places=6)


class NmsTest(unittest.TestCase):
    def test_keeps_highest_score_of_duplicates(self) -> None:
        boxes = np.array([[10, 10, 100, 100], [12, 12, 100, 100]], dtype=np.float32)
        scores = np.array([0.9, 0.85], dtype=np.float32)
        keep = nms_boxes(boxes, scores, 0.35)
        self.assertEqual(keep.tolist(), [0])

    def test_keeps_side_by_side_products(self) -> None:
        boxes = np.array(
            [[0, 0, 100, 100], [105, 0, 100, 100], [210, 0, 100, 100]],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        self.assertEqual(len(nms_boxes(boxes, scores, 0.35)), 3)

    def test_overlap_threshold_can_be_relaxed(self) -> None:
        # A small box sitting 80% inside a much wider one has a low IoU (0.19)
        # but a high small-box overlap (0.80). The default limit suppresses it,
        # a relaxed limit keeps it.
        boxes = np.array([[0, 0, 100, 100], [20, 0, 400, 100]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        self.assertEqual(len(nms_boxes(boxes, scores, 0.35)), 1)
        self.assertEqual(len(nms_boxes(boxes, scores, 0.35, 0.9)), 2)

    def test_nested_box_is_suppressed(self) -> None:
        # A box fully contained in another covers 100% of the smaller one, so
        # it must be removed regardless of the IoU-style threshold.
        boxes = np.array([[0, 0, 100, 100], [20, 20, 40, 40]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        self.assertEqual(nms_boxes(boxes, scores, 0.35).tolist(), [0])

    def test_empty_input(self) -> None:
        self.assertEqual(nms_boxes(np.empty((0, 4)), np.empty((0,)), 0.4).size, 0)

    def test_works_on_detection_objects(self) -> None:
        from shelf_detector.geometry import nms

        detections = [
            Detection("sku-a", "A", 10, 10, 100, 100, 0.90),
            Detection("sku-a", "A", 12, 12, 100, 100, 0.85),
            Detection("sku-b", "B", 400, 10, 100, 100, 0.70),
        ]
        kept = nms(detections, 0.35)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0].score, 0.90)

    def test_thousand_boxes_are_fast(self) -> None:
        rng = np.random.default_rng(0)
        boxes = np.stack(
            [
                rng.integers(0, 900, 1000),
                rng.integers(0, 600, 1000),
                np.full(1000, 60),
                np.full(1000, 80),
            ],
            axis=1,
        ).astype(np.float32)
        scores = rng.random(1000).astype(np.float32)
        started = time.perf_counter()
        keep = nms_boxes(boxes, scores, 0.35)
        elapsed = time.perf_counter() - started
        self.assertGreater(keep.size, 0)
        self.assertLess(elapsed, 0.5, f"NMS too slow: {elapsed:.3f}s for 1000 boxes")


class ScalingTest(unittest.TestCase):
    def test_resize_for_search_returns_factor(self) -> None:
        image = np.zeros((600, 1200, 3), dtype=np.uint8)
        resized, scale = resize_for_search(image, 600)
        self.assertEqual(max(resized.shape[:2]), 600)
        self.assertAlmostEqual(scale, 0.5)

    def test_resize_is_noop_for_small_images_and_disabled(self) -> None:
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        resized, scale = resize_for_search(image, 640)
        self.assertIs(resized, image)
        self.assertEqual(scale, 1.0)
        resized, scale = resize_for_search(image, 0)
        self.assertEqual(scale, 1.0)

    def test_clamp_keeps_boxes_inside(self) -> None:
        self.assertEqual(clamp_box_to_image((-10, -10, 50, 50), 100, 100), (0, 0, 50, 50))
        self.assertEqual(clamp_box_to_image((90, 90, 50, 50), 100, 100), (90, 90, 10, 10))


class LetterboxTest(unittest.TestCase):
    def test_shape_and_padding(self) -> None:
        image = np.full((780, 1200, 3), 200, dtype=np.uint8)
        canvas, ratio, pad_x, pad_y = letterbox(image, 640)
        self.assertEqual(canvas.shape, (640, 640, 3))
        self.assertAlmostEqual(ratio, 640 / 1200)
        self.assertEqual(pad_x, 0)
        self.assertGreater(pad_y, 0)

    def test_roundtrip_is_exact(self) -> None:
        image = np.zeros((780, 1200, 3), dtype=np.uint8)
        _, ratio, pad_x, pad_y = letterbox(image, 640)
        for original in ((100, 200, 200, 300), (1150, 700, 50, 80), (0, 0, 40, 60)):
            cx = (original[0] + original[2] / 2) * ratio + pad_x
            cy = (original[1] + original[3] / 2) * ratio + pad_y
            mapped = map_box_to_original(
                cx, cy, original[2] * ratio, original[3] * ratio,
                ratio, pad_x, pad_y, 1200, 780,
            )
            for expected, actual in zip(original, mapped, strict=False):
                self.assertLessEqual(abs(expected - actual), 1, (original, mapped))

    def test_invalid_ratio(self) -> None:
        with self.assertRaises(ValueError):
            map_box_to_original(0, 0, 10, 10, 0.0, 0, 0, 100, 100)


class LocalMaximaTest(unittest.TestCase):
    def test_single_peak(self) -> None:
        score_map = np.zeros((50, 50), dtype=np.float32)
        score_map[20, 25] = 0.9
        xs, ys, scores = local_maxima(score_map, 0.5, 5)
        self.assertEqual(list(zip(xs.tolist(), ys.tolist(), strict=False)), [(25, 20)])
        self.assertAlmostEqual(float(scores[0]), 0.9, places=6)

    def test_plateau_keeps_all_maxima(self) -> None:
        # A flat 20x20 plateau (what a featureless template produces) is a
        # valid maximum, so every pixel on it is a local maximum. That is
        # deliberate: merging the plateau into one connected region would also
        # merge neighbouring facings of the same SKU. Deduplication is NMS's
        # job (see test_duplicate_peaks_collapse_through_nms).
        score_map = np.zeros((60, 60), dtype=np.float32)
        score_map[10:30, 10:30] = 0.8
        xs, ys, scores = local_maxima(score_map, 0.5, 9)
        self.assertGreaterEqual(xs.size, 1)
        self.assertTrue(np.all((xs >= 10) & (xs < 30)))
        self.assertTrue(np.all((ys >= 10) & (ys < 30)))
        self.assertTrue(np.allclose(scores, 0.8))

    def test_duplicate_peaks_collapse_through_nms(self) -> None:
        # Template-size boxes around a dense peak cluster must become one.
        peaks = [(x, y) for y in range(20, 30) for x in range(20, 30)]
        boxes = np.array([[x, y, 60, 60] for x, y in peaks], dtype=np.float32)
        keep = nms_boxes(boxes, np.full(len(peaks), 0.8, dtype=np.float32), 0.35)
        self.assertEqual(keep.size, 1)

    def test_threshold_filters_everything(self) -> None:
        score_map = np.full((20, 20), 0.2, dtype=np.float32)
        xs, ys, scores = local_maxima(score_map, 0.5, 3)
        self.assertEqual(xs.size, 0)
        self.assertEqual(ys.size, 0)
        self.assertEqual(scores.size, 0)

    def test_empty_map(self) -> None:
        xs, _, _ = local_maxima(np.empty((0, 0), dtype=np.float32), 0.1, 3)
        self.assertEqual(xs.size, 0)


if __name__ == "__main__":
    unittest.main()
