import unittest

import numpy as np

from shelf_detector.analysis import analyze
from shelf_detector.annotator import annotate, color_for, draw_summary
from shelf_detector.models import Detection


def detection(sku_id="sku-a", x=10, y=10, w=60, h=80, score=0.9) -> Detection:
    return Detection(sku_id, sku_id.upper(), x, y, w, h, score)


class ColorTest(unittest.TestCase):
    def test_same_sku_same_colour(self) -> None:
        self.assertEqual(color_for("CM34108"), color_for("CM34108"))

    def test_colour_is_stable_across_calls(self) -> None:
        first = [color_for(f"sku-{index}") for index in range(6)]
        second = [color_for(f"sku-{index}") for index in range(6)]
        self.assertEqual(first, second)

    def test_different_skus_spread_over_the_palette(self) -> None:
        colours = {color_for(f"sku-{index}") for index in range(20)}
        self.assertGreater(len(colours), 5)


class AnnotateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((200, 300, 3), 210, np.uint8)

    def test_does_not_mutate_the_input(self) -> None:
        original = self.image.copy()
        annotate(self.image, [detection()])
        self.assertTrue(np.array_equal(self.image, original))

    def test_draws_something(self) -> None:
        canvas = annotate(self.image, [detection()])
        self.assertFalse(np.array_equal(canvas, self.image))

    def test_handles_boxes_at_the_border(self) -> None:
        boxes = [
            detection(x=0, y=0),
            detection(x=240, y=120),
            detection(x=0, y=120),
            detection(x=240, y=0),
        ]
        canvas = annotate(self.image, boxes)
        self.assertEqual(canvas.shape, self.image.shape)

    def test_handles_boxes_outside_the_image(self) -> None:
        canvas = annotate(self.image, [detection(x=-30, y=-40), detection(x=400, y=400)])
        self.assertEqual(canvas.shape, self.image.shape)

    def test_grayscale_input_is_promoted(self) -> None:
        canvas = annotate(np.full((50, 50), 120, np.uint8), [detection(x=5, y=5, w=10, h=10)])
        self.assertEqual(canvas.ndim, 3)
        self.assertEqual(canvas.shape[2], 3)

    def test_tiny_image_does_not_crash(self) -> None:
        canvas = annotate(np.zeros((9, 9, 3), np.uint8), [detection(x=1, y=1, w=4, h=4)])
        self.assertEqual(canvas.shape, (9, 9, 3))

    def test_empty_detections_return_a_copy(self) -> None:
        canvas = annotate(self.image, [])
        self.assertTrue(np.array_equal(canvas, self.image))
        self.assertIsNot(canvas, self.image)

    def test_summary_panel_is_opt_in(self) -> None:
        analysis = analyze([detection(), detection("sku-b", 100, 10)], (300, 200))
        without = annotate(self.image, [detection()], analysis=analysis)
        with_panel = annotate(
            self.image, [detection()], analysis=analysis, show_summary=True
        )
        self.assertFalse(np.array_equal(without, with_panel))

    def test_stockout_boxes_are_drawn(self) -> None:
        detections = [detection("sku-a", 0, 10), detection("sku-a", 200, 10)]
        analysis = analyze(detections, (300, 200))
        self.assertTrue(analysis.dimensions["stockout"].issues)
        marked = annotate(self.image, detections, analysis=analysis, show_issues=True)
        plain = annotate(self.image, detections, analysis=None)
        self.assertFalse(np.array_equal(marked, plain))

    def test_draw_summary_is_callable_directly(self) -> None:
        analysis = analyze([detection(), detection("sku-b", 100, 10)], (300, 200))
        canvas = self.image.copy()
        draw_summary(canvas, analysis)
        self.assertFalse(np.array_equal(canvas, self.image))

    def test_summary_on_a_tiny_canvas(self) -> None:
        analysis = analyze([detection(w=4, h=4)], (8, 8))
        canvas = np.zeros((8, 8, 3), np.uint8)
        draw_summary(canvas, analysis)
        self.assertEqual(canvas.shape, (8, 8, 3))


if __name__ == "__main__":
    unittest.main()
