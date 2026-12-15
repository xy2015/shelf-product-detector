import os
import tempfile
import unittest

import numpy as np

from shelf_detector.backends.onnx_yolo import (
    OnnxYoloBackend,
    infer_layout,
    normalize_anchors,
    parse_predictions,
)
from shelf_detector.config import OnnxConfig
from shelf_detector.models import Sku
from shelf_detector.sku_library import SkuLibrary

NINETY_NINE = None  # placeholder to keep flake-free imports tidy


class LayoutTest(unittest.TestCase):
    def test_six_class_model(self) -> None:
        anchors, classes, objectness = infer_layout(np.zeros((1, 10, 8400)), 6)
        self.assertEqual(anchors.shape, (8400, 10))
        self.assertEqual(classes, 6)
        self.assertFalse(objectness)

    def test_transposed_six_class_model(self) -> None:
        anchors, classes, _ = infer_layout(np.zeros((1, 8400, 10)), 6)
        self.assertEqual(anchors.shape, (8400, 10))
        self.assertEqual(classes, 6)

    def test_eighty_class_model_with_six_names_is_not_transposed_wrongly(self) -> None:
        # Regression: ``len(names)`` used to be treated as the model class count,
        # which returned a (84, 8400) array for an (1, 84, 8400) prediction.
        anchors, classes, objectness = infer_layout(np.zeros((1, 84, 8400)), 6)
        self.assertEqual(anchors.shape, (8400, 84))
        self.assertEqual(classes, 80)
        self.assertFalse(objectness)

    def test_yolov5_objectness_layout(self) -> None:
        anchors, classes, objectness = infer_layout(np.zeros((1, 25200, 85)), 80)
        self.assertEqual(anchors.shape, (25200, 85))
        self.assertEqual(classes, 80)
        self.assertTrue(objectness)

    def test_layout_without_class_hint(self) -> None:
        anchors, classes, _ = infer_layout(np.zeros((1, 84, 8400)))
        self.assertEqual(anchors.shape, (8400, 84))
        self.assertEqual(classes, 80)

    def test_rejects_one_dimensional_input(self) -> None:
        with self.assertRaises(ValueError):
            infer_layout(np.zeros((84,)))

    def test_normalize_anchors_keeps_its_signature(self) -> None:
        anchors = normalize_anchors(np.zeros((1, 84, 8400)), 6)
        self.assertEqual(anchors.shape, (8400, 84))


def prediction_with(
    boxes, scores, classes, num_classes=6, objectness=None, total_anchors=8400
):
    """Build a realistic ``(1, fields, anchors)`` YOLO output tensor."""

    offset = 5 if objectness is not None else 4
    fields = num_classes + offset
    out = np.zeros((1, fields, total_anchors), dtype=np.float32)
    for index, (box, score, cls) in enumerate(zip(boxes, scores, classes, strict=False)):
        out[0, :4, index] = box
        out[0, offset + cls, index] = score
        if objectness is not None:
            out[0, 4, index] = objectness[index]
    return out


def anchors_of(tensor, num_classes):
    """Run the layout inference used by the backend and return anchor rows."""

    return infer_layout(tensor, num_classes)[0]


class ParsePredictionsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.names = ["sku-a", "sku-b", "sku-c", "sku-d", "sku-e", "sku-f"]
        # image 200x400 letterboxed into 640: ratio 1.6, pad_y 160, pad_x 0.
        self.image_shape = (200, 400, 3)
        self.ratio = 1.6
        self.pad_y = 160

    def parse(self, anchors, confidence=0.5, **kwargs):
        return parse_predictions(
            anchors=anchors,
            names=self.names,
            confidence=confidence,
            image_shape=self.image_shape,
            ratio=self.ratio,
            pad_x=0,
            pad_y=self.pad_y,
            iou_threshold=0.45,
            **kwargs,
        )

    def test_maps_letterboxed_boxes_back_to_the_image(self) -> None:
        # Centre (320, 320), 160x160 in padded space -> (150, 50, 100, 100).
        tensor = prediction_with([(320, 320, 160, 160)], [0.9], [0])
        detections = self.parse(anchors_of(tensor, 6))
        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(detection.sku_id, "sku-a")
        self.assertEqual([detection.x, detection.y, detection.w, detection.h],
                         [150, 50, 100, 100])
        self.assertAlmostEqual(detection.score, 0.9, places=5)

    def test_confidence_filter(self) -> None:
        tensor = prediction_with([(320, 320, 160, 160)], [0.4], [0])
        self.assertEqual(self.parse(anchors_of(tensor, 6), confidence=0.5), [])

    def test_yolov5_objectness_is_multiplied_in(self) -> None:
        tensor = prediction_with(
            [(320, 320, 160, 160)], [0.8], [0], num_classes=6, objectness=[0.5]
        )
        rows = infer_layout(tensor, 6)[0]
        self.assertEqual(rows.shape[1], 11)
        self.assertEqual(self.parse(rows, confidence=0.5), [])  # 0.8 * 0.5 = 0.40
        detections = self.parse(rows, confidence=0.3)
        self.assertEqual(len(detections), 1)
        self.assertAlmostEqual(detections[0].score, 0.4, places=5)

    def test_duplicate_anchors_are_collapsed(self) -> None:
        tensor = prediction_with(
            [(320, 320, 160, 160), (321, 320, 160, 160)], [0.9, 0.8], [0, 0]
        )
        detections = self.parse(anchors_of(tensor, 6))
        self.assertEqual(len(detections), 1)
        self.assertAlmostEqual(detections[0].score, 0.9, places=5)

    def test_boxes_are_clipped_to_the_image(self) -> None:
        # Object hanging over the left/top edge.
        tensor = prediction_with([(60, 200, 240, 240)], [0.9], [0])
        detection = self.parse(anchors_of(tensor, 6))[0]
        self.assertGreaterEqual(detection.x, 0)
        self.assertGreaterEqual(detection.y, 0)
        self.assertLessEqual(detection.x2, self.image_shape[1])
        self.assertLessEqual(detection.y2, self.image_shape[0])
        self.assertGreaterEqual(detection.w, 1)
        self.assertGreaterEqual(detection.h, 1)

    def test_unknown_class_index_falls_back_to_a_synthetic_id(self) -> None:
        tensor = prediction_with([(320, 320, 160, 160)], [0.9], [3], num_classes=8)
        detections = parse_predictions(
            anchors=infer_layout(tensor, 8)[0],
            names=["only-one"],
            confidence=0.5,
            image_shape=self.image_shape,
            ratio=self.ratio,
            pad_x=0,
            pad_y=self.pad_y,
            iou_threshold=0.45,
        )
        self.assertEqual(detections[0].sku_id, "class-3")

    def test_empty_input(self) -> None:
        self.assertEqual(self.parse(np.empty((0, 10), dtype=np.float32)), [])


class FakeInput:
    name = "images"
    shape = [1, 3, 640, 640]


class FakeSession:
    """Minimal onnxruntime stand-in so the backend can be tested offline."""

    def __init__(self, prediction):
        self.prediction = prediction
        self.calls = 0

    def get_inputs(self):
        return [FakeInput()]

    def run(self, output_names, feed):
        self.calls += 1
        assert feed["images"].shape == (1, 3, 640, 640)
        return [self.prediction]


class BackendTest(unittest.TestCase):
    def test_requires_a_model_path(self) -> None:
        with self.assertRaises(ValueError):
            OnnxYoloBackend("")

    def test_missing_model_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            OnnxYoloBackend(os.path.join(tempfile.gettempdir(), "nope.onnx"))

    def test_uses_the_names_file_for_labels(self) -> None:
        prediction = prediction_with([(320, 320, 160, 160)], [0.9], [1])
        session = FakeSession(prediction)
        backend = OnnxYoloBackend(
            "unused.onnx", names=["sku-a", "sku-b"], session=session
        )
        library = SkuLibrary([Sku("sku-a", "A", "a.png"), Sku("sku-b", "B", "b.png")], ".")
        detections = backend.detect(np.zeros((200, 400, 3), np.uint8), library)
        self.assertEqual([item.sku_id for item in detections], ["sku-b"])
        self.assertEqual(session.calls, 1)

    def test_warns_when_names_do_not_match_the_model(self) -> None:
        prediction = prediction_with(
            [(320, 320, 160, 160)], [0.9], [0], num_classes=80
        )
        backend = OnnxYoloBackend(
            "unused.onnx", names=["sku-a"], session=FakeSession(prediction)
        )
        library = SkuLibrary([Sku("sku-a", "A", "a.png")], ".")
        backend.detect(np.zeros((200, 400, 3), np.uint8), library)
        self.assertTrue(any("misaligned" in item for item in backend.warnings))

    def test_threshold_argument_overrides_confidence(self) -> None:
        prediction = prediction_with([(320, 320, 160, 160)], [0.6], [0])
        backend = OnnxYoloBackend(
            "unused.onnx", names=["sku-a"], session=FakeSession(prediction)
        )
        library = SkuLibrary([Sku("sku-a", "A", "a.png")], ".")
        image = np.zeros((200, 400, 3), np.uint8)
        self.assertEqual(len(backend.detect(image, library, threshold=0.5)), 1)
        self.assertEqual(len(backend.detect(image, library, threshold=0.9)), 0)

    def test_rejects_a_non_rgb_image(self) -> None:
        backend = OnnxYoloBackend(
            "unused.onnx", names=["sku-a"], session=FakeSession(np.zeros((1, 10, 8400)))
        )
        library = SkuLibrary([Sku("sku-a", "A", "a.png")], ".")
        with self.assertRaises(ValueError):
            backend.detect(np.zeros((100, 100), np.uint8), library)

    def test_params_are_reported(self) -> None:
        backend = OnnxYoloBackend(
            "unused.onnx",
            names=["sku-a"],
            config=OnnxConfig(confidence=0.5, input_size=640),
            session=FakeSession(np.zeros((1, 10, 8400))),
        )
        self.assertEqual(backend.params["backend"], "onnx")
        self.assertEqual(backend.params["confidence"], 0.5)
        self.assertEqual(backend.params["classes"], 1)
        self.assertIn("input", backend.describe())


if __name__ == "__main__":
    unittest.main()
