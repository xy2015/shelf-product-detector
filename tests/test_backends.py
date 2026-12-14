import tempfile
import unittest

import cv2
import numpy as np

from shelf_detector.backends import TemplateBackend, build_backend
from shelf_detector.backends.onnx_yolo import OnnxYoloBackend, letterbox, parse_predictions
from shelf_detector.demo_data import generate_demo
from shelf_detector.sku_library import SkuLibrary


class FakeInput:
    name = "images"


class FakeSession:
    def __init__(self, prediction: np.ndarray):
        self.prediction = prediction

    def get_inputs(self):
        return [FakeInput()]

    def run(self, output_names, feed):
        return [self.prediction]


class BackendFactoryTest(unittest.TestCase):
    def test_default_template_backend(self) -> None:
        backend = build_backend("template")
        self.assertIsInstance(backend, TemplateBackend)

    def test_onnx_missing_model_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            OnnxYoloBackend(model_path="/missing/model.onnx", names=[])


class LetterboxTest(unittest.TestCase):
    def test_letterbox_output_shape_and_offsets(self) -> None:
        image = np.full((780, 1200, 3), 200, dtype=np.uint8)
        canvas, ratio, pad_x, pad_y = letterbox(image, 640)
        self.assertEqual(canvas.shape, (640, 640, 3))
        self.assertGreater(ratio, 0)
        self.assertGreaterEqual(pad_x, 0)
        self.assertGreaterEqual(pad_y, 0)


class OnnxBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = generate_demo(self.tmp.name)
        self.library = SkuLibrary.load(self.paths["metadata"])
        self.image = cv2.imread(self.paths["shelf"], cv2.IMREAD_COLOR)

    def test_parse_predictions_maps_class_to_sku(self) -> None:
        anchors = np.array(
            [
                [300.0, 200.0, 100.0, 150.0, 0.90, 0.10],
                [900.0, 500.0, 80.0, 120.0, 0.10, 0.20],
            ],
            dtype=np.float32,
        )
        detections = parse_predictions(
            anchors=anchors,
            names=["sku-a", "sku-b"],
            confidence=0.35,
            image_shape=self.image.shape,
            ratio=0.533,
            pad_x=0,
            pad_y=112,
            iou_threshold=0.45,
        )
        self.assertEqual([detection.sku_id for detection in detections], ["sku-a"])
        self.assertGreaterEqual(detections[0].score, 0.89)

    def test_mock_session_detects_product(self) -> None:
        prediction = np.array(
            [
                [
                    [300.0, 200.0, 100.0, 150.0, 0.90, 0.10],
                    [900.0, 500.0, 80.0, 120.0, 0.10, 0.20],
                ]
            ],
            dtype=np.float32,
        )
        backend = OnnxYoloBackend(
            model_path="unused.onnx",
            names=["sku-a", "sku-b"],
            session=FakeSession(prediction),
        )
        detections = backend.detect(self.image, self.library)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].sku_id, "sku-a")


if __name__ == "__main__":
    unittest.main()
