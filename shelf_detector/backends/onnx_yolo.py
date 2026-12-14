"""ONNX/YOLO inference backend.

This backend follows the same interface as the template-matching backend. It
expects a YOLO-style ONNX model whose predictions contain center coordinates,
box size and class scores. The model file itself is not bundled with the demo.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import cv2
import numpy as np

from ..detector import nms
from ..models import Detection
from ..sku_library import SkuLibrary
from .base import DetectionBackend


def letterbox(
    image: np.ndarray, new_shape: int = 640, color: int = 114
) -> tuple[np.ndarray, float, int, int]:
    """Resize an image with letterbox padding and return scale/padding offsets."""

    image_h, image_w = image.shape[:2]
    ratio = min(new_shape / image_h, new_shape / image_w)
    new_w = max(1, int(round(image_w * ratio)))
    new_h = max(1, int(round(image_h * ratio)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)
    pad_x = (new_shape - new_w) // 2
    pad_y = (new_shape - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, ratio, pad_x, pad_y


def map_box_to_original(
    cx: float,
    cy: float,
    box_w: float,
    box_h: float,
    ratio: float,
    pad_x: int,
    pad_y: int,
    image_w: int,
    image_h: int,
) -> tuple[int, int, int, int]:
    """Map a letterbox-space YOLO box back to original image coordinates."""

    x1 = (cx - box_w / 2 - pad_x) / ratio
    y1 = (cy - box_h / 2 - pad_y) / ratio
    mapped_w = box_w / ratio
    mapped_h = box_h / ratio

    x1 = max(0.0, min(image_w - 1, x1))
    y1 = max(0.0, min(image_h - 1, y1))
    mapped_w = max(1.0, min(image_w - x1, mapped_w))
    mapped_h = max(1.0, min(image_h - y1, mapped_h))
    return (
        int(round(x1)),
        int(round(y1)),
        int(round(mapped_w)),
        int(round(mapped_h)),
    )


def normalize_anchors(prediction: np.ndarray, num_classes: int) -> np.ndarray:
    """Normalize YOLOv8/YOLOv5 prediction layouts to ``[anchors, fields]``."""

    arr = np.asarray(prediction, dtype=np.float32)
    if arr.ndim == 3:
        if num_classes > 0 and arr.shape[1] == 4 + num_classes:
            arr = arr[0].T
        else:
            arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError(f"Unsupported prediction shape: {arr.shape}")
    return arr


def parse_predictions(
    anchors: np.ndarray,
    names: Sequence[str],
    confidence: float,
    image_shape: tuple[int, int],
    ratio: float,
    pad_x: int,
    pad_y: int,
    iou_threshold: float,
) -> List[Detection]:
    """Convert YOLO anchor rows into detections and apply NMS."""

    detections: List[Detection] = []
    image_h, image_w = image_shape[:2]

    for row in anchors:
        row = np.asarray(row, dtype=np.float32)
        class_scores = row[4:]
        if class_scores.size == 0:
            continue
        class_index = int(np.argmax(class_scores))
        score = float(class_scores[class_index])
        if score < confidence:
            continue

        sku_id = (
            names[class_index]
            if class_index < len(names)
            else f"class-{class_index}"
        )
        x, y, w, h = map_box_to_original(
            row[0], row[1], row[2], row[3], ratio, pad_x, pad_y, image_w, image_h
        )
        detections.append(
            Detection(
                sku_id=sku_id,
                sku_name=sku_id,
                x=x,
                y=y,
                w=w,
                h=h,
                score=score,
            )
        )

    return nms(detections, iou_threshold)


class OnnxYoloBackend(DetectionBackend):
    """ONNX Runtime backend for YOLO-style detection models."""

    def __init__(
        self,
        model_path: str,
        names: Optional[Sequence[str]] = None,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        session: object | None = None,
    ):
        self.model_path = model_path
        self.names = list(names or [])
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.input_size = input_size

        if session is not None:
            self.session = session
            return

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for the ONNX backend. "
                "Install it with: pip install onnxruntime"
            ) from exc
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )

    def detect(self, image: np.ndarray, library: SkuLibrary) -> List[Detection]:
        names = self.names or [sku.sku_id for sku in library.skus]
        padded, ratio, pad_x, pad_y = letterbox(image, self.input_size)

        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None, ...])

        input_name = self.session.get_inputs()[0].name  # type: ignore[attr-defined]
        outputs = self.session.run(None, {input_name: blob})  # type: ignore[attr-defined]
        anchors = normalize_anchors(outputs[0], len(names))

        return parse_predictions(
            anchors=anchors,
            names=names,
            confidence=self.confidence,
            image_shape=image.shape,
            ratio=ratio,
            pad_x=pad_x,
            pad_y=pad_y,
            iou_threshold=self.iou_threshold,
        )
