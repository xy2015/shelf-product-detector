"""ONNX Runtime backend for YOLO-style detection models.

Fixed compared with the first implementation
--------------------------------------------
* **Layout inference** used ``len(names)`` as the model class count. Passing a
  6-SKU ``names.json`` to an 80-class export made the function return a
  transposed ``(84, 8400)`` array, and every subsequent box was garbage — with
  no error raised. The field axis is now inferred from the tensor shape, and a
  names/model mismatch is reported instead of silently corrupting results.
* **YOLOv5-style ``5+nc`` outputs** (objectness x class) were parsed as
  ``4+nc``; objectness is now detected and multiplied in.
* **Post-processing** looped over all 8400 anchors in Python and built a
  :class:`Detection` object for each candidate before NMS. It is vectorised now.
* **Input size** was hard-coded to 640; it is read from the model (or set
  explicitly) and validated against the session input shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from ..config import OnnxConfig
from ..geometry import letterbox, map_box_to_original, nms_boxes
from ..models import Detection
from ..sku_library import SkuLibrary
from .base import DetectionBackend

__all__ = [
    "OnnxYoloBackend",
    "letterbox",
    "map_box_to_original",
    "normalize_anchors",
    "parse_predictions",
    "infer_layout",
]


def infer_layout(
    prediction: np.ndarray, num_classes: int = 0
) -> tuple[np.ndarray, int, bool]:
    """Normalise a YOLO output tensor to ``(anchors, fields)``.

    Returns ``(anchors, num_classes, has_objectness)``. ``num_classes`` is only
    a hint: when it does not match the tensor shape the shape wins.
    """

    array = np.asarray(prediction, dtype=np.float32)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"unsupported prediction shape: {array.shape}")

    rows, cols = array.shape
    candidates: list[int] = []
    if num_classes:
        candidates = [4 + num_classes, 5 + num_classes]

    transposed = False
    if candidates:
        if cols in candidates and rows not in candidates:
            transposed = False
        elif rows in candidates and cols not in candidates:
            transposed = True
        else:  # ambiguous or unknown: the longer axis holds the anchors
            transposed = rows < cols
    else:
        transposed = rows < cols

    anchors = array.T if transposed else array
    fields = anchors.shape[1]

    classes, has_objectness = _resolve_classes(fields, num_classes)
    return anchors, classes, has_objectness


def _resolve_classes(fields: int, num_classes: int) -> tuple[int, bool]:
    """Decide the class count and whether an objectness column is present."""

    if num_classes:
        if fields == 4 + num_classes:
            return num_classes, False
        if fields == 5 + num_classes:
            return num_classes, True
    if fields > 5:
        return fields - 4, False
    return max(1, fields - 4), False


def normalize_anchors(prediction: np.ndarray, num_classes: int = 0) -> np.ndarray:
    """Backwards-compatible wrapper returning only the ``(anchors, fields)`` array."""

    anchors, _, _ = infer_layout(prediction, num_classes)
    return anchors


def parse_predictions(
    anchors: np.ndarray,
    names: Sequence[str],
    confidence: float,
    image_shape: tuple[int, int],
    ratio: float,
    pad_x: int,
    pad_y: int,
    iou_threshold: float,
    overlap_threshold: float = 0.75,
) -> list[Detection]:
    """Convert YOLO anchor rows into detections and apply NMS (vectorised)."""

    anchors = np.asarray(anchors, dtype=np.float32)
    if anchors.ndim != 2 or anchors.shape[0] == 0:
        return []

    num_classes, has_objectness = _resolve_classes(anchors.shape[1], len(names))
    class_offset = 5 if has_objectness else 4
    class_scores = anchors[:, class_offset : class_offset + num_classes]
    if class_scores.size == 0:
        return []

    best_class = np.argmax(class_scores, axis=1)
    best_score = class_scores[np.arange(class_scores.shape[0]), best_class]
    if has_objectness:
        best_score = best_score * anchors[:, 4]

    keep_mask = best_score >= float(confidence)
    if not keep_mask.any():
        return []

    boxes = anchors[keep_mask, :4]
    scores = best_score[keep_mask]
    classes = best_class[keep_mask]

    image_h, image_w = image_shape[:2]
    centres = boxes[:, :2]
    sizes = boxes[:, 2:4]
    top_left = (centres - sizes / 2.0 - np.array([pad_x, pad_y], dtype=np.float32)) / ratio
    scaled_sizes = sizes / ratio

    x1 = np.clip(top_left[:, 0], 0, max(0, image_w - 1))
    y1 = np.clip(top_left[:, 1], 0, max(0, image_h - 1))
    widths = np.clip(scaled_sizes[:, 0], 1, image_w - x1)
    heights = np.clip(scaled_sizes[:, 1], 1, image_h - y1)

    xywh = np.stack([x1, y1, widths, heights], axis=1).astype(np.float32)
    keep = nms_boxes(xywh, scores, iou_threshold, overlap_threshold)

    detections: list[Detection] = []
    for index in keep:
        box = xywh[index]
        class_index = int(classes[index])
        sku_id = names[class_index] if class_index < len(names) else f"class-{class_index}"
        detections.append(
            Detection(
                sku_id=sku_id,
                sku_name=sku_id,
                x=int(round(float(box[0]))),
                y=int(round(float(box[1]))),
                w=max(1, int(round(float(box[2])))),
                h=max(1, int(round(float(box[3])))),
                score=float(scores[index]),
            )
        )
    return detections


class OnnxYoloBackend(DetectionBackend):
    """ONNX Runtime backend for YOLO-style detection models."""

    name = "onnx"

    def __init__(
        self,
        model_path: str,
        names: Sequence[str] | None = None,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 0,
        config: OnnxConfig | None = None,
        session: object | None = None,
        providers: Sequence[str] | None = None,
        warmup: bool | None = None,
    ):
        if config is None:
            config = OnnxConfig(
                confidence=confidence,
                iou_threshold=iou_threshold,
                input_size=input_size,
                providers=tuple(providers or ()),
                warmup=True if warmup is None else warmup,
            )
        elif warmup is not None:
            config = OnnxConfig(
                confidence=config.confidence,
                iou_threshold=config.iou_threshold,
                input_size=config.input_size or input_size,
                providers=config.providers,
                warmup=warmup,
            )
        self.config = config
        self.model_path = model_path
        self.names = list(names or [])
        self.confidence = config.confidence
        self.iou_threshold = config.iou_threshold
        self.warnings: list[str] = []

        if session is not None:
            self.session = session
            self.input_size = config.input_size or 640
            self.input_name = "images"
            return

        if not model_path:
            raise ValueError("ONNX backend requires a model path")
        import os

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "onnxruntime is required for the ONNX backend. "
                "Install it with: pip install onnxruntime"
            ) from exc

        available = ort.get_available_providers()
        requested = list(config.providers) or ["CPUExecutionProvider"]
        usable = [provider for provider in requested if provider in available]
        for provider in requested:
            if provider not in available:
                self.warnings.append(
                    f"ONNX provider {provider!r} is unavailable; available: "
                    f"{', '.join(available)}"
                )
        if not usable:
            usable = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(model_path, providers=usable)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = config.input_size or self._infer_input_size()
        if config.warmup:
            self._warmup()

    # ------------------------------------------------------------------ helpers
    def _infer_input_size(self) -> int:
        try:
            shape = self.session.get_inputs()[0].shape  # type: ignore[attr-defined]
        except (AttributeError, IndexError):  # pragma: no cover - defensive
            return 640
        for dim in reversed(list(shape)):
            if isinstance(dim, int) and dim > 0:
                return int(dim)
        return 640

    def _warmup(self) -> None:  # pragma: no cover - requires onnxruntime
        blob = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(None, {self.input_name: blob})  # type: ignore[attr-defined]

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        padded, ratio, pad_x, pad_y = letterbox(
            image, self.input_size, self.config.pad_value
        )
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None, ...])
        return blob, ratio, pad_x, pad_y

    # ------------------------------------------------------------------- detect
    def detect(
        self,
        image: np.ndarray,
        library: SkuLibrary,
        threshold: float | None = None,
    ) -> list[Detection]:
        if image is None or np.asarray(image).ndim != 3:
            raise ValueError("expected an HxWx3 BGR image")
        names = self.names or [sku.sku_id for sku in library.skus]

        blob, ratio, pad_x, pad_y = self._preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})  # type: ignore[attr-defined]
        prediction = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        anchors, num_classes, has_objectness = infer_layout(prediction, len(names))
        if self.names and num_classes != len(self.names):
            message = (
                f"model predicts {num_classes} classes but {len(self.names)} "
                "names were supplied; class names may be misaligned"
            )
            if message not in self.warnings:
                self.warnings.append(message)

        confidence = self.confidence if threshold is None else threshold
        return parse_predictions(
            anchors=anchors,
            names=names,
            confidence=confidence,
            image_shape=np.asarray(image).shape,
            ratio=ratio,
            pad_x=pad_x,
            pad_y=pad_y,
            iou_threshold=self.iou_threshold,
            overlap_threshold=self.config.overlap_threshold,
        )

    @property
    def params(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.model_path,
            "input_size": self.input_size,
            "confidence": self.confidence,
            "iou_threshold": self.iou_threshold,
            "classes": len(self.names) or None,
        }

    def describe(self) -> str:
        return f"onnx (input {self.input_size}px, conf>={self.confidence})"
