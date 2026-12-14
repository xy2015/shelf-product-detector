"""Backend factory for detection implementations."""

from __future__ import annotations

from typing import List, Optional

from .base import DetectionBackend
from .onnx_yolo import OnnxYoloBackend
from .template import TemplateBackend


def build_backend(
    name: str,
    *,
    model_path: Optional[str] = None,
    names: Optional[List[str]] = None,
    confidence: float = 0.35,
    iou_threshold: float = 0.45,
    input_size: int = 640,
) -> DetectionBackend:
    """Create a detection backend by name.

    Supported names: ``template`` (default OpenCV matching) and ``onnx``
    (ONNX Runtime YOLO-style model).
    """

    if name == "template":
        return TemplateBackend()
    if name == "onnx":
        if not model_path:
            raise ValueError("ONNX backend requires a model path (--model).")
        return OnnxYoloBackend(
            model_path=model_path,
            names=names,
            confidence=confidence,
            iou_threshold=iou_threshold,
            input_size=input_size,
        )
    raise ValueError(f"Unknown backend: {name}")
