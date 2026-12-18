"""Shelf product detector.

Local shelf product detection: an offline OpenCV template-matching backend, an
optional ONNX/YOLO backend, shelf merchandising analysis, and JSON/CSV reports.

Typical use::

    from shelf_detector import SkuLibrary, TemplateDetector, analyze, annotate

    library = SkuLibrary.load("examples/references/skus.json")
    image = cv2.imread("examples/shelf.jpg")
    detections = TemplateDetector().detect(image, library)
    result = analyze(detections, (image.shape[1], image.shape[0]))
"""

from __future__ import annotations

from .analysis import analyze, assign_layers, group_rows
from .annotator import annotate, color_for
from .backends import available_backends, build_backend
from .config import AnalysisConfig, OnnxConfig, TemplateConfig
from .detector import Detector, TemplateDetector, detect_file
from .geometry import box_iou, box_overlap_small, letterbox, map_box_to_original, nms
from .models import (
    SCHEMA_VERSION,
    AnalysisResult,
    Detection,
    Report,
    Sku,
    SkuSummary,
)
from .report import save_all, save_csv, save_json, save_summary_csv
from .sku_library import SkuLibrary, SkuLibraryError

__version__ = "0.3.1"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "AnalysisConfig",
    "AnalysisResult",
    "Detection",
    "Detector",
    "OnnxConfig",
    "Report",
    "Sku",
    "SkuLibrary",
    "SkuLibraryError",
    "SkuSummary",
    "TemplateConfig",
    "TemplateDetector",
    "analyze",
    "annotate",
    "assign_layers",
    "available_backends",
    "box_iou",
    "box_overlap_small",
    "build_backend",
    "color_for",
    "detect_file",
    "group_rows",
    "letterbox",
    "map_box_to_original",
    "nms",
    "save_all",
    "save_csv",
    "save_json",
    "save_summary_csv",
]
