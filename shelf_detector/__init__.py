"""Shelf product detector.

Local shelf product detection: an offline OpenCV template-matching backend, an
optional ONNX/YOLO backend, shelf merchandising analysis, and JSON/CSV reports.

Typical use::

    from shelf_detector import SkuLibrary, TemplateDetector, analyze, annotate

    library = SkuLibrary.load("examples/references/skus.json")
    image = cv2.imread("examples/shelf.jpg")
    detections = TemplateDetector().detect(image, library)
    result = analyze(detections, (image.shape[1], image.shape[0]))

Exports that need OpenCV are loaded lazily (PEP 562): importing this package,
reading ``__version__``, and using the pure data-model / config / analysis
names work in an environment without ``cv2`` installed. Touching a
cv2-backed name there raises an ``ImportError`` that names the missing
dependency instead of failing the whole package import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .analysis import analyze, assign_layers, group_rows
from .config import AnalysisConfig, OnnxConfig, TemplateConfig
from .models import (
    SCHEMA_VERSION,
    AnalysisResult,
    Detection,
    Report,
    Sku,
    SkuSummary,
)

if TYPE_CHECKING:  # pragma: no cover - import-time names for type checkers
    from .annotator import annotate, color_for
    from .backends import available_backends, build_backend
    from .detector import Detector, TemplateDetector, detect_file
    from .geometry import box_iou, box_overlap_small, letterbox, map_box_to_original, nms
    from .report import save_all, save_csv, save_json, save_summary_csv
    from .sku_library import SkuLibrary, SkuLibraryError

__version__ = "0.3.2"

# name -> (submodule, attribute); resolved on first access via __getattr__.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Detector": (".detector", "Detector"),
    "SkuLibrary": (".sku_library", "SkuLibrary"),
    "SkuLibraryError": (".sku_library", "SkuLibraryError"),
    "TemplateDetector": (".detector", "TemplateDetector"),
    "annotate": (".annotator", "annotate"),
    "available_backends": (".backends", "available_backends"),
    "box_iou": (".geometry", "box_iou"),
    "box_overlap_small": (".geometry", "box_overlap_small"),
    "build_backend": (".backends", "build_backend"),
    "color_for": (".annotator", "color_for"),
    "detect_file": (".detector", "detect_file"),
    "letterbox": (".geometry", "letterbox"),
    "map_box_to_original": (".geometry", "map_box_to_original"),
    "nms": (".geometry", "nms"),
    "save_all": (".report", "save_all"),
    "save_csv": (".report", "save_csv"),
    "save_json": (".report", "save_json"),
    "save_summary_csv": (".report", "save_summary_csv"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    try:
        module = importlib.import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        if exc.name == "cv2":
            raise ImportError(
                f"shelf_detector.{name} requires OpenCV, which is not installed; "
                "install it with: pip install opencv-python-headless"
            ) from exc
        raise
    value = getattr(module, attribute)
    globals()[name] = value  # cache so later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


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
