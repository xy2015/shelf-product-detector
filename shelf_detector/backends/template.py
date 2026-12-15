"""OpenCV template-matching backend."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import TemplateConfig
from ..detector import TemplateDetector
from ..models import Detection
from ..sku_library import SkuLibrary
from .base import DetectionBackend

__all__ = ["TemplateBackend"]


class TemplateBackend(DetectionBackend):
    """Wrap :class:`~shelf_detector.detector.TemplateDetector` as a backend."""

    name = "template"

    def __init__(
        self,
        detector: TemplateDetector | None = None,
        config: TemplateConfig | None = None,
    ):
        self.detector = detector or TemplateDetector(config)
        self.config = self.detector.config

    def detect(
        self,
        image: np.ndarray,
        library: SkuLibrary,
        threshold: float | None = None,
    ) -> list[Detection]:
        return self.detector.detect(image, library, threshold)

    @property
    def warnings(self) -> list[str]:
        return getattr(self.detector, "last_warnings", [])

    @property
    def params(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "scales": list(self.config.effective_scales),
            "search_max_dim": self.config.search_max_dim,
            "verify_max_dim": self.config.verify_max_dim,
            "search_threshold": self.config.search_threshold,
            "iou_threshold": self.config.iou_threshold,
            "overlap_threshold": self.config.overlap_threshold,
        }

    def describe(self) -> str:
        return (
            f"template (scales={len(self.config.effective_scales)}, "
            f"search<={self.config.search_max_dim}px, "
            f"verify<={self.config.verify_max_dim}px)"
        )
