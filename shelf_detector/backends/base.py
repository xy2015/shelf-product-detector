"""Detection backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from ..models import Detection
from ..sku_library import SkuLibrary


class DetectionBackend(ABC):
    """Pluggable detection implementation.

    The default backend uses OpenCV template matching. An ONNX/YOLO backend can
    implement the same interface so the CLI, annotation and report code remain
    unchanged.
    """

    @abstractmethod
    def detect(self, image: np.ndarray, library: SkuLibrary) -> List[Detection]:
        """Return detections for one shelf image."""
