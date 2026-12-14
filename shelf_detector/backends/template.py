"""OpenCV template-matching backend."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..detector import Detector
from ..models import Detection
from ..sku_library import SkuLibrary
from .base import DetectionBackend


class TemplateBackend(DetectionBackend):
    """Wrap the existing template-matching :class:`Detector`."""

    def __init__(self, detector: Optional[Detector] = None):
        self.detector = detector or Detector()

    def detect(self, image: np.ndarray, library: SkuLibrary) -> List[Detection]:
        return self.detector.detect(image, library)
