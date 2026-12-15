"""Detection backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..models import Detection
from ..sku_library import SkuLibrary

__all__ = ["DetectionBackend"]


class DetectionBackend(ABC):
    """Pluggable detection implementation.

    Every backend accepts the same image / library pair and returns
    :class:`~shelf_detector.models.Detection` objects, so the CLI, annotation and
    reporting layers never branch on the backend in use.
    """

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        image: np.ndarray,
        library: SkuLibrary,
        threshold: float | None = None,
    ) -> list[Detection]:
        """Return detections for one shelf image."""

    @property
    def params(self) -> dict[str, Any]:
        """Run parameters echoed into the JSON report."""

        return {"backend": self.name}

    def describe(self) -> str:
        return self.name
