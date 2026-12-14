"""Draw detection boxes and labels on a shelf image."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .models import Detection

PALETTE: List[tuple[int, int, int]] = [
    (255, 160, 80),
    (90, 190, 120),
    (220, 130, 60),
    (90, 90, 220),
    (150, 100, 180),
    (110, 170, 80),
]


def annotate(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Return a copy of ``image`` with detection boxes and labels drawn."""

    canvas = image.copy()
    for index, detection in enumerate(detections):
        color = PALETTE[index % len(PALETTE)]
        x, y, w, h = detection.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        label = f"{detection.sku_id}  {detection.score:.2f}"
        cv2.putText(
            canvas,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas
