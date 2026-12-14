"""Template-matching detection engine with multi-scale search and NMS."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .models import Detection, Sku
from .sku_library import SkuLibrary


def _intersection(
    a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection-over-union for two ``(x, y, w, h)`` boxes."""

    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = _intersection(a, b)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def box_small_box_overlap(
    a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
) -> float:
    """Intersection divided by the smaller box area; tolerant to scale changes."""

    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = _intersection(a, b)
    smaller_area = min(aw * ah, bw * bh)
    return intersection / smaller_area if smaller_area > 0 else 0.0


def nms(detections: List[Detection], iou_threshold: float = 0.35) -> List[Detection]:
    """Remove overlapping duplicate boxes, keeping the highest score first.

    The small-box overlap ratio handles scale variants of the same product:
    matched boxes may differ in size while covering the same object center.
    """

    kept: List[Detection] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        box = detection.bbox
        duplicate = any(
            box_iou(box, old.bbox) > iou_threshold
            or box_small_box_overlap(box, old.bbox) > 0.5
            for old in kept
        )
        if not duplicate:
            kept.append(detection)
    return kept


class Detector:
    """Detect library products in a shelf image using OpenCV template matching."""

    def __init__(
        self,
        scales: Sequence[float] = (0.85, 0.92, 1.0, 1.08, 1.15),
        iou_threshold: float = 0.35,
        max_candidates_per_scale: int = 50,
    ):
        self.scales = tuple(scales)
        self.iou_threshold = iou_threshold
        self.max_candidates = max_candidates_per_scale

    def _match_one_sku(
        self, image: np.ndarray, sku: Sku, reference: np.ndarray
    ) -> List[Detection]:
        candidates: List[Detection] = []
        image_h, image_w = image.shape[:2]

        for scale in self.scales:
            ref_h, ref_w = reference.shape[:2]
            new_w = max(1, int(round(ref_w * scale)))
            new_h = max(1, int(round(ref_h * scale)))
            if new_w > image_w or new_h > image_h:
                continue

            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            resized = cv2.resize(reference, (new_w, new_h), interpolation=interpolation)
            result = cv2.matchTemplate(image, resized, cv2.TM_CCOEFF_NORMED)

            ys, xs = np.where(result >= sku.threshold)
            if len(xs) == 0:
                continue

            scores = result[ys, xs]
            order = np.argsort(scores)[::-1][: self.max_candidates]
            for index in order:
                x = int(xs[index])
                y = int(ys[index])
                score = float(scores[index])
                candidates.append(
                    Detection(
                        sku_id=sku.sku_id,
                        sku_name=sku.name,
                        x=x,
                        y=y,
                        w=new_w,
                        h=new_h,
                        score=score,
                    )
                )

        return nms(candidates, self.iou_threshold)

    def detect(self, image: np.ndarray, library: SkuLibrary) -> List[Detection]:
        """Return all detected products, sorted by confidence descending.

        A final global NMS keeps the highest-scoring reference on each matched
        card, so similar packages do not leave duplicate false boxes behind.
        """

        detections: List[Detection] = []
        for sku in library.skus:
            reference = library.reference_image(sku)
            detections.extend(self._match_one_sku(image, sku, reference))
        return nms(detections, self.iou_threshold)
