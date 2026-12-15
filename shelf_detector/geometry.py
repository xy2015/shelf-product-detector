"""Geometry helpers: box maths, NMS, letterbox and peak extraction.

Everything here is pure NumPy/OpenCV and free of domain types, so both backends
and tests can reuse the same, well-tested primitives. The previous implementation
re-computed IoU in Python loops and duplicated the maths in the ONNX backend and
in the JavaScript demo; those copies drifted apart and disagreed on thresholds.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # (x, y, w, h)


def box_iou(a: Box, b: Box) -> float:
    """Intersection-over-union of two ``(x, y, w, h)`` boxes."""

    intersection = intersection_area(a, b)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.0


def intersection_area(a: Box, b: Box) -> int:
    """Overlapping area of two ``(x, y, w, h)`` boxes in pixels."""

    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_overlap_small(a: Box, b: Box) -> float:
    """Intersection divided by the smaller box area.

    Scale variants of the same product produce boxes that differ in size while
    covering the same object, so IoU alone under-reports the duplication.
    """

    intersection = intersection_area(a, b)
    smaller = min(a[2] * a[3], b[2] * b[3])
    return intersection / smaller if smaller > 0 else 0.0


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.35,
    overlap_threshold: float = 0.75,
) -> np.ndarray:
    """Greedy NMS over ``(N, 4)`` xywh arrays; returns kept indices.

    Vectorised per iteration: the previous pure-Python loop needed a second per
    1000 candidates and dominated runtime on dense shelves.
    """

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.shape[0] == 0:
        return np.empty(0, dtype=np.int64)

    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    areas = boxes[:, 2] * boxes[:, 3]

    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        current = order[0]
        keep.append(int(current))
        rest = order[1:]
        if not rest.size:
            break
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[current] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        smaller = np.minimum(areas[current], areas[rest])
        overlap = np.divide(inter, smaller, out=np.zeros_like(inter), where=smaller > 0)
        order = rest[(iou <= iou_threshold) & (overlap <= overlap_threshold)]
    return np.asarray(keep, dtype=np.int64)


def nms(
    detections: Sequence[object],
    iou_threshold: float = 0.35,
    overlap_threshold: float = 0.75,
) -> list[object]:
    """NMS over objects exposing an ``(x, y, w, h)`` ``bbox`` and ``score``.

    Works with :class:`~shelf_detector.models.Detection` without importing it,
    which keeps this module dependency-free and import-cycle free.
    """

    detections = list(detections)
    if not detections:
        return []
    boxes = np.asarray([tuple(item.bbox) for item in detections], dtype=np.float32)
    scores = np.asarray([float(item.score) for item in detections], dtype=np.float32)
    keep = nms_boxes(boxes, scores, iou_threshold, overlap_threshold)
    return [detections[index] for index in keep]


def clamp_box_to_image(box: Box, image_w: int, image_h: int) -> Box:
    """Clip a box to the image while keeping a usable positive size."""

    x, y, w, h = (float(value) for value in box)
    x = min(max(0.0, x), max(0.0, image_w - 1.0))
    y = min(max(0.0, y), max(0.0, image_h - 1.0))
    w = max(1.0, min(float(image_w) - x, w))
    h = max(1.0, min(float(image_h) - y, h))
    return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))


def resize_for_search(image: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is ``max_dim``; returns image and factor.

    ``max_dim <= 0`` (or an already small image) returns the input untouched
    with a factor of ``1.0``. Template matching cost grows with the fourth power
    of the linear scale, so this single step is the main speed lever.
    """

    if max_dim <= 0:
        return image, 1.0
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return image, 1.0
    scale = max_dim / float(longest)
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def letterbox(
    image: np.ndarray, new_shape: int = 640, color: int = 114
) -> tuple[np.ndarray, float, int, int]:
    """Resize with letterbox padding; returns canvas, ratio and pad offsets."""

    image_h, image_w = image.shape[:2]
    if image_h <= 0 or image_w <= 0:
        raise ValueError("letterbox received an empty image")
    ratio = min(new_shape / float(image_h), new_shape / float(image_w))
    new_w = max(1, int(round(image_w * ratio)))
    new_h = max(1, int(round(image_h * ratio)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)
    pad_x = (new_shape - new_w) // 2
    pad_y = (new_shape - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, ratio, pad_x, pad_y


def map_box_to_original(
    cx: float,
    cy: float,
    box_w: float,
    box_h: float,
    ratio: float,
    pad_x: int,
    pad_y: int,
    image_w: int,
    image_h: int,
) -> Box:
    """Map a letterbox-space centre box back to original image pixels."""

    if ratio <= 0:
        raise ValueError("ratio must be > 0")
    x = (cx - box_w / 2.0 - pad_x) / ratio
    y = (cy - box_h / 2.0 - pad_y) / ratio
    return clamp_box_to_image((x, y, box_w / ratio, box_h / ratio), image_w, image_h)


def local_maxima(
    score_map: np.ndarray, threshold: float, min_distance: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xs, ys, scores)`` of plateaus/local maxima above ``threshold``.

    Replaces the old "take the N highest pixels" shortcut, which filled the
    candidate list with neighbours of a single strong match and therefore lost
    the second, third and fourth facing of the same SKU on a shelf.
    """

    score_map = np.asarray(score_map, dtype=np.float32)
    if score_map.size == 0:
        return (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32))

    if min_distance > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (int(min_distance), int(min_distance))
        )
        dilated = cv2.dilate(score_map, kernel)
        mask = (score_map >= threshold) & (score_map >= dilated - 1e-6)
    else:
        mask = score_map >= threshold

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32))
    return xs.astype(np.int64), ys.astype(np.int64), score_map[ys, xs]
