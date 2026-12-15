"""Draw detection boxes, labels and an optional summary panel.

Two defects of the previous annotator are fixed here:

* colours were assigned by *detection order* (``PALETTE[i % len]``), so the same
  SKU changed colour between runs; they are now derived from the SKU id;
* labels were drawn with a bare ``putText`` at ``y - 8``, which was unreadable
  on light shelves and clipped at the image border.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import cv2
import numpy as np

from .models import AnalysisResult, Detection

PALETTE: list[tuple[int, int, int]] = [
    (80, 160, 255),   # orange
    (120, 200, 110),  # green
    (255, 170, 90),   # blue
    (90, 90, 230),    # red
    (190, 130, 220),  # magenta
    (110, 190, 190),  # teal
    (60, 150, 240),   # amber
    (200, 120, 200),  # violet
    (140, 220, 60),   # lime
    (70, 110, 200),   # brick
]

__all__ = ["annotate", "color_for", "draw_summary"]


def color_for(sku_id: str) -> tuple[int, int, int]:
    """Stable BGR colour for a SKU id."""

    digest = hashlib.md5(sku_id.encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _label(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float,
) -> None:
    """Draw ``text`` above ``(x, y)`` on a filled plate, clamped to the canvas."""

    height, width = canvas.shape[:2]
    thickness = max(1, int(round(scale * 2)))
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    plate_w = text_w + 8
    plate_h = text_h + baseline + 6
    plate_x = min(max(0, x), max(0, width - plate_w))
    plate_y = y - plate_h if y - plate_h >= 0 else y
    plate_y = min(max(0, plate_y), max(0, height - plate_h))

    cv2.rectangle(
        canvas, (plate_x, plate_y), (plate_x + plate_w, plate_y + plate_h), color, -1
    )
    cv2.putText(
        canvas,
        text,
        (plate_x + 4, plate_y + text_h + 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def annotate(
    image: np.ndarray,
    detections: Sequence[Detection],
    analysis: AnalysisResult | None = None,
    show_summary: bool | None = None,
    show_issues: bool = True,
) -> np.ndarray:
    """Return a copy of ``image`` with boxes, labels and optional overlays."""

    canvas = np.asarray(image).copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    height, width = canvas.shape[:2]
    scale = max(0.45, min(0.9, max(height, width) / 2400.0 + 0.4))
    thickness = max(2, int(round(min(height, width) / 400)))

    for detection in detections:
        color = color_for(detection.sku_id)
        cv2.rectangle(
            canvas, (detection.x, detection.y), (detection.x2, detection.y2),
            color, thickness,
        )
        _label(
            canvas,
            f"{detection.sku_id} {detection.score:.2f}",
            detection.x,
            max(0, detection.y - 2),
            color,
            scale,
        )

    if show_issues and analysis is not None:
        stockout = analysis.dimensions.get("stockout")
        if stockout is not None:
            for issue in stockout.issues:
                box = issue.get("bbox")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = (int(round(float(value))) for value in box)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 60, 255), thickness)
                _label(canvas, "empty", x1, max(0, y1 - 2), (60, 60, 255), scale)

    if show_summary is None:
        show_summary = False
    if show_summary and analysis is not None:
        draw_summary(canvas, analysis)

    return canvas


def draw_summary(canvas: np.ndarray, analysis: AnalysisResult) -> None:
    """Draw the SKU facing table and the total score in the top-left corner."""

    lines = [
        f"Shelf score {analysis.total_score:.0f} / 100  ({analysis.grade})",
        f"rows {analysis.row_count}   items "
        f"{sum(item.count for item in analysis.sku_summary)}",
    ]
    for item in analysis.sku_summary[:8]:
        lines.append(f"{item.sku_id:<10} x{item.count}")

    height, width = canvas.shape[:2]
    scale = max(0.4, min(0.7, width / 1800.0 + 0.35))
    thickness = max(1, int(round(scale * 2)))
    sizes = [
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
        for line in lines
    ]
    box_w = max(size[0] for size in sizes) + 16
    line_h = max(size[1] for size in sizes) + 9
    box_h = line_h * len(lines) + 10
    box_w = min(box_w, width)
    box_h = min(box_h, height)

    overlay = canvas[0:box_h, 0:box_w].copy()
    overlay[:] = (32, 32, 32)
    cv2.addWeighted(overlay, 0.72, canvas[0:box_h, 0:box_w], 0.28, 0,
                    canvas[0:box_h, 0:box_w])

    y = 6
    for index, line in enumerate(lines):
        colour = (255, 255, 255) if index < 2 else (215, 215, 215)
        cv2.putText(
            canvas,
            line,
            (8, y + sizes[index][1] + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            colour,
            thickness,
            cv2.LINE_AA,
        )
        y += line_h
