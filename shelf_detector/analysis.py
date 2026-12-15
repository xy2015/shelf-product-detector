"""Shelf merchandising analysis: rows, facings, empty spots and neatness.

This module ports the four merchandising checks from the shelf-goods-vi
reference application (facing / stockout / misplace / neatness) onto the demo's
detection model, and fixes three problems of the original implementation:

* the reference app compared every box against a hard-coded aspect ratio of
  ``1.0`` and clustered rows with a hard-coded ``50 px`` tolerance, so results
  changed completely between a 720p and a 4K photo;
* its misplacement check used fixed pixel standard deviations, which fire on any
  SKU that appears on more than one shelf — the normal case for a planogram;
* here every tolerance is expressed relative to the *detected* product size, and
  misplacement is detected as a SKU split into several blocks inside one row, so
  the same configuration is resolution independent and shelf-layout aware.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

import numpy as np

from .config import AnalysisConfig
from .models import (
    AnalysisResult,
    Detection,
    DimensionScore,
    SkuSummary,
    summarize_by_sku,
)

__all__ = ["analyze", "group_rows", "assign_layers", "DIMENSION_ORDER"]

# Order of the four merchandising dimensions; also the order of ``weights``.
DIMENSION_ORDER = ("facing", "stockout", "neatness", "misplace")


def _median(values: Sequence[float], fallback: float) -> float:
    values = [value for value in values if value > 0]
    return float(statistics.median(values)) if values else fallback


def group_rows(
    detections: Sequence[Detection], config: AnalysisConfig | None = None
) -> list[list[Detection]]:
    """Cluster detections into shelf rows, top to bottom.

    Rows are separated by a gap of at least ``row_tolerance_ratio`` times the
    median product height, measured against the running row centre. This keeps
    slightly tilted shelves together while still splitting real shelves apart.
    """

    config = config or AnalysisConfig()
    if not detections:
        return []

    tolerance = config.row_tolerance_ratio * _median(
        [item.h for item in detections], 1.0
    )
    ordered = sorted(detections, key=lambda item: item.center[1])

    rows: list[list[Detection]] = [[ordered[0]]]
    baseline = ordered[0].center[1]
    for detection in ordered[1:]:
        if abs(detection.center[1] - baseline) <= tolerance:
            rows[-1].append(detection)
            baseline = statistics.fmean(item.center[1] for item in rows[-1])
        else:
            rows.append([detection])
            baseline = detection.center[1]

    for row in rows:
        row.sort(key=lambda item: item.center[0])
    return rows


def assign_layers(
    rows: Sequence[Sequence[Detection]],
) -> None:
    """Annotate every detection with a 1-based ``row``/``layer`` index (top down)."""

    for row_index, row in enumerate(rows, start=1):
        for detection in row:
            detection.row = row_index
            detection.layer = row_index


def _status(score: float) -> str:
    if score >= 80:
        return "good"
    if score >= 60:
        return "fair"
    return "poor"


def _grade(total: float) -> str:
    if total >= 90:
        return "A"
    if total >= 75:
        return "B"
    if total >= 60:
        return "C"
    return "D"


def _facing(
    detections: Sequence[Detection],
    expected_aspect: dict[str, float],
    config: AnalysisConfig,
) -> DimensionScore:
    issues: list[dict[str, object]] = []
    for detection in detections:
        reference = expected_aspect.get(detection.sku_id)
        if not reference or reference <= 0:
            reference = _median([item.aspect_ratio for item in detections], 1.0)
        if not reference or reference <= 0:
            continue
        deviation = abs(detection.aspect_ratio - reference) / reference
        if deviation > config.facing_tolerance:
            issues.append(
                {
                    "type": "facing",
                    "sku_id": detection.sku_id,
                    "bbox": detection.xyxy,
                    "expected_aspect": round(reference, 3),
                    "actual_aspect": round(detection.aspect_ratio, 3),
                    "deviation": round(deviation, 3),
                    "severity": "warning",
                }
            )
    score = max(0.0, 100.0 - config.facing_penalty * len(issues))
    return DimensionScore("facing", "Facing", score, _status(score), issues)


def _stockout(
    rows: Sequence[Sequence[Detection]], config: AnalysisConfig
) -> DimensionScore:
    issues: list[dict[str, object]] = []
    widths = [item.w for row in rows for item in row]
    median_width = _median(widths, 0.0)

    for row_index, row in enumerate(rows, start=1):
        if len(row) < 2 or median_width <= 0:
            continue
        for left, right in zip(row, row[1:], strict=False):
            gap = right.x - left.x2
            if gap <= config.stockout_gap_ratio * median_width:
                continue
            missing = max(1, int(round(gap / median_width)))
            issues.append(
                {
                    "type": "stockout",
                    "row": row_index,
                    "bbox": [
                        left.x2,
                        min(left.y, right.y),
                        right.x,
                        max(left.y2, right.y2),
                    ],
                    "gap_px": int(gap),
                    "estimated_missing_facings": missing,
                    "severity": "warning",
                }
            )

    score = max(0.0, 100.0 - config.stockout_penalty * len(issues))
    return DimensionScore("stockout", "Stockout", score, _status(score), issues)


def _neatness(
    rows: Sequence[Sequence[Detection]], config: AnalysisConfig
) -> DimensionScore:
    issues: list[dict[str, object]] = []
    heights = [item.h for row in rows for item in row]
    median_height = _median(heights, 0.0)

    for row_index, row in enumerate(rows, start=1):
        if len(row) < 2 or median_height <= 0:
            continue

        row_box = [
            min(item.x for item in row),
            min(item.y for item in row),
            max(item.x2 for item in row),
            max(item.y2 for item in row),
        ]

        centres = [item.center[1] for item in row]
        centre_spread = float(np.std(centres)) / median_height
        if centre_spread > config.alignment_tolerance:
            issues.append(
                {
                    "type": "alignment",
                    "row": row_index,
                    "bbox": row_box,
                    "relative_y_std": round(centre_spread, 3),
                    "severity": "warning",
                }
            )

        gaps = [right.x - left.x2 for left, right in zip(row, row[1:], strict=False)]
        if len(gaps) >= 2:
            mean_gap = statistics.fmean(gaps)
            cv = float(np.std(gaps)) / abs(mean_gap) if mean_gap else 0.0
            if mean_gap > 0 and cv > config.spacing_cv_tolerance:
                issues.append(
                    {
                        "type": "spacing",
                        "row": row_index,
                        "bbox": row_box,
                        "spacing_cv": round(cv, 3),
                        "severity": "info",
                    }
                )

        height_spread = float(np.std([item.h for item in row])) / median_height
        if height_spread > config.height_tolerance:
            issues.append(
                {
                    "type": "height",
                    "row": row_index,
                    "bbox": row_box,
                    "relative_height_std": round(height_spread, 3),
                    "severity": "warning",
                }
            )

    score = max(0.0, 100.0 - config.neatness_penalty * len(issues))
    return DimensionScore("neatness", "Neatness", score, _status(score), issues)


def _misplace(
    rows: Sequence[Sequence[Detection]], config: AnalysisConfig
) -> DimensionScore:
    """Flag SKUs that are interleaved with other products inside one row.

    A well-merchandised row groups every SKU into a single contiguous block, so
    one SKU occupying it twice (``A A B A``) means a facing was pushed into the
    wrong place. This replaces the original "spread" heuristic, which used fixed
    pixel standard deviations and therefore fired on any SKU present on more than
    one shelf — the normal case for a real planogram.
    """

    issues: list[dict[str, object]] = []
    for row_index, row in enumerate(rows, start=1):
        blocks: dict[str, int] = {}
        previous = None
        for detection in row:
            if detection.sku_id != previous:
                blocks[detection.sku_id] = blocks.get(detection.sku_id, 0) + 1
            previous = detection.sku_id

        for sku_id, count in blocks.items():
            if count <= config.min_block_facings or count < 2:
                continue
            items = [item for item in row if item.sku_id == sku_id]
            issues.append(
                {
                    "type": "misplace",
                    "row": row_index,
                    "sku_id": sku_id,
                    "blocks": count,
                    "facings": len(items),
                    "bbox": [
                        min(item.x for item in items),
                        min(item.y for item in items),
                        max(item.x2 for item in items),
                        max(item.y2 for item in items),
                    ],
                    "severity": "warning",
                }
            )

    score = max(0.0, 100.0 - config.misplace_penalty * len(issues))
    return DimensionScore("misplace", "Misplacement", score, _status(score), issues)


def analyze(
    detections: Sequence[Detection],
    image_size: tuple[int, int],
    config: AnalysisConfig | None = None,
    expected_aspect: dict[str, float] | None = None,
) -> AnalysisResult:
    """Run all merchandising checks and return the aggregated result.

    ``image_size`` is ``(width, height)``; ``expected_aspect`` maps SKU ids to
    the front-facing width/height ratio taken from the reference crops.
    """

    config = config or AnalysisConfig()
    detections = list(detections)
    warnings: list[str] = []

    rows = group_rows(detections, config)
    assign_layers(rows)

    if len(detections) < 3:
        warnings.append(
            "fewer than three detections: row and neatness scores are indicative only"
        )

    image_w, image_h = image_size
    if image_w <= 0 or image_h <= 0:
        warnings.append(f"invalid image size {image_size!r}; bounds were not checked")
    else:
        outside = [
            item
            for item in detections
            if item.x < 0 or item.y < 0 or item.x2 > image_w or item.y2 > image_h
        ]
        if outside:
            warnings.append(
                f"{len(outside)} detection(s) fall outside the {image_w}x{image_h} image"
            )

    dimensions = {
        "facing": _facing(detections, expected_aspect or {}, config),
        "stockout": _stockout(rows, config),
        "neatness": _neatness(rows, config),
        "misplace": _misplace(rows, config),
    }

    weights = config.weights
    total = sum(
        weight * dimensions[key].score
        for weight, key in zip(weights, DIMENSION_ORDER, strict=False)
    )

    summaries: list[SkuSummary] = summarize_by_sku(detections)
    return AnalysisResult(
        total_score=float(total),
        grade=_grade(total),
        row_count=len(rows),
        layer_count=len(rows),
        dimensions=dimensions,
        sku_summary=summaries,
        warnings=warnings,
    )
