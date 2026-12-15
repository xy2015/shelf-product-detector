"""Data models shared by detection, analysis, annotation and reporting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class Sku:
    """A reference product in the SKU library."""

    sku_id: str
    name: str
    reference: str
    threshold: float = 0.72
    category: str = ""
    brand: str = ""

    def __post_init__(self) -> None:
        if not self.sku_id:
            raise ValueError("sku_id must not be empty")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(
                f"threshold of SKU {self.sku_id!r} must be within [0, 1], "
                f"got {self.threshold!r}"
            )


@dataclass
class Detection:
    """One detected product bounding box, in original image pixels."""

    sku_id: str
    sku_name: str
    x: int
    y: int
    w: int
    h: int
    score: float
    layer: int | None = None
    row: int | None = None

    @property
    def bbox(self) -> list[int]:
        """``[x, y, w, h]`` — kept for backwards compatibility."""

        return [self.x, self.y, self.w, self.h]

    @property
    def xyxy(self) -> list[int]:
        return [self.x, self.y, self.x + self.w, self.y + self.h]

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def aspect_ratio(self) -> float:
        return self.w / self.h if self.h > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        center_x, center_y = self.center
        return {
            "sku_id": self.sku_id,
            "sku_name": self.sku_name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "score": round(float(self.score), 4),
            "bbox": self.bbox,
            "xyxy": self.xyxy,
            "center": [round(center_x, 1), round(center_y, 1)],
            "layer": self.layer,
            "row": self.row,
        }


@dataclass
class SkuSummary:
    """Aggregated facing counts for one SKU."""

    sku_id: str
    sku_name: str
    count: int
    share: float
    mean_score: float
    layers: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "sku_name": self.sku_name,
            "count": self.count,
            "share": round(self.share, 4),
            "mean_score": round(self.mean_score, 4),
            "layers": list(self.layers),
        }


@dataclass
class DimensionScore:
    """Score of one merchandising dimension (facing, stockout, …)."""

    key: str
    label: str
    score: float
    status: str
    issues: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "score": round(self.score, 1),
            "status": self.status,
            "issue_count": len(self.issues),
            "issues": self.issues,
        }


@dataclass
class AnalysisResult:
    """Shelf merchandising analysis for one image."""

    total_score: float
    grade: str
    row_count: int
    layer_count: int
    dimensions: dict[str, DimensionScore]
    sku_summary: list[SkuSummary]
    warnings: list[str] = field(default_factory=list)

    @property
    def scores(self) -> dict[str, float]:
        return {key: dim.score for key, dim in self.dimensions.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": round(self.total_score, 1),
            "grade": self.grade,
            "row_count": self.row_count,
            "layer_count": self.layer_count,
            "scores": {key: round(value, 1) for key, value in self.scores.items()},
            "dimensions": {key: dim.to_dict() for key, dim in self.dimensions.items()},
            "sku_summary": [item.to_dict() for item in self.sku_summary],
            "warnings": list(self.warnings),
        }


@dataclass
class Report:
    """Detection result for one shelf image."""

    image: str
    width: int
    height: int
    detections: list[Detection]
    backend: str = "template"
    elapsed_ms: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    analysis: AnalysisResult | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    @property
    def summary(self) -> list[SkuSummary]:
        if self.analysis is not None:
            return self.analysis.sku_summary
        return summarize_by_sku(self.detections)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "image": self.image,
            "width": self.width,
            "height": self.height,
            "backend": self.backend,
            "detection_count": self.detection_count,
            "elapsed_ms": round(float(self.elapsed_ms), 1),
            "params": dict(self.params),
            "detections": [detection.to_dict() for detection in self.detections],
            "summary": [item.to_dict() for item in self.summary],
            "warnings": list(self.warnings),
        }
        if self.analysis is not None:
            payload["analysis"] = self.analysis.to_dict()
        return payload


def summarize_by_sku(detections: Sequence[Detection]) -> list[SkuSummary]:
    """Count facings per SKU, ordered by count desc then SKU id."""

    total = len(detections)
    buckets: dict[str, list[Detection]] = {}
    for detection in detections:
        buckets.setdefault(detection.sku_id, []).append(detection)

    summaries: list[SkuSummary] = []
    for sku_id, items in buckets.items():
        layers = sorted({item.layer for item in items if item.layer is not None})
        summaries.append(
            SkuSummary(
                sku_id=sku_id,
                sku_name=items[0].sku_name,
                count=len(items),
                share=len(items) / total if total else 0.0,
                mean_score=sum(item.score for item in items) / len(items),
                layers=layers,
            )
        )
    summaries.sort(key=lambda item: (-item.count, item.sku_id))
    return summaries
