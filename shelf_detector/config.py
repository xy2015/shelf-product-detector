"""Configuration objects for detection backends and shelf analysis.

All tunables live here instead of being scattered as magic numbers across the
detector, backends and CLI. Every value is validated on construction so that a
bad CLI flag fails immediately with a readable error instead of producing
silently wrong detections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

# Multi-scale search factors for the coarse scan. A factor is the ratio between
# the product size on the shelf photo and its size in the reference crop, so the
# grid has to absorb both "camera closer/farther" and "different crop tightness".
# Printed packaging carries fine detail (text, barcodes), so normalised
# correlation degrades quickly with scale error: a 5% mismatch already costs ~0.3
# of score. The coarse grid therefore steps by ~15% and every surviving candidate
# is refined to ~6% by ``refine_factors`` before it is accepted.
#
# Measured on the generated demo shelf: this grid finds 6/6 facings for every
# global image scale in 0.55..1.80, while the previous 5-scale grid reached only
# 0.85..1.25 (and 4/6 at its own lower bound).
DEFAULT_SCALES: tuple[float, ...] = (
    0.60, 0.68, 0.78, 0.89, 1.01, 1.15, 1.31, 1.49, 1.70,
)
DEFAULT_REFINE_FACTORS: tuple[float, ...] = (0.94, 1.00, 1.06)


def _check_unit_interval(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")


@dataclass(frozen=True)
class TemplateConfig:
    """Settings for the OpenCV template-matching backend.

    The detector works coarse-to-fine: a cheap grayscale scan runs on a
    downscaled copy of the image, and every surviving candidate is re-scored
    against the colour reference at a higher resolution.
    """

    scales: Sequence[float] = DEFAULT_SCALES
    # Fine factors tried per candidate during verification (relative to the
    # coarse scale that matched), which recovers the score lost to scale error.
    refine_factors: Sequence[float] = DEFAULT_REFINE_FACTORS
    # Longest side used for the coarse grayscale scan. 0 keeps the original size.
    search_max_dim: int = 480
    # Longest side used when verifying a candidate. 0 keeps the original size.
    verify_max_dim: int = 640
    # Coarse gate; lower than the per-SKU acceptance threshold on purpose.
    search_threshold: float = 0.40
    # NMS IoU and small-box overlap limits for duplicate suppression.
    iou_threshold: float = 0.35
    overlap_threshold: float = 0.75
    # Upper bound of coarse peaks kept per SKU before verification.
    max_candidates_per_sku: int = 32
    # Peaks scoring more than this below the best peak of the same SKU are
    # dropped before verification; this keeps the expensive stage short.
    candidate_margin: float = 0.18
    # Minimum distance between two coarse peaks, as a fraction of the template.
    peak_min_distance_ratio: float = 0.5
    # Extra pixels around a candidate when searching for the exact position.
    verify_margin: int = 4
    # A reference whose pixel standard deviation is below this value carries no
    # structure and makes normalised correlation meaningless.
    degenerate_std: float = 1.0
    # Raise on degenerate references instead of silently skipping them.
    strict_templates: bool = True
    # 0 lets OpenCV pick; 1 forces single-threaded execution.
    threads: int = 0

    def __post_init__(self) -> None:
        if not self.scales:
            raise ValueError("scales must not be empty")
        if any(scale <= 0 for scale in self.scales):
            raise ValueError(f"scales must be positive, got {tuple(self.scales)!r}")
        if not self.refine_factors:
            raise ValueError("refine_factors must not be empty")
        if any(not 0.5 <= float(factor) <= 2.0 for factor in self.refine_factors):
            raise ValueError(
                f"refine_factors must stay within [0.5, 2.0], "
                f"got {tuple(self.refine_factors)!r}"
            )
        if self.search_max_dim < 0 or self.verify_max_dim < 0:
            raise ValueError("search_max_dim and verify_max_dim must be >= 0")
        for name in ("search_threshold", "iou_threshold", "overlap_threshold"):
            _check_unit_interval(name, getattr(self, name))
        if not 0.0 < self.peak_min_distance_ratio <= 1.0:
            raise ValueError("peak_min_distance_ratio must be within (0, 1]")
        if self.max_candidates_per_sku < 1:
            raise ValueError("max_candidates_per_sku must be >= 1")
        if self.candidate_margin < 0:
            raise ValueError("candidate_margin must be >= 0")
        if self.verify_margin < 0:
            raise ValueError("verify_margin must be >= 0")
        if self.degenerate_std < 0:
            raise ValueError("degenerate_std must be >= 0")

    @property
    def effective_scales(self) -> tuple[float, ...]:
        """Scales as a tuple, de-duplicated and sorted."""

        return tuple(sorted({round(float(scale), 4) for scale in self.scales}))

    @property
    def effective_refine(self) -> tuple[float, ...]:
        """Refinement factors as a tuple, de-duplicated and sorted."""

        return tuple(sorted({round(float(factor), 4) for factor in self.refine_factors}))


@dataclass(frozen=True)
class OnnxConfig:
    """Settings for the ONNX Runtime backend."""

    confidence: float = 0.35
    iou_threshold: float = 0.45
    overlap_threshold: float = 0.75
    input_size: int = 0  # 0 = read from the model input shape
    pad_value: int = 114
    warmup: bool = True
    providers: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _check_unit_interval("confidence", self.confidence)
        _check_unit_interval("iou_threshold", self.iou_threshold)
        _check_unit_interval("overlap_threshold", self.overlap_threshold)
        if self.input_size < 0:
            raise ValueError("input_size must be >= 0")
        if not 0 <= self.pad_value <= 255:
            raise ValueError("pad_value must be within [0, 255]")


@dataclass(frozen=True)
class AnalysisConfig:
    """Thresholds for the shelf merchandising analysis.

    Every threshold is relative to the detected product size or to the image
    size, so the same configuration works for a 640px crop and a 4000px photo.
    """

    # Detections belong to the same shelf row when their centre Y differs by
    # less than this fraction of the median box height.
    row_tolerance_ratio: float = 0.6
    # Allowed relative deviation between an observed aspect ratio and the
    # reference (front-facing) aspect ratio of that SKU.
    facing_tolerance: float = 0.35
    # A horizontal gap wider than this fraction of the median box width counts
    # as an empty facing.
    stockout_gap_ratio: float = 0.8
    # Row-level neatness: centre Y spread and spacing variation limits.
    alignment_tolerance: float = 0.18
    spacing_cv_tolerance: float = 0.5
    height_tolerance: float = 0.12
    # Misplacement: a SKU that is split into more than one contiguous block
    # inside the same row is interleaved with other products.
    min_block_facings: int = 1
    # Points removed per issue, floored at 0.
    facing_penalty: float = 12.0
    stockout_penalty: float = 18.0
    neatness_penalty: float = 9.0
    misplace_penalty: float = 10.0
    # Weights of facing / stockout / neatness / misplace in the total score.
    weights: tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2)

    def __post_init__(self) -> None:
        for name in (
            "row_tolerance_ratio",
            "facing_tolerance",
            "stockout_gap_ratio",
            "alignment_tolerance",
            "spacing_cv_tolerance",
            "height_tolerance",
        ):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value!r}")
        if self.min_block_facings < 1:
            raise ValueError("min_block_facings must be >= 1")
        if len(self.weights) != 4 or abs(sum(self.weights) - 1.0) > 1e-6:
            raise ValueError("weights must contain four values summing to 1.0")
