"""Coarse-to-fine template-matching detection engine.

Design notes
------------
The previous engine ran five full-resolution, three-channel
``cv2.matchTemplate`` calls per SKU and then kept the 50 highest *pixels* per
scale. That had three consequences:

* **Slow** — 2.4 s for six SKUs on a 1200x780 image, because correlation cost
  grows with the fourth power of the linear resolution.
* **Duplicated candidates** — neighbouring pixels of one strong match filled the
  candidate list, so the 2nd..Nth facing of the same SKU could be dropped.
* **Colour-blind scoring** — a flat reference produced a near-1.0 plateau over
  the whole shelf, inflating confidence.

The new pipeline is:

1. **Coarse scan** — grayscale, downscaled to ``search_max_dim``, multi-scale
   NCC, and *plateau/local-maximum* extraction instead of a top-N pixel cut.
2. **Per-SKU dedupe** — vectorised NMS over the coarse proposals.
3. **Fine verification** — every surviving candidate is re-matched against the
   *colour* reference at ``verify_max_dim`` inside a small window, which both
   refines the box and supplies the final confidence.
4. **Global NMS** — one class-agnostic pass so similar packages do not leave
   duplicate boxes behind.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .config import TemplateConfig
from .geometry import clamp_box_to_image, local_maxima, nms, nms_boxes, resize_for_search
from .models import Detection, Sku
from .sku_library import SkuLibrary, SkuLibraryError

__all__ = ["TemplateDetector", "Detector", "nms", "detect_file"]


@dataclass(frozen=True)
class _Proposal:
    """One candidate produced by the coarse scan, in search-space pixels."""

    sku_index: int
    x: float
    y: float
    score: float
    scale: float  # effective template scale (scale x search downscale)
    width: int
    height: int


class TemplateDetector:
    """Detect library products in a shelf image using OpenCV template matching."""

    def __init__(
        self,
        config: TemplateConfig | None = None,
        scales: Sequence[float] | None = None,
        iou_threshold: float | None = None,
    ):
        if config is None:
            overrides: dict[str, object] = {}
            if scales is not None:
                overrides["scales"] = tuple(scales)
            if iou_threshold is not None:
                overrides["iou_threshold"] = iou_threshold
            config = TemplateConfig(**overrides)  # type: ignore[arg-type]
        self.config = config
        self.last_warnings: list[str] = []
        self._gray_templates: dict[tuple[str, tuple[int, int], float], np.ndarray] = {}
        self._color_templates: dict[tuple[str, tuple[int, int], float], np.ndarray] = {}
        if config.threads > 0:
            cv2.setNumThreads(int(config.threads))

    # ---------------------------------------------------------------- templates
    def clear_cache(self) -> None:
        """Drop cached resized templates (call after editing reference images)."""

        self._gray_templates.clear()
        self._color_templates.clear()

    def _template(
        self,
        cache: dict[tuple[str, tuple[int, int], float], np.ndarray],
        sku: Sku,
        reference: np.ndarray,
        factor: float,
    ) -> np.ndarray:
        key = (sku.sku_id, reference.shape[:2], round(factor, 4))
        cached = cache.get(key)
        if cached is not None:
            return cached
        width = max(4, int(round(reference.shape[1] * factor)))
        height = max(4, int(round(reference.shape[0] * factor)))
        interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(reference, (width, height), interpolation=interpolation)
        if len(cache) > 512:  # pragma: no cover - defensive bound
            cache.clear()
        cache[key] = resized
        return resized

    # ------------------------------------------------------------------- detect
    def detect(
        self,
        image: np.ndarray,
        library: SkuLibrary,
        threshold: float | None = None,
    ) -> list[Detection]:
        """Return detections sorted by confidence, best first.

        ``threshold`` overrides each SKU's acceptance threshold when given; use
        it for exploratory runs (``0.5``) rather than for production output.
        """

        self.last_warnings = []
        image = self._check_image(image)
        if len(library) == 0:
            raise SkuLibraryError("the SKU library is empty")

        image_h, image_w = image.shape[:2]
        search_image, search_scale = resize_for_search(image, self.config.search_max_dim)
        verify_image, verify_scale = resize_for_search(image, self.config.verify_max_dim)
        search_gray = cv2.cvtColor(search_image, cv2.COLOR_BGR2GRAY)

        proposals = self._coarse_scan(search_gray, library, search_scale)
        if not proposals:
            return []

        candidates = self._verify(
            proposals, search_gray, search_scale, verify_image, verify_scale,
            library, threshold, image_w, image_h,
        )
        if not candidates:
            return []

        boxes = np.asarray([item.box for item in candidates], dtype=np.float32)
        scores = np.asarray([item.score for item in candidates], dtype=np.float32)
        keep = nms_boxes(
            boxes, scores, self.config.iou_threshold, self.config.overlap_threshold
        )
        detections = [candidates[index].detection for index in keep]
        detections.sort(key=lambda item: (-item.score, item.sku_id))
        return detections

    def detect_file(
        self, image_path: str, library: SkuLibrary, threshold: float | None = None
    ) -> list[Detection]:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"image not found: {image_path}")
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode image: {image_path}")
        return self.detect(image, library, threshold)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _check_image(image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("image is None")
        array = np.asarray(image)
        if array.ndim == 2:
            array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 BGR image, got shape {array.shape}")
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        if min(array.shape[:2]) < 8:
            raise ValueError(f"image is too small for detection: {array.shape}")
        return array

    def _reference_gray(self, sku: Sku, library: SkuLibrary) -> np.ndarray:
        reference = library.reference_image(sku)
        spread = float(reference.std())
        if spread < self.config.degenerate_std:
            message = (
                f"SKU {sku.sku_id}: reference image is flat "
                f"(std={spread:.2f}), normalised correlation cannot locate it"
            )
            if self.config.strict_templates:
                raise SkuLibraryError(message)
            self.last_warnings.append(message)
            return np.empty(0, dtype=np.uint8)
        return cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

    def _coarse_scan(
        self, search_gray: np.ndarray, library: SkuLibrary, search_scale: float
    ) -> list[_Proposal]:
        proposals: list[_Proposal] = []
        search_h, search_w = search_gray.shape[:2]

        for index, sku in enumerate(library.skus):
            reference_gray = self._reference_gray(sku, library)
            if reference_gray.size == 0:
                continue

            scored: list[tuple[float, _Proposal]] = []
            for scale in self.config.effective_scales:
                effective = float(scale) * search_scale
                template = self._template(
                    self._gray_templates, sku, reference_gray, effective
                )
                if template.shape[0] >= search_h or template.shape[1] >= search_w:
                    self.last_warnings.append(
                        f"SKU {sku.sku_id}: reference larger than the image at "
                        f"scale {scale:.2f}; skipped"
                    )
                    continue

                result = cv2.matchTemplate(search_gray, template, cv2.TM_CCOEFF_NORMED)
                result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
                min_distance = max(
                    3,
                    int(round(self.config.peak_min_distance_ratio
                              * min(template.shape[:2]))),
                )
                xs, ys, scores = local_maxima(
                    result, self.config.search_threshold, min_distance
                )
                if xs.size == 0:
                    continue

                for xs_i, ys_i, score_i in zip(xs, ys, scores, strict=False):
                    proposal = _Proposal(
                        sku_index=index,
                        x=float(xs_i),
                        y=float(ys_i),
                        score=float(score_i),
                        scale=effective,
                        width=int(template.shape[1]),
                        height=int(template.shape[0]),
                    )
                    scored.append((proposal.score, proposal))

            if not scored:
                continue
            scored.sort(key=lambda item: -item[0])
            # Relative gating: a real facing scores close to the best peak of
            # its own SKU, while background plateaus sit far below. This trims
            # the candidate list (and therefore the verification cost) without
            # touching genuine repeated facings.
            floor = max(
                self.config.search_threshold,
                scored[0][0] - self.config.candidate_margin,
            )
            scored = [item for item in scored if item[0] >= floor]
            scored = scored[: self.config.max_candidates_per_sku]
            boxes = np.asarray(
                [[item.x, item.y, item.width, item.height] for _, item in scored],
                dtype=np.float32,
            )
            scores = np.asarray([score for score, _ in scored], dtype=np.float32)
            keep = nms_boxes(
                boxes, scores, self.config.iou_threshold, self.config.overlap_threshold
            )
            proposals.extend(scored[position][1] for position in keep)

        return proposals

    def _verify(
        self,
        proposals: Sequence[_Proposal],
        search_gray: np.ndarray,
        search_scale: float,
        verify_image: np.ndarray,
        verify_scale: float,
        library: SkuLibrary,
        threshold: float | None,
        image_w: int,
        image_h: int,
    ) -> list[_Candidate]:
        """Refine the scale, then re-score against the colour reference.

        The coarse grid steps by ~8%, which costs up to ~0.3 of correlation
        score. Each candidate therefore gets a cheap grayscale scale refinement
        at search resolution before the single colour verification pass at
        ``verify_max_dim`` decides whether it is a real facing.
        """

        verify_h, verify_w = verify_image.shape[:2]
        position_ratio = verify_scale / search_scale if search_scale else 1.0
        search_h, search_w = search_gray.shape[:2]
        margin = self.config.verify_margin
        candidates: list[_Candidate] = []

        for proposal in proposals:
            sku = library.skus[proposal.sku_index]
            reference = library.reference_image(sku)
            reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

            best_score = -1.0
            best_scale = proposal.scale
            best_x, best_y = proposal.x, proposal.y
            for factor in self.config.effective_refine:
                effective = proposal.scale * factor
                template = self._template(
                    self._gray_templates, sku, reference_gray, effective
                )
                template_w, template_h = template.shape[1], template.shape[0]
                x0 = max(0, int(round(proposal.x)) - margin)
                y0 = max(0, int(round(proposal.y)) - margin)
                x1 = min(search_w, int(round(proposal.x)) + template_w + margin)
                y1 = min(search_h, int(round(proposal.y)) + template_h + margin)
                window = search_gray[y0:y1, x0:x1]
                if window.shape[0] < template_h or window.shape[1] < template_w:
                    continue
                result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
                result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, score, _, location = cv2.minMaxLoc(result)
                if score > best_score:
                    best_score = float(score)
                    best_scale = effective
                    best_x = x0 + location[0]
                    best_y = y0 + location[1]

            if best_score < 0:
                continue

            template_w, template_h = self._template_size(
                reference, best_scale * position_ratio
            )
            template = self._template(
                self._color_templates, sku, reference, best_scale * position_ratio
            )
            base_x = best_x * position_ratio
            base_y = best_y * position_ratio
            x0 = max(0, int(round(base_x)) - margin)
            y0 = max(0, int(round(base_y)) - margin)
            x1 = min(verify_w, int(round(base_x)) + template_w + margin)
            y1 = min(verify_h, int(round(base_y)) + template_h + margin)
            window = verify_image[y0:y1, x0:x1]
            if window.shape[0] < template_h or window.shape[1] < template_w:
                continue

            result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
            result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, best, _, location = cv2.minMaxLoc(result)

            accept = sku.threshold if threshold is None else threshold
            if best < accept:
                continue

            box = clamp_box_to_image(
                (
                    (x0 + location[0]) / verify_scale,
                    (y0 + location[1]) / verify_scale,
                    template_w / verify_scale,
                    template_h / verify_scale,
                ),
                image_w,
                image_h,
            )
            candidates.append(
                _Candidate(
                    box=box,
                    score=float(best),
                    detection=Detection(
                        sku_id=sku.sku_id,
                        sku_name=sku.name,
                        x=box[0],
                        y=box[1],
                        w=box[2],
                        h=box[3],
                        score=float(best),
                    ),
                )
            )

        return candidates

    @staticmethod
    def _template_size(reference: np.ndarray, factor: float) -> tuple[int, int]:
        """Template size ``(width, height)`` for ``factor``, matching ``_template``."""

        width = max(4, int(round(reference.shape[1] * factor)))
        height = max(4, int(round(reference.shape[0] * factor)))
        return width, height


@dataclass(frozen=True)
class _Candidate:
    box: tuple[int, int, int, int]
    score: float
    detection: Detection


# Backwards-compatible alias used by earlier releases and third-party scripts.
Detector = TemplateDetector


def detect_file(
    image_path: str,
    library: SkuLibrary,
    detector: TemplateDetector | None = None,
    threshold: float | None = None,
) -> list[Detection]:
    """Convenience wrapper: detect products in one image file."""

    return (detector or TemplateDetector()).detect_file(image_path, library, threshold)
