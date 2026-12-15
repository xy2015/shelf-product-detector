"""Detection service: DB SKU rows -> SkuLibrary -> detections -> analysis.

The service keeps the decoded reference crops and the engine instance alive
between requests. The CLI reloads them per invocation; a web console would pay
that cost on every click, so the cache is keyed by a cheap signature of the SKU
table and invalidated whenever a SKU is edited.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
import cv2
import numpy as np
from database import crud
from sqlalchemy.orm import Session

from shelf_detector import (
    AnalysisConfig,
    Report,
    Sku,
    SkuLibrary,
    TemplateDetector,
    analyze,
    annotate,
    available_backends,
    build_backend,
)

ANALYSIS_CONFIG = AnalysisConfig()


@dataclass
class RunResult:
    """Everything one detection request produces."""

    report: Report
    annotated: np.ndarray


class DetectionService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._library: SkuLibrary | None = None
        self._library_key: tuple[Any, ...] | None = None
        self._template: TemplateDetector | None = None
        self._onnx: Any = None
        self._onnx_key: tuple[Any, ...] | None = None

    # ------------------------------------------------------------- library
    def library(self, db: Session) -> SkuLibrary:
        rows = crud.list_skus(db)
        key = tuple(
            (
                row.id,
                row.sku_id,
                row.name,
                row.reference_image,
                float(row.threshold or config.DEFAULT_THRESHOLD),
                row.updated_at.isoformat() if row.updated_at else "",
            )
            for row in rows
        )
        with self._lock:
            if self._library is None or key != self._library_key:
                skus = [
                    Sku(
                        sku_id=row.sku_id,
                        name=row.name,
                        reference=row.reference_image,
                        threshold=float(row.threshold or config.DEFAULT_THRESHOLD),
                        category=row.category or "",
                        brand=row.brand or "",
                    )
                    for row in rows
                ]
                self._library = SkuLibrary(skus, str(config.REFERENCE_DIR))
                self._library_key = key
            return self._library

    def expected_aspect(self, library: SkuLibrary) -> dict[str, float]:
        aspects: dict[str, float] = {}
        for sku in library:
            aspect = library.expected_aspect(sku)
            if aspect:
                aspects[sku.sku_id] = aspect
        return aspects

    def invalidate(self) -> None:
        """Drop cached reference crops (call after editing the SKU library)."""

        with self._lock:
            self._library = None
            self._library_key = None
            self._onnx = None
            self._onnx_key = None

    # ------------------------------------------------------------- backends
    def template_detector(self) -> TemplateDetector:
        with self._lock:
            if self._template is None:
                self._template = TemplateDetector()
            return self._template

    def onnx_backend(self, library: SkuLibrary) -> Any:
        model_path = config.ONNX_MODEL_PATH
        if not model_path:
            candidate = config.WEIGHTS_DIR / "model.onnx"
            model_path = str(candidate) if candidate.is_file() else ""
        if not model_path or not os.path.isfile(model_path):
            raise RuntimeError(
                "ONNX 后端未配置：请设置 ONNX_MODEL_PATH 或把 model.onnx 放到 backend/weights/"
            )

        names = [sku.sku_id for sku in library]
        if config.ONNX_NAMES_PATH and os.path.isfile(config.ONNX_NAMES_PATH):
            payload = json.loads(
                Path(config.ONNX_NAMES_PATH).read_text(encoding="utf-8")
            )
            names = [str(item) for item in payload]

        key = (model_path, os.path.getmtime(model_path), tuple(names))
        with self._lock:
            if self._onnx is None or key != self._onnx_key:
                self._onnx = build_backend(
                    "onnx",
                    model_path=model_path,
                    names=names,
                    confidence=config.ONNX_CONFIDENCE,
                )
                self._onnx_key = key
            return self._onnx

    def backend(self, name: str | None, library: SkuLibrary) -> Any:
        backend_name = (name or config.DETECTOR_BACKEND or "template").strip().lower()
        if backend_name not in available_backends():
            raise ValueError(
                f"未知检测后端 {backend_name!r}，可用：{', '.join(available_backends())}"
            )
        if backend_name == "onnx":
            return self.onnx_backend(library)
        return self.template_detector()

    # ---------------------------------------------------------------- run
    def run(
        self,
        db: Session,
        image_path: str,
        threshold: float | None = None,
        backend_name: str | None = None,
        with_analysis: bool = True,
    ) -> RunResult:
        library = self.library(db)
        if len(library) == 0:
            raise ValueError("SKU 库为空：请先在 SKU 库页面添加参考商品")

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法解码图片：{image_path}")
        height, width = image.shape[:2]

        backend = self.backend(backend_name, library)
        started = time.perf_counter()
        detections = backend.detect(image, library, threshold)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        analysis = None
        if with_analysis and config.ANALYSIS_ENABLED:
            analysis = analyze(
                detections,
                (width, height),
                ANALYSIS_CONFIG,
                self.expected_aspect(library),
            )

        canvas = annotate(image, detections, analysis)
        warnings = list(getattr(backend, "last_warnings", []) or [])
        report = Report(
            image=os.path.basename(image_path),
            width=width,
            height=height,
            detections=detections,
            backend=getattr(backend, "name", "template"),
            elapsed_ms=elapsed_ms,
            params=dict(getattr(backend, "params", {})),
            analysis=analysis,
            warnings=warnings,
        )
        return RunResult(report=report, annotated=canvas)


_service: DetectionService | None = None


def get_service() -> DetectionService:
    global _service
    if _service is None:
        _service = DetectionService()
    return _service


def reset_service() -> None:
    """Drop the cached service (used by tests)."""

    global _service
    _service = None
