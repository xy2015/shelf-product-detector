"""Detection endpoints: run, history, records and the built-in demo."""

from __future__ import annotations

import time
import uuid
from typing import Any

import config
import cv2
from database import crud, get_db
from database.seed import DEMO_SHELF_PATH, ensure_demo_library
from fastapi import APIRouter, Depends, HTTPException, Query
from models import DetectRequest, get_service
from services.files import FileAccessError, resolve_image_path, url_for
from sqlalchemy.orm import Session

from shelf_detector import available_backends

router = APIRouter(prefix="/api/detection", tags=["Detection"])


def _save_annotated(image: Any) -> str:
    name = f"result_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.jpg"
    target = config.RESULT_DIR / name
    cv2.imwrite(str(target), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return url_for(target) or ""


def _run_and_store(
    db: Session,
    image_path: str,
    req: DetectRequest,
) -> dict[str, Any]:
    service = get_service()
    result = service.run(
        db,
        str(image_path),
        threshold=req.threshold,
        backend_name=req.backend,
        with_analysis=req.with_analysis,
    )
    report = result.report
    payload = report.to_dict()
    analysis = payload.get("analysis") or {}
    scores = analysis.get("scores", {})

    result_url = _save_annotated(result.annotated) if req.save_result else None

    record = crud.create_record(
        db,
        {
            "image_path": str(image_path),
            "image_url": url_for(image_path) or "",
            "result_image_url": result_url or "",
            "backend": report.backend,
            "threshold": float(
                req.threshold
                if req.threshold is not None
                else config.DEFAULT_THRESHOLD
            ),
            "detection_count": report.detection_count,
            "total_score": float(analysis.get("total_score", 0.0)),
            "grade": str(analysis.get("grade", "-")),
            "facing_score": float(scores.get("facing", 0.0)),
            "stockout_score": float(scores.get("stockout", 0.0)),
            "neatness_score": float(scores.get("neatness", 0.0)),
            "misplace_score": float(scores.get("misplace", 0.0)),
            "elapsed_ms": report.elapsed_ms,
            "detail": payload,
        },
    )

    return {
        "record_id": record.id,
        "image_url": record.image_url,
        "result_image_url": record.result_image_url,
        "backend": record.backend,
        "threshold": record.threshold,
        "elapsed_ms": round(report.elapsed_ms, 1),
        "detection_count": record.detection_count,
        "total_score": round(float(record.total_score), 1),
        "grade": record.grade,
        "scores": scores,
        "dimensions": analysis.get("dimensions", {}),
        "row_count": analysis.get("row_count", 0),
        "layer_count": analysis.get("layer_count", 0),
        "sku_summary": payload.get("summary", []),
        "detections": payload.get("detections", []),
        "warnings": payload.get("warnings", []),
        "params": payload.get("params", {}),
    }


@router.post("/run")
def run_detection(req: DetectRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        image_path = resolve_image_path(req.image_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"图片不存在：{exc}") from exc
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return _run_and_store(db, str(image_path), req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/demo")
def run_demo(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Run the detector on the synthetic shelf shipped with the project."""

    ensure_demo_library(db)
    if not DEMO_SHELF_PATH.is_file():
        raise HTTPException(status_code=500, detail="演示图片生成失败")
    request = DetectRequest(image_path=str(DEMO_SHELF_PATH))
    return _run_and_store(db, str(DEMO_SHELF_PATH), request)


@router.get("/backends")
def list_backends() -> dict[str, Any]:
    return {
        "backends": available_backends(),
        "default": config.DETECTOR_BACKEND,
        "onnx_model": config.ONNX_MODEL_PATH or None,
    }


@router.get("/history")
def get_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    return [record.to_dict() for record in crud.list_records(db, skip=skip, limit=limit)]


@router.get("/record/{record_id}")
def get_record(record_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    record = crud.get_record(db, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    return record.to_dict(with_detail=True)


@router.delete("/record/{record_id}")
def delete_record(record_id: int, db: Session = Depends(get_db)) -> dict[str, str]:
    record = crud.delete_record(db, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    return {"message": "已删除"}
