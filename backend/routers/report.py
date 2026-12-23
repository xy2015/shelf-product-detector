"""Dashboard statistics and report exports."""

from __future__ import annotations

import csv
import json
from typing import Any

import config
from database import crud, get_db
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from shelf_detector import available_backends
from shelf_detector.report import csv_safe_cell

router = APIRouter(prefix="/api/report", tags=["Report"])

RECORD_CSV_FIELDS = [
    "id",
    "created_at",
    "backend",
    "threshold",
    "detection_count",
    "total_score",
    "grade",
    "facing",
    "stockout",
    "neatness",
    "misplace",
    "elapsed_ms",
    "image_url",
    "result_image_url",
]

DETECTION_CSV_FIELDS = [
    "sku_id",
    "sku_name",
    "x",
    "y",
    "w",
    "h",
    "score",
    "aspect_ratio",
    "layer",
    "row",
]


@router.get("/statistics")
def get_statistics(db: Session = Depends(get_db)) -> dict[str, Any]:
    payload = crud.statistics(db)
    payload["sku_count"] = crud.count_skus(db)
    payload["backends"] = available_backends()
    payload["default_backend"] = config.DETECTOR_BACKEND
    return payload


@router.get("/records")
def get_all_records(
    limit: int = Query(200, ge=1, le=1000), db: Session = Depends(get_db)
) -> list[dict[str, Any]]:
    return [record.to_dict() for record in crud.list_records(db, limit=limit)]


def _write_csv(path: Any, header: list[str], rows: list[list[Any]]) -> str:
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([[csv_safe_cell(cell) for cell in row] for row in rows])
    return str(path)


@router.get("/export/records.csv")
def export_records_csv(db: Session = Depends(get_db)) -> FileResponse:
    records = crud.list_records(db, limit=1000)
    rows = [
        [
            record.id,
            record.created_at.isoformat() if record.created_at else "",
            record.backend,
            record.threshold,
            record.detection_count,
            record.total_score,
            record.grade,
            record.facing_score,
            record.stockout_score,
            record.neatness_score,
            record.misplace_score,
            record.elapsed_ms,
            record.image_url,
            record.result_image_url,
        ]
        for record in records
    ]
    target = config.EXPORT_DIR / "detection_records.csv"
    _write_csv(target, RECORD_CSV_FIELDS, rows)
    return FileResponse(target, filename="detection_records.csv", media_type="text/csv")


@router.get("/export/record/{record_id}")
def export_record(
    record_id: int, fmt: str = Query("csv", pattern="^(csv|json)$"), db: Session = Depends(get_db)
) -> FileResponse:
    record = crud.get_record(db, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在")

    detail = record.detail or {}
    if fmt == "json":
        target = config.EXPORT_DIR / f"record_{record_id}.json"
        target.write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return FileResponse(
            target, filename=f"record_{record_id}.json", media_type="application/json"
        )

    rows = []
    for item in detail.get("detections", []):
        rows.append(
            [
                item.get("sku_id", ""),
                item.get("sku_name", ""),
                item.get("x"),
                item.get("y"),
                item.get("w"),
                item.get("h"),
                item.get("score"),
                round(
                    (item.get("w") or 0) / float(item.get("h") or 1),
                    4,
                ),
                item.get("layer"),
                item.get("row"),
            ]
        )
    target = config.EXPORT_DIR / f"record_{record_id}.csv"
    _write_csv(target, DETECTION_CSV_FIELDS, rows)
    return FileResponse(
        target, filename=f"record_{record_id}.csv", media_type="text/csv"
    )
