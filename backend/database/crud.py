"""Database access helpers (thin CRUD layer, one function per use case)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy.orm import Session

from . import models


# --------------------------------------------------------------------- SKUs
def list_skus(db: Session, skip: int = 0, limit: int | None = None) -> list[models.SkuRecord]:
    query = db.query(models.SkuRecord).order_by(models.SkuRecord.id)
    query = query.offset(skip)
    if limit is not None:
        query = query.limit(limit)
    return query.all()


def get_sku(db: Session, sku_id: str) -> models.SkuRecord | None:
    return db.query(models.SkuRecord).filter(models.SkuRecord.sku_id == sku_id).first()


def get_sku_by_pk(db: Session, pk: int) -> models.SkuRecord | None:
    return db.query(models.SkuRecord).filter(models.SkuRecord.id == pk).first()


def create_sku(db: Session, data: dict[str, Any]) -> models.SkuRecord:
    record = models.SkuRecord(**data)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_sku(
    db: Session, record: models.SkuRecord, data: dict[str, Any]
) -> models.SkuRecord:
    for key, value in data.items():
        setattr(record, key, value)
    db.commit()
    db.refresh(record)
    return record


def delete_sku(db: Session, record: models.SkuRecord) -> None:
    db.delete(record)
    db.commit()


def count_skus(db: Session) -> int:
    return db.query(models.SkuRecord).count()


# --------------------------------------------------------- detection records
def create_record(db: Session, data: dict[str, Any]) -> models.DetectionRecord:
    record = models.DetectionRecord(**data)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_record(db: Session, record_id: int) -> models.DetectionRecord | None:
    return (
        db.query(models.DetectionRecord)
        .filter(models.DetectionRecord.id == record_id)
        .first()
    )


def list_records(
    db: Session, skip: int = 0, limit: int = 20
) -> list[models.DetectionRecord]:
    return (
        db.query(models.DetectionRecord)
        .order_by(models.DetectionRecord.created_at.desc(), models.DetectionRecord.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


def delete_record(db: Session, record_id: int) -> models.DetectionRecord | None:
    record = get_record(db, record_id)
    if record is not None:
        db.delete(record)
        db.commit()
    return record


def statistics(db: Session) -> dict[str, Any]:
    """Aggregate dashboard numbers.

    Scores are averaged over every stored record; the SKU facing ranking only
    looks at the most recent 200 records because each detail payload is a JSON
    blob that is cheaper to aggregate in Python than in SQL.
    """

    records = db.query(models.DetectionRecord).all()
    count = len(records)

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 1) if values else 0.0

    today = date.today()
    today_count = sum(
        1
        for record in records
        if record.created_at is not None and record.created_at.date() == today
    )

    dimension_keys = ("facing", "stockout", "neatness", "misplace")
    dimension_scores = {key: [] for key in dimension_keys}
    grade_buckets: dict[str, int] = {}
    for record in records:
        for key in dimension_keys:
            dimension_scores[key].append(float(getattr(record, f"{key}_score") or 0.0))
        grade_buckets[record.grade or "?"] = grade_buckets.get(record.grade or "?", 0) + 1

    recent = sorted(
        records, key=lambda item: item.created_at or datetime.min, reverse=True
    )[:50]

    sku_counter: dict[str, dict[str, Any]] = {}
    for record in recent:
        detail = record.detail or {}
        # ``Report.to_dict`` stores the per-SKU roll-up under "summary"; older
        # rows (and the API payload) call it "sku_summary".
        for item in detail.get("sku_summary") or detail.get("summary") or []:
            sku_id = str(item.get("sku_id", ""))
            if not sku_id:
                continue
            bucket = sku_counter.setdefault(
                sku_id,
                {
                    "sku_id": sku_id,
                    "sku_name": item.get("sku_name", sku_id),
                    "count": 0,
                    "images": 0,
                },
            )
            bucket["count"] += int(item.get("count", 0) or 0)
            bucket["images"] += 1

    top_skus = sorted(sku_counter.values(), key=lambda item: -item["count"])[:8]

    trend = [
        {
            "id": record.id,
            "total_score": round(float(record.total_score or 0.0), 1),
            "grade": record.grade,
            "created_at": record.created_at.isoformat() if record.created_at else None,
        }
        for record in reversed(recent[:12])
    ]

    return {
        "total_detections": count,
        "today_detections": today_count,
        "avg_total_score": _avg([float(record.total_score or 0.0) for record in records]),
        "avg_scores": {key: _avg(values) for key, values in dimension_scores.items()},
        "grade_buckets": grade_buckets,
        "avg_detection_count": round(
            sum(int(record.detection_count or 0) for record in records) / count, 1
        )
        if count
        else 0.0,
        "top_skus": top_skus,
        "trend": trend,
    }


# -------------------------------------------------------------- training jobs
def create_job(
    db: Session,
    kind: str,
    params: dict[str, Any],
    command: str | None = None,
    log_path: str | None = None,
    status: str = "queued",
) -> models.TrainingJob:
    job = models.TrainingJob(
        kind=kind, params=params, command=command, log_path=log_path, status=status
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def update_job(db: Session, job: models.TrainingJob, **fields: Any) -> models.TrainingJob:
    for key, value in fields.items():
        setattr(job, key, value)
    db.commit()
    db.refresh(job)
    return job


def get_job(db: Session, job_id: int) -> models.TrainingJob | None:
    return db.query(models.TrainingJob).filter(models.TrainingJob.id == job_id).first()


def list_jobs(db: Session, limit: int = 20) -> list[models.TrainingJob]:
    return (
        db.query(models.TrainingJob)
        .order_by(models.TrainingJob.created_at.desc(), models.TrainingJob.id.desc())
        .limit(limit)
        .all()
    )
