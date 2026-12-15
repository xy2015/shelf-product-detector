"""SQLAlchemy models: SKU library, detection records, training jobs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class SkuRecord(Base):
    """One reference product of the SKU library."""

    __tablename__ = "skus"

    id = Column(Integer, primary_key=True, index=True)
    sku_id = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(120), nullable=False)
    category = Column(String(64), default="")
    brand = Column(String(64), default="")
    threshold = Column(Float, default=0.72)
    reference_image = Column(String(255), nullable=False)
    retail_price = Column(Float, default=0.0)
    width_cm = Column(Float, default=0.0)
    height_cm = Column(Float, default=0.0)
    expected_aspect_ratio = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sku_id": self.sku_id,
            "name": self.name,
            "category": self.category or "",
            "brand": self.brand or "",
            "threshold": self.threshold,
            "reference_image": self.reference_image,
            "reference_url": f"/uploads/references/{self.reference_image}",
            "retail_price": self.retail_price or 0.0,
            "width_cm": self.width_cm or 0.0,
            "height_cm": self.height_cm or 0.0,
            "expected_aspect_ratio": self.expected_aspect_ratio,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class DetectionRecord(Base):
    """One analysed shelf image."""

    __tablename__ = "detection_records"

    id = Column(Integer, primary_key=True, index=True)
    image_path = Column(String(500))
    image_url = Column(String(255))
    result_image_url = Column(String(255))
    backend = Column(String(32), default="template")
    threshold = Column(Float, default=0.72)
    detection_count = Column(Integer, default=0)
    total_score = Column(Float, default=100.0)
    grade = Column(String(2), default="A")
    facing_score = Column(Float, default=100.0)
    stockout_score = Column(Float, default=100.0)
    neatness_score = Column(Float, default=100.0)
    misplace_score = Column(Float, default=100.0)
    elapsed_ms = Column(Float, default=0.0)
    detail = Column(JSON)
    created_at = Column(DateTime, default=datetime.now, index=True)

    def to_dict(self, *, with_detail: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "image_url": self.image_url,
            "result_image_url": self.result_image_url,
            "backend": self.backend,
            "threshold": self.threshold,
            "detection_count": self.detection_count,
            "total_score": round(float(self.total_score or 0.0), 1),
            "grade": self.grade,
            "scores": {
                "facing": round(float(self.facing_score or 0.0), 1),
                "stockout": round(float(self.stockout_score or 0.0), 1),
                "neatness": round(float(self.neatness_score or 0.0), 1),
                "misplace": round(float(self.misplace_score or 0.0), 1),
            },
            "elapsed_ms": round(float(self.elapsed_ms or 0.0), 1),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if with_detail:
            payload["detail"] = self.detail or {}
        return payload


class TrainingJob(Base):
    """A dataset-preparation, export or training run started from the console."""

    __tablename__ = "training_jobs"

    id = Column(Integer, primary_key=True, index=True)
    kind = Column(String(24), nullable=False)
    status = Column(String(16), default="queued", index=True)
    params = Column(JSON)
    command = Column(Text)
    log_path = Column(String(500))
    returncode = Column(Integer, nullable=True)
    message = Column(Text)
    created_at = Column(DateTime, default=datetime.now, index=True)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "params": self.params or {},
            "command": self.command,
            "log_path": self.log_path,
            "returncode": self.returncode,
            "message": self.message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
