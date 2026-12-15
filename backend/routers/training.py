"""Training pipeline: dataset preparation, ONNX export, YOLO fine-tuning."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import config
from database import crud, get_db
from fastapi import APIRouter, Depends, HTTPException, Query
from models import ExportRequest, PrepareRequest, TrainRequest
from services.jobs import python_executable, read_log, start_job
from sqlalchemy.orm import Session
from training.prepare_dataset import build_dataset, read_classes

router = APIRouter(prefix="/api/training", tags=["Training"])

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
DATASET_YAML = config.DATASET_DIR / "dataset.yaml"


def _ultralytics_available() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def _dataset_counts() -> dict[str, int]:
    images = [
        path
        for path in config.DATASET_IMAGES.iterdir()
        if path.is_file() and path.suffix.lower() in config.ALLOWED_EXTENSIONS
    ]
    labeled = [
        path
        for path in images
        if (config.DATASET_LABELS / f"{path.stem}.txt").is_file()
    ]
    boxes = 0
    for path in labeled:
        boxes += len(
            [
                line
                for line in (config.DATASET_LABELS / f"{path.stem}.txt")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
        )
    return {
        "images": len(images),
        "labeled_images": len(labeled),
        "boxes": boxes,
        "classes": len(read_classes(config.DATASET_DIR)),
    }


@router.get("/status")
def get_status(db: Session = Depends(get_db)) -> dict[str, Any]:
    counts = _dataset_counts()
    weights = config.WEIGHTS_DIR / "best.pt"
    exported = config.EXPORT_DIR / "model.onnx"
    jobs = crud.list_jobs(db, limit=10)
    return {
        **counts,
        "dataset_yaml": str(DATASET_YAML) if DATASET_YAML.is_file() else None,
        "weights": str(weights) if weights.is_file() else None,
        "exported_onnx": str(exported) if exported.is_file() else None,
        "ultralytics": _ultralytics_available(),
        "base_model": config.BASE_MODEL,
        "jobs": [job.to_dict() for job in jobs],
        "running_jobs": sum(1 for job in jobs if job.status == "running"),
    }


@router.post("/prepare")
def prepare_dataset(
    payload: PrepareRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    try:
        summary = build_dataset(val_ratio=payload.val_ratio)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return summary


@router.post("/train")
def start_training(payload: TrainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not _ultralytics_available():
        raise HTTPException(
            status_code=400,
            detail="未安装 ultralytics：请先 pip install -r backend/ml-requirements.txt",
        )
    data_path = Path(payload.data) if payload.data else DATASET_YAML
    if not data_path.is_file():
        raise HTTPException(
            status_code=400, detail="dataset.yaml 不存在：请先点击「生成数据集」"
        )

    argv = [
        python_executable(),
        str(TRAINING_DIR / "train.py"),
        "--data",
        str(data_path),
        "--model",
        payload.model,
        "--epochs",
        str(payload.epochs),
        "--imgsz",
        str(payload.imgsz),
        "--batch",
        str(payload.batch),
        "--device",
        payload.device,
        "--project",
        str(config.RUNS_DIR),
        "--name",
        "shelf-detector",
        "--weights-out",
        str(config.WEIGHTS_DIR / "best.pt"),
    ]
    job = start_job(db, "train", payload.model_dump(), argv)
    return job.to_dict()


@router.post("/export")
def start_export(payload: ExportRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not _ultralytics_available():
        raise HTTPException(
            status_code=400,
            detail="未安装 ultralytics：请先 pip install -r backend/ml-requirements.txt",
        )
    weights = Path(payload.weights) if payload.weights else config.WEIGHTS_DIR / "best.pt"
    if not weights.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"权重不存在：{weights}（先训练，或显式传入 weights 路径）",
        )

    argv = [
        python_executable(),
        str(TRAINING_DIR / "export_onnx.py"),
        "--weights",
        str(weights),
        "--imgsz",
        str(payload.imgsz),
        "--opset",
        str(payload.opset),
        "--out",
        str(config.EXPORT_DIR),
    ]
    job = start_job(db, "export", payload.model_dump(), argv)
    return job.to_dict()


@router.get("/jobs")
def list_jobs(
    limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)
) -> list[dict[str, Any]]:
    return [job.to_dict() for job in crud.list_jobs(db, limit=limit)]


@router.get("/jobs/{job_id}")
def get_job(job_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job.to_dict()


@router.get("/jobs/{job_id}/log")
def get_job_log(
    job_id: int, tail: int = Query(400, ge=20, le=5000), db: Session = Depends(get_db)
) -> dict[str, Any]:
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {
        "id": job.id,
        "status": job.status,
        "returncode": job.returncode,
        "log": read_log(job.log_path, tail=tail),
    }
