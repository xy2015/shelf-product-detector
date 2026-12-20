"""YOLO dataset annotation: browse images, read/write labels, prefill from a record."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import config
import cv2
from database import crud, get_db
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from models import LabelsPayload
from services.files import (
    FileAccessError,
    read_upload_limited,
    safe_join,
    safe_name,
    save_upload,
)
from sqlalchemy.orm import Session

router = APIRouter(prefix="/api/annotate", tags=["Annotation"])

CLASSES_FILE = config.DATASET_DIR / "classes.txt"


def _classes(db: Session) -> list[str]:
    if CLASSES_FILE.is_file():
        names = [
            line.strip()
            for line in CLASSES_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if names:
            return names
    return [row.sku_id for row in crud.list_skus(db)]


def _image_names() -> list[str]:
    return sorted(
        path.name
        for path in config.DATASET_IMAGES.iterdir()
        if path.is_file() and path.suffix.lower() in config.ALLOWED_EXTENSIONS
    )


def _label_path(image_name: str) -> Path:
    return config.DATASET_LABELS / f"{Path(safe_name(image_name)).stem}.txt"


def _read_labels(image_name: str) -> list[dict[str, Any]]:
    path = _label_path(image_name)
    if not path.is_file():
        return []
    boxes: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            boxes.append(
                {
                    "cls": int(float(parts[0])),
                    "cx": float(parts[1]),
                    "cy": float(parts[2]),
                    "w": float(parts[3]),
                    "h": float(parts[4]),
                }
            )
        except ValueError:
            continue
    return boxes


@router.get("/classes")
def get_classes(db: Session = Depends(get_db)) -> dict[str, Any]:
    names = _classes(db)
    return {
        "classes": names,
        "source": "classes.txt" if CLASSES_FILE.is_file() else "skus",
        "count": len(names),
    }


@router.get("/stats")
def get_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    images = _image_names()
    labeled = [name for name in images if _label_path(name).is_file()]
    boxes = sum(len(_read_labels(name)) for name in labeled)
    return {
        "images": len(images),
        "labeled_images": len(labeled),
        "boxes": boxes,
        "classes": len(_classes(db)),
    }


@router.get("/images")
def list_images() -> dict[str, Any]:
    return {"images": _image_names()}


@router.get("/image/{name}")
def get_image(name: str) -> FileResponse:
    try:
        path = safe_join(config.DATASET_IMAGES, name)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(path)


@router.get("/labels/{name}")
def get_labels(name: str) -> dict[str, Any]:
    try:
        safe_name(name)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"boxes": _read_labels(name), "path": str(_label_path(name))}


@router.post("/labels/{name}")
def save_labels(
    name: str, payload: LabelsPayload, db: Session = Depends(get_db)
) -> dict[str, Any]:
    try:
        safe_name(name)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not (config.DATASET_IMAGES / name).is_file():
        raise HTTPException(status_code=404, detail="数据集里没有这张图片")

    classes = _classes(db)
    lines: list[str] = []
    for box in payload.boxes:
        if box.cls >= len(classes):
            raise HTTPException(
                status_code=400,
                detail=f"类别索引 {box.cls} 超出范围（共 {len(classes)} 类）",
            )
        lines.append(
            f"{box.cls} {box.cx:.6f} {box.cy:.6f} {box.w:.6f} {box.h:.6f}"
        )

    path = _label_path(name)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"ok": True, "path": str(path), "count": len(lines)}


@router.post("/upload")
async def upload_dataset_image(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        data = await read_upload_limited(file)
        path = save_upload(data, file.filename, config.DATASET_IMAGES)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="图片无法解码")

    return {
        "name": path.name,
        "url": f"/api/annotate/image/{path.name}",
        "width": image.shape[1],
        "height": image.shape[0],
    }


@router.post("/from-record/{record_id}")
def annotate_from_record(
    record_id: int,
    copy_image: bool = Query(True),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Turn a stored detection into a pre-labelled dataset entry.

    This is the shortest path from "the detector found something" to "the next
    model has training data": the boxes become YOLO labels, so a human only has
    to fix the mistakes instead of drawing every facing.
    """

    record = crud.get_record(db, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在")

    detail = record.detail or {}
    source = Path(record.image_path or "")
    if not source.is_file():
        raise HTTPException(status_code=400, detail="原始图片已被清理，无法生成标注")

    classes = _classes(db)
    name = f"rec{record_id}_{source.name}"
    target = config.DATASET_IMAGES / name
    if copy_image or not target.is_file():
        shutil.copyfile(source, target)

    width = int(detail.get("width") or 0) or cv2.imread(str(target)).shape[1]
    height = int(detail.get("height") or 0) or cv2.imread(str(target)).shape[0]

    boxes: list[dict[str, Any]] = []
    skipped: list[str] = []
    for detection in detail.get("detections", []):
        sku_id = str(detection.get("sku_id", ""))
        if sku_id not in classes:
            skipped.append(sku_id)
            continue
        x, y, w, h = (
            float(detection.get("x", 0)),
            float(detection.get("y", 0)),
            float(detection.get("w", 0)),
            float(detection.get("h", 0)),
        )
        if w <= 1 or h <= 1:
            continue
        boxes.append(
            {
                "cls": classes.index(sku_id),
                "cx": min(max((x + w / 2) / width, 0.0), 1.0),
                "cy": min(max((y + h / 2) / height, 0.0), 1.0),
                "w": min(w / width, 1.0),
                "h": min(h / height, 1.0),
            }
        )

    lines = [
        f"{box['cls']} {box['cx']:.6f} {box['cy']:.6f} {box['w']:.6f} {box['h']:.6f}"
        for box in boxes
    ]
    _label_path(name).write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )

    return {
        "name": name,
        "boxes": len(lines),
        "skipped_classes": sorted(set(skipped)),
        "image_url": f"/api/annotate/image/{name}",
    }


@router.post("/dataset/classes")
def write_classes(names: list[str], db: Session = Depends(get_db)) -> dict[str, Any]:
    """Persist the class order used by labels and dataset.yaml."""

    cleaned = [name.strip() for name in names if name.strip()]
    if not cleaned:
        raise HTTPException(status_code=400, detail="类别列表不能为空")
    if len(set(cleaned)) != len(cleaned):
        raise HTTPException(status_code=400, detail="类别名重复")

    CLASSES_FILE.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    return {"ok": True, "classes": cleaned, "path": str(CLASSES_FILE)}
