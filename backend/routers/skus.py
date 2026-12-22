"""SKU library management: list, create, edit, delete, validate, reference upload."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import config
import cv2
from database import crud, get_db
from database.seed import ensure_demo_library
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from models import SkuCreate, SkuUpdate, get_service
from services.files import (
    FileAccessError,
    read_upload_limited,
    resolve_reference_path,
    save_upload,
)
from sqlalchemy.orm import Session

from shelf_detector import Sku, SkuLibrary, SkuLibraryError

router = APIRouter(prefix="/api/skus", tags=["SKU Library"])


def _invalidate() -> None:
    get_service().invalidate()


def _aspect_ratio(path: Any) -> float | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or not image.shape[0]:
        return None
    return round(image.shape[1] / float(image.shape[0]), 4)


def _library(db: Session) -> SkuLibrary:
    return SkuLibrary(
        [
            Sku(
                sku_id=row.sku_id,
                name=row.name,
                reference=row.reference_image,
                threshold=float(row.threshold or config.DEFAULT_THRESHOLD),
                category=row.category or "",
                brand=row.brand or "",
            )
            for row in crud.list_skus(db)
        ],
        str(config.REFERENCE_DIR),
    )


@router.get("")
def list_skus(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return [row.to_dict() for row in crud.list_skus(db)]


@router.get("/validate")
def validate_library(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = crud.list_skus(db)
    if not rows:
        return {"ok": False, "sku_count": 0, "problems": ["SKU 库为空"]}

    try:
        library = _library(db)
        problems = library.validate()
    except SkuLibraryError as exc:
        return {"ok": False, "sku_count": len(rows), "problems": [str(exc)]}

    return {"ok": not problems, "sku_count": len(rows), "problems": problems}


@router.post("/seed-demo")
def seed_demo(db: Session = Depends(get_db)) -> dict[str, Any]:
    summary = ensure_demo_library(db, force=True)
    _invalidate()
    return summary


@router.post("/reference")
async def upload_reference(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a reference crop before the SKU row exists."""

    try:
        data = await read_upload_limited(file)
        path = save_upload(data, file.filename, config.REFERENCE_DIR)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    aspect = _aspect_ratio(path)
    if aspect is None:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="参考图无法解码")
    return {
        "reference_image": path.name,
        "reference_url": f"/uploads/references/{path.name}",
        "expected_aspect_ratio": aspect,
    }


@router.post("")
def create_sku(payload: SkuCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    if crud.get_sku(db, payload.sku_id) is not None:
        raise HTTPException(status_code=409, detail=f"SKU {payload.sku_id} 已存在")

    data = payload.model_dump()
    reference = data.get("reference_image")
    if not reference:
        raise HTTPException(
            status_code=400,
            detail="请先上传参考图（POST /api/skus/reference）再创建 SKU",
        )
    try:
        reference_path = resolve_reference_path(reference)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=f"参考图不存在：{reference}") from exc
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    aspect = _aspect_ratio(reference_path)
    if aspect is None:
        raise HTTPException(status_code=400, detail="参考图无法解码")
    # Store the normalised in-directory relative path, never the raw input.
    data["reference_image"] = reference_path.relative_to(
        config.REFERENCE_DIR.resolve()
    ).as_posix()
    data["expected_aspect_ratio"] = aspect
    record = crud.create_sku(db, data)
    _invalidate()
    return record.to_dict()


@router.post("/{sku_id}/reference")
async def replace_reference(
    sku_id: str, file: UploadFile = File(...), db: Session = Depends(get_db)
) -> dict[str, Any]:
    record = crud.get_sku(db, sku_id)
    if record is None:
        raise HTTPException(status_code=404, detail="SKU 不存在")

    try:
        data = await read_upload_limited(file)
        path = save_upload(data, file.filename, config.REFERENCE_DIR)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    aspect = _aspect_ratio(path)
    if aspect is None:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="参考图无法解码")

    crud.update_sku(
        db,
        record,
        {"reference_image": path.name, "expected_aspect_ratio": aspect},
    )
    _invalidate()
    return record.to_dict()


@router.put("/{sku_id}")
def update_sku(
    sku_id: str, payload: SkuUpdate, db: Session = Depends(get_db)
) -> dict[str, Any]:
    record = crud.get_sku(db, sku_id)
    if record is None:
        raise HTTPException(status_code=404, detail="SKU 不存在")

    data = {key: value for key, value in payload.model_dump().items() if value is not None}
    if not data:
        return record.to_dict()

    crud.update_sku(db, record, data)
    _invalidate()
    return record.to_dict()


@router.delete("/{sku_id}")
def delete_sku(sku_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    record = crud.get_sku(db, sku_id)
    if record is None:
        raise HTTPException(status_code=404, detail="SKU 不存在")

    reference = record.reference_image
    crud.delete_sku(db, record)
    _invalidate()

    still_used = crud.list_skus(db)
    if reference and not any(row.reference_image == reference for row in still_used):
        # A legacy/poisoned row must not turn delete into arbitrary unlink.
        with contextlib.suppress(FileAccessError, FileNotFoundError, OSError):
            resolve_reference_path(reference).unlink(missing_ok=True)

    return {"message": "已删除", "sku_id": sku_id}


@router.post("/{sku_id}/duplicate")
def duplicate_sku(
    sku_id: str, new_sku_id: str, db: Session = Depends(get_db)
) -> dict[str, Any]:
    source = crud.get_sku(db, sku_id)
    if source is None:
        raise HTTPException(status_code=404, detail="SKU 不存在")
    if crud.get_sku(db, new_sku_id) is not None:
        raise HTTPException(status_code=409, detail=f"SKU {new_sku_id} 已存在")

    reference = source.reference_image
    if reference:
        try:
            original = resolve_reference_path(reference)
        except FileAccessError:
            reference = ""  # do not propagate an out-of-directory path
        except FileNotFoundError:
            pass  # keep the stored name, as before, when the file is gone
        else:
            suffix = f"_{uuid.uuid4().hex[:6]}"
            copy = config.REFERENCE_DIR / f"{original.stem}{suffix}{original.suffix}"
            copy.write_bytes(original.read_bytes())
            reference = copy.name

    record = crud.create_sku(
        db,
        {
            "sku_id": new_sku_id,
            "name": source.name,
            "category": source.category,
            "brand": source.brand,
            "threshold": source.threshold,
            "reference_image": reference,
            "retail_price": source.retail_price,
            "width_cm": source.width_cm,
            "height_cm": source.height_cm,
            "expected_aspect_ratio": source.expected_aspect_ratio,
        },
    )
    _invalidate()
    return record.to_dict()
