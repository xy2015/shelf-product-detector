"""Image upload endpoint."""

from __future__ import annotations

import config
import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from services.files import FileAccessError, read_upload_limited, save_upload, url_for

router = APIRouter(prefix="/api/upload", tags=["Upload"])


@router.post("/image")
async def upload_image(file: UploadFile = File(...)) -> dict[str, object]:
    """Store one shelf photo and return its absolute path plus public URL."""

    try:
        data = await read_upload_limited(file)
        path = save_upload(data, file.filename, config.IMAGE_DIR)
    except FileAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="图片无法解码，请更换文件")

    height, width = image.shape[:2]
    return {
        "filename": path.name,
        "filepath": str(path),
        "url": url_for(path),
        "size": len(data),
        "width": width,
        "height": height,
    }
