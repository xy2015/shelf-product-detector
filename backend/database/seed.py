"""Seed a demo SKU library so a fresh checkout is usable immediately.

The synthetic shelf (six facings, 2x3) is generated locally by
:mod:`shelf_detector.demo_data`; no dataset or model download is involved.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import config
import cv2

from shelf_detector.demo_data import generate_demo

from . import crud

DEMO_DIR = config.DATA_DIR / "demo"
DEMO_REFERENCE_DIR = config.REFERENCE_DIR / "demo"
DEMO_SHELF_PATH = config.IMAGE_DIR / "demo_shelf.jpg"


def ensure_demo_library(db: Any, force: bool = False) -> dict[str, Any]:
    """Create the demo references + shelf image and register six SKUs.

    Returns a summary dict; ``created`` is 0 when the library already had SKUs
    and ``force`` was not requested.
    """

    existing = crud.count_skus(db)
    if existing and not force:
        return {"created": 0, "skipped": True, "shelf": str(DEMO_SHELF_PATH)}

    assets = generate_demo(str(DEMO_DIR))
    DEMO_REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(assets["shelf"], DEMO_SHELF_PATH)

    metadata_path = Path(assets["metadata"])
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    created = 0
    for item in payload["skus"]:
        reference_name = str(item["reference"])
        source = Path(assets["references_dir"]) / reference_name
        target = DEMO_REFERENCE_DIR / reference_name
        shutil.copyfile(source, target)

        image = cv2.imread(str(target), cv2.IMREAD_COLOR)
        aspect = (
            round(image.shape[1] / float(image.shape[0]), 4)
            if image is not None and image.shape[0]
            else None
        )
        relative = f"demo/{reference_name}"
        data = {
            "sku_id": str(item["id"]),
            "name": str(item["name"]),
            "category": "demo",
            "brand": "Synthetic",
            "threshold": float(item.get("threshold", config.DEFAULT_THRESHOLD)),
            "reference_image": relative,
            "expected_aspect_ratio": aspect,
        }
        record = crud.get_sku(db, data["sku_id"])
        if record is None:
            crud.create_sku(db, data)
            created += 1
        else:
            crud.update_sku(db, record, data)

    return {
        "created": created,
        "skipped": False,
        "shelf": str(DEMO_SHELF_PATH),
        "shelf_url": "/uploads/images/demo_shelf.jpg",
        "references": str(DEMO_REFERENCE_DIR),
    }
