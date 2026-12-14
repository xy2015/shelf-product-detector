"""Load SKU metadata and reference product images."""

from __future__ import annotations

import json
import os
from typing import List, Optional

import cv2

from .models import Sku


class SkuLibrary:
    """In-memory SKU library backed by a JSON metadata file and image crops."""

    def __init__(self, skus: List[Sku], root_dir: str):
        self.skus = skus
        self.root_dir = root_dir

    @classmethod
    def load(cls, metadata_path: str) -> "SkuLibrary":
        root_dir = os.path.dirname(os.path.abspath(metadata_path))
        with open(metadata_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)

        skus: List[Sku] = []
        for item in data.get("skus", []):
            skus.append(
                Sku(
                    sku_id=item["id"],
                    name=item["name"],
                    reference=item["reference"],
                    threshold=float(item.get("threshold", 0.72)),
                )
            )
        return cls(skus, root_dir)

    def reference_path(self, sku: Sku) -> str:
        return os.path.join(self.root_dir, sku.reference)

    def reference_image(self, sku: Sku):
        path = self.reference_path(sku)
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Reference image not readable: {path}")
        return image
