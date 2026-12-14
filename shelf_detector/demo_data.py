"""Generate a synthetic shelf image and matching SKU reference crops.

The demo images are created locally so the repository can be verified without
downloading any dataset or model weights.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import cv2
import numpy as np

PRODUCTS: List[Dict[str, object]] = [
    {"id": "sku-a", "name": "Orange Soda", "color": (60, 150, 230)},
    {"id": "sku-b", "name": "Green Tea", "color": (90, 170, 80)},
    {"id": "sku-c", "name": "Blue Water", "color": (220, 130, 60)},
    {"id": "sku-d", "name": "Red Snack", "color": (70, 70, 200)},
    {"id": "sku-e", "name": "Purple Jam", "color": (170, 90, 130)},
    {"id": "sku-f", "name": "Mint Candy", "color": (120, 170, 80)},
]

CARD_W = 170
CARD_H = 230
COLS = 3
MARGIN_X = 80
MARGIN_TOP = 90
GAP_X = 45
GAP_Y = 40


def generate_demo(out_dir: str) -> Dict[str, str]:
    """Create ``shelf.jpg``, reference crops and ``skus.json`` under ``out_dir``."""

    references_dir = os.path.join(out_dir, "references")
    os.makedirs(references_dir, exist_ok=True)

    width, height = 1200, 780
    shelf = np.full((height, width, 3), 235, dtype=np.uint8)
    metadata: List[Dict[str, object]] = []

    for index, product in enumerate(PRODUCTS):
        row, col = divmod(index, COLS)
        x = MARGIN_X + col * (CARD_W + GAP_X)
        y = MARGIN_TOP + row * (CARD_H + GAP_Y)
        color = tuple(int(channel) for channel in product["color"])

        cv2.rectangle(shelf, (x, y), (x + CARD_W, y + CARD_H), color, -1)
        cv2.rectangle(shelf, (x, y), (x + CARD_W, y + 55), (255, 255, 255), -1)
        cv2.putText(
            shelf,
            str(product["id"]).upper(),
            (x + 12, y + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        bottom_color = tuple(max(0, channel - 40) for channel in color)
        cv2.rectangle(
            shelf,
            (x, y + CARD_H - 35),
            (x + CARD_W, y + CARD_H),
            bottom_color,
            -1,
        )

        reference = shelf[y : y + CARD_H, x : x + CARD_W]
        reference_name = f"{product['id']}.png"
        cv2.imwrite(os.path.join(references_dir, reference_name), reference)

        metadata.append(
            {
                "id": product["id"],
                "name": product["name"],
                "reference": reference_name,
                "threshold": 0.70,
            }
        )

    for row in range(2):
        line_y = MARGIN_TOP + row * (CARD_H + GAP_Y) + CARD_H + 12
        cv2.line(shelf, (40, line_y), (width - 40, line_y), (180, 180, 180), 3)

    shelf_path = os.path.join(out_dir, "shelf.jpg")
    cv2.imwrite(shelf_path, shelf)

    metadata_path = os.path.join(references_dir, "skus.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump({"skus": metadata}, handle, ensure_ascii=False, indent=2)

    return {
        "shelf": shelf_path,
        "metadata": metadata_path,
        "references_dir": references_dir,
    }
