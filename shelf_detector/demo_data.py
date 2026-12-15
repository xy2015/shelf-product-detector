"""Generate a synthetic shelf image and matching SKU reference crops.

The demo images are created locally so the repository can be verified without
downloading any dataset or model weights.

Compared with the first version, the synthetic packaging now carries structure
(gradient body, label band, printed stripes, logo and a barcode footer). The old
cards were almost flat colour, which made normalised correlation produce a
plateau of near-1.0 scores across the whole shelf and hid real detector bugs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import cv2
import numpy as np

PRODUCTS: list[dict[str, object]] = [
    {"id": "sku-a", "name": "Orange Soda", "color": (60, 150, 230)},
    {"id": "sku-b", "name": "Green Tea", "color": (90, 170, 80)},
    {"id": "sku-c", "name": "Blue Water", "color": (220, 130, 60)},
    {"id": "sku-d", "name": "Red Snack", "color": (70, 70, 200)},
    {"id": "sku-e", "name": "Purple Jam", "color": (170, 90, 130)},
    {"id": "sku-f", "name": "Mint Candy", "color": (120, 170, 80)},
]

CARD_W = 170
CARD_H = 230
COLUMNS = 3
MARGIN_X = 80
MARGIN_TOP = 90
GAP_X = 45
GAP_Y = 40
SHELF_W = 1200
SHELF_H = 780

__all__ = [
    "PRODUCTS",
    "CARD_W",
    "CARD_H",
    "generate_demo",
    "render_card",
    "default_layout",
]


def render_card(product: dict[str, object], seed: int = 0) -> np.ndarray:
    """Render one synthetic product facing (BGR, ``CARD_W`` x ``CARD_H``)."""

    color = tuple(int(channel) for channel in product["color"])  # type: ignore[index]
    card = np.zeros((CARD_H, CARD_W, 3), dtype=np.uint8)

    # Body: vertical gradient so the card is not a flat colour patch.
    for y in range(CARD_H):
        factor = 0.82 + 0.35 * (y / float(CARD_H))
        card[y, :] = tuple(min(255, int(channel * factor)) for channel in color)

    # Label band with the SKU code.
    cv2.rectangle(card, (0, 0), (CARD_W, 58), (250, 250, 250), -1)
    cv2.rectangle(card, (0, 56), (CARD_W, 58), tuple(int(c * 0.55) for c in color), -1)
    cv2.putText(
        card,
        str(product["id"]).upper(),
        (10, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        tuple(int(c * 0.65) for c in color),
        2,
        cv2.LINE_AA,
    )

    # Printed diagonal stripes.
    stripe = tuple(min(255, int(channel * 1.35) + 20) for channel in color)
    for offset in range(-CARD_H, CARD_W, 58):
        cv2.line(card, (offset, CARD_H), (offset + CARD_H, 58), stripe, 7)

    # Logo disc and product name line.
    cv2.circle(card, (CARD_W // 2, 128), 34, (250, 250, 250), -1)
    cv2.circle(card, (CARD_W // 2, 128), 34, tuple(int(c * 0.5) for c in color), 3)
    cv2.putText(
        card,
        str(product["name"])[:10].upper(),
        (12, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )

    # Barcode footer keeps a high-frequency feature for correlation.
    cv2.rectangle(card, (0, CARD_H - 34), (CARD_W, CARD_H), (245, 245, 245), -1)
    rng = np.random.default_rng(seed)
    x = 10
    while x < CARD_W - 12:
        width = int(rng.integers(2, 5))
        if rng.random() > 0.35:
            cv2.rectangle(card, (x, CARD_H - 27), (x + width, CARD_H - 10), (40, 40, 40), -1)
        x += width + int(rng.integers(1, 3))

    return card


def default_layout(rows: int = 2, cols: int = 3) -> list[list[str]]:
    """Row-major product layout used by the demo shelf."""

    ids = [str(product["id"]) for product in PRODUCTS]
    layout: list[list[str]] = []
    for row in range(rows):
        layout.append([ids[(row * cols + col) % len(ids)] for col in range(cols)])
    return layout


def generate_demo(
    out_dir: str,
    layout: Sequence[Sequence[str]] | None = None,
    gap_x: int = GAP_X,
    gap_y: int = GAP_Y,
    margin_x: int = MARGIN_X,
    margin_top: int = MARGIN_TOP,
    jpeg_quality: int = 95,
    threshold: float = 0.70,
) -> dict[str, str]:
    """Create ``shelf.jpg``, reference crops and ``skus.json`` under ``out_dir``.

    ``layout`` accepts an explicit grid of SKU ids, which is handy for stress
    tests (repeat one SKU twenty times) and for the benchmark script.
    """

    layout = layout or default_layout()
    os.makedirs(out_dir, exist_ok=True)
    references_dir = os.path.join(out_dir, "references")
    os.makedirs(references_dir, exist_ok=True)

    cards: dict[str, np.ndarray] = {}
    metadata: list[dict[str, object]] = []
    for index, product in enumerate(PRODUCTS):
        sku_id = str(product["id"])
        card = render_card(product, seed=index + 1)
        cards[sku_id] = card
        reference_name = f"{sku_id}.png"
        cv2.imwrite(os.path.join(references_dir, reference_name), card)
        metadata.append(
            {
                "id": sku_id,
                "name": product["name"],
                "reference": reference_name,
                "threshold": threshold,
            }
        )

    unknown = sorted({sku for row in layout for sku in row} - set(cards))
    if unknown:
        raise ValueError(f"layout references unknown SKU ids: {', '.join(unknown)}")

    rows = len(layout)
    cols = max(len(row) for row in layout) if rows else 0
    width = margin_x * 2 + cols * CARD_W + max(0, cols - 1) * gap_x
    height = margin_top * 2 + rows * CARD_H + max(0, rows - 1) * gap_y
    shelf = np.full((height, width, 3), 236, dtype=np.uint8)

    # Vertical lighting gradient, like a photo taken under a shelf light.
    gradient = np.linspace(1.04, 0.94, height).reshape(height, 1, 1)
    shelf = np.clip(shelf.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    for row_index, row in enumerate(layout):
        for col_index, sku_id in enumerate(row):
            x = margin_x + col_index * (CARD_W + gap_x)
            y = margin_top + row_index * (CARD_H + gap_y)
            shelf[y : y + CARD_H, x : x + CARD_W] = cards[sku_id]
        line_y = margin_top + row_index * (CARD_H + gap_y) + CARD_H + gap_y // 2
        if line_y < height - 2:
            cv2.line(shelf, (24, line_y), (width - 24, line_y), (178, 178, 178), 3)

    shelf_path = os.path.join(out_dir, "shelf.jpg")
    cv2.imwrite(shelf_path, shelf, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

    metadata_path = os.path.join(references_dir, "skus.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump({"skus": metadata}, handle, ensure_ascii=False, indent=2)

    return {
        "shelf": shelf_path,
        "metadata": metadata_path,
        "references_dir": references_dir,
        "layout": layout,
        "width": width,
        "height": height,
    }
