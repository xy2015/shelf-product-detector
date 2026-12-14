"""Export detection results to JSON and CSV files."""

from __future__ import annotations

import csv
import json
import os
from typing import List

from .models import Report

CSV_FIELDS = ["sku_id", "sku_name", "x", "y", "w", "h", "score"]


def save_json(report: Report, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, ensure_ascii=False, indent=2)


def save_csv(report: Report, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for detection in report.detections:
            writer.writerow(
                {
                    "sku_id": detection.sku_id,
                    "sku_name": detection.sku_name,
                    "x": detection.x,
                    "y": detection.y,
                    "w": detection.w,
                    "h": detection.h,
                    "score": f"{detection.score:.6f}",
                }
            )
