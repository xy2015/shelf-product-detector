"""Export detection results to JSON and CSV.

The old CSV writer used plain UTF-8, which Excel on Windows renders as mojibake
for CJK SKU names; files are now written as UTF-8 with BOM. Reports also gained
per-SKU totals, run parameters and processing time so a downstream consumer can
tell two runs apart.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from typing import Any

from .models import Report

CSV_FIELDS = [
    "image",
    "sku_id",
    "sku_name",
    "x",
    "y",
    "w",
    "h",
    "score",
    "center_x",
    "center_y",
    "layer",
]

SUMMARY_FIELDS = ["sku_id", "sku_name", "count", "share", "mean_score", "layers"]

__all__ = [
    "save_json",
    "save_csv",
    "save_summary_csv",
    "save_all",
    "CSV_FIELDS",
    "csv_safe_cell",
]


def csv_safe_cell(value: Any) -> Any:
    """Neutralise spreadsheet formula injection in a CSV cell.

    SKU names/ids are user-controlled; a value starting with ``=``, ``+``,
    ``-``, ``@`` (or a tab/CR before them) is executed as a formula when the
    export is opened in Excel/Sheets. Prefixing an apostrophe keeps it text.
    Non-string cells (numbers) pass through unchanged.
    """

    if not isinstance(value, str) or not value:
        return value
    if value[0] in "\t\r" or value.lstrip(" \t\r")[:1] in ("=", "+", "-", "@", "|"):
        return "'" + value
    return value


def _prepare(path: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    return path


def save_json(report: Report, path: str) -> str:
    """Write the report as UTF-8 JSON and return the path."""

    with open(_prepare(path), "w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, ensure_ascii=False, indent=2)
    return path


def save_csv(report: Report, path: str) -> str:
    """Write one row per detection, UTF-8 with BOM for Excel compatibility."""

    with open(_prepare(path), "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for detection in report.detections:
            center_x, center_y = detection.center
            writer.writerow(
                {
                    "image": csv_safe_cell(report.image),
                    "sku_id": csv_safe_cell(detection.sku_id),
                    "sku_name": csv_safe_cell(detection.sku_name),
                    "x": detection.x,
                    "y": detection.y,
                    "w": detection.w,
                    "h": detection.h,
                    "score": f"{detection.score:.6f}",
                    "center_x": f"{center_x:.1f}",
                    "center_y": f"{center_y:.1f}",
                    "layer": "" if detection.layer is None else detection.layer,
                }
            )
    return path


def save_summary_csv(summary: Sequence[Any], path: str) -> str:
    """Write the per-SKU facing summary."""

    with open(_prepare(path), "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for item in summary:
            writer.writerow(
                {
                    "sku_id": csv_safe_cell(item.sku_id),
                    "sku_name": csv_safe_cell(item.sku_name),
                    "count": item.count,
                    "share": f"{item.share:.4f}",
                    "mean_score": f"{item.mean_score:.4f}",
                    "layers": " ".join(str(layer) for layer in item.layers),
                }
            )
    return path


def save_all(
    report: Report,
    out_dir: str,
    annotated: Any = None,
    annotated_name: str = "annotated.jpg",
) -> dict[str, str]:
    """Write everything for one image and return the produced paths."""

    import cv2

    os.makedirs(out_dir, exist_ok=True)
    paths: dict[str, str] = {}
    if annotated is not None:
        path = os.path.join(out_dir, annotated_name)
        cv2.imwrite(path, annotated)
        paths["annotated"] = path
    paths["json"] = save_json(report, os.path.join(out_dir, "report.json"))
    paths["csv"] = save_csv(report, os.path.join(out_dir, "report.csv"))
    if report.summary:
        paths["summary_csv"] = save_summary_csv(
            report.summary, os.path.join(out_dir, "summary.csv")
        )
    return paths


def load_json(path: str) -> dict[str, Any]:
    """Read a report back (used by ``shelf-detector analyze``)."""

    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def csv_header() -> list[str]:
    """Exposed for tests and downstream tooling."""

    return list(CSV_FIELDS)
