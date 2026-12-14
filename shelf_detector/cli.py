"""Command-line interface for the shelf product detector."""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

import cv2

from .annotator import annotate
from .backends import build_backend
from .demo_data import generate_demo
from .models import Report
from .report import save_csv, save_json
from .sku_library import SkuLibrary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shelf-detector",
        description="Local shelf product detection with template-matching or ONNX/YOLO backend.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser(
        "generate-demo", help="Generate a synthetic shelf image and SKU references."
    )
    generate_parser.add_argument("--out", required=True, help="Demo output directory.")

    detect_parser = subparsers.add_parser(
        "detect", help="Detect products in a shelf image."
    )
    detect_parser.add_argument("--image", required=True, help="Shelf image path.")
    detect_parser.add_argument(
        "--sku-dir", required=True, help="Directory containing skus.json and references."
    )
    detect_parser.add_argument(
        "--out-dir", required=True, help="Directory for annotated image and reports."
    )
    detect_parser.add_argument(
        "--backend",
        choices=["template", "onnx"],
        default="template",
        help="Detection backend. template runs offline; onnx requires an ONNX model.",
    )
    detect_parser.add_argument(
        "--model", help="ONNX model path, required when --backend is onnx."
    )
    detect_parser.add_argument(
        "--names",
        help="JSON file mapping model class indexes to SKU IDs, e.g. [\"sku-a\", \"sku-b\"].",
    )
    detect_parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Minimum detection confidence for the ONNX backend.",
    )
    detect_parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.45,
        help="NMS IoU threshold used by the selected backend.",
    )
    return parser


def load_names(names_path: Optional[str]) -> Optional[List[str]]:
    if not names_path:
        return None
    with open(names_path, encoding="utf-8") as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise SystemExit("--names must be a JSON array of SKU ID strings.")
    return names


def command_generate(args: argparse.Namespace) -> None:
    paths = generate_demo(args.out)
    print(f"Shelf image: {paths['shelf']}")
    print(f"SKU metadata: {paths['metadata']}")
    print(f"References: {paths['references_dir']}")


def command_detect(args: argparse.Namespace) -> None:
    library = SkuLibrary.load(os.path.join(args.sku_dir, "skus.json"))
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    names = load_names(args.names)
    try:
        backend = build_backend(
            args.backend,
            model_path=args.model,
            names=names,
            confidence=args.confidence,
            iou_threshold=args.iou_threshold,
        )
    except (FileNotFoundError, ImportError, ValueError) as exc:
        raise SystemExit(str(exc))
    detections = backend.detect(image, library)
    annotated = annotate(image, detections)

    os.makedirs(args.out_dir, exist_ok=True)
    annotated_path = os.path.join(args.out_dir, "annotated.jpg")
    cv2.imwrite(annotated_path, annotated)

    report = Report(
        image=os.path.basename(args.image),
        width=image.shape[1],
        height=image.shape[0],
        detections=detections,
    )
    json_path = os.path.join(args.out_dir, "report.json")
    csv_path = os.path.join(args.out_dir, "report.csv")
    save_json(report, json_path)
    save_csv(report, csv_path)

    print(f"Backend: {args.backend}")
    print(f"Detected {report.detection_count} product(s).")
    for detection in detections:
        print(
            f"- {detection.sku_id} | {detection.sku_name} | "
            f"score={detection.score:.3f} | box={detection.bbox}"
        )
    print(f"Annotated image: {annotated_path}")
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "generate-demo":
        command_generate(args)
    else:
        command_detect(args)


if __name__ == "__main__":
    main()
