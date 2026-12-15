"""Command-line interface for the shelf product detector."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections.abc import Sequence
from typing import Any

import cv2

from . import __version__
from .analysis import analyze as analyze_detections
from .annotator import annotate
from .backends import available_backends, build_backend
from .config import AnalysisConfig, OnnxConfig, TemplateConfig
from .demo_data import CARD_H, CARD_W, generate_demo
from .models import Detection, Report
from .report import load_json, save_all, save_json
from .sku_library import SkuLibrary, SkuLibraryError

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------- args
def _build_shared_detection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=available_backends(),
        default="template",
        help="detection backend (default: template)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override the per-SKU acceptance threshold, e.g. 0.6 for recall",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help="NMS IoU threshold; defaults depend on the backend",
    )
    parser.add_argument(
        "--scales",
        default=None,
        help="template scales as a comma list, e.g. 0.9,1.0,1.12 (template backend)",
    )
    parser.add_argument(
        "--refine-factors",
        default=None,
        help="per-candidate refinement factors around the coarse scale, "
        "e.g. 0.95,1.0,1.05 (template backend)",
    )
    parser.add_argument(
        "--search-max-dim",
        type=int,
        default=None,
        help="longest side of the coarse grayscale scan, 0 disables downscaling",
    )
    parser.add_argument(
        "--verify-max-dim",
        type=int,
        default=None,
        help="longest side used for candidate verification",
    )
    parser.add_argument(
        "--search-threshold",
        type=float,
        default=None,
        help=(
            "coarse gate for the template backend "
            f"(default {TemplateConfig().search_threshold})"
        ),
    )
    parser.add_argument(
        "--model", help="ONNX model path, required when --backend onnx"
    )
    parser.add_argument(
        "--names",
        help='JSON file mapping model class indexes to SKU ids, e.g. ["sku-a"]',
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="minimum confidence for the ONNX backend",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=0,
        help="ONNX input size; 0 reads it from the model",
    )
    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="skip the merchandising analysis section of the report",
    )
    parser.add_argument(
        "--overlay-summary",
        action="store_true",
        help="draw the SKU facing panel on the annotated image",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shelf-detector",
        description=(
            "Local shelf product detection with an OpenCV template-matching "
            "backend and an optional ONNX/YOLO backend."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    detect = subparsers.add_parser("detect", help="detect products in one image")
    detect.add_argument("--image", required=True, help="shelf image path")
    detect.add_argument(
        "--sku-dir", required=True, help="directory containing skus.json and references"
    )
    detect.add_argument("--out-dir", required=True, help="output directory")
    detect.add_argument(
        "--json", action="store_true", help="print the report JSON to stdout"
    )
    _build_shared_detection_args(detect)

    batch = subparsers.add_parser(
        "batch", help="detect products in every image of a directory"
    )
    batch.add_argument(
        "--images", required=True, help="image directory, file or glob pattern"
    )
    batch.add_argument("--sku-dir", required=True)
    batch.add_argument("--out-dir", required=True)
    batch.add_argument(
        "--recursive", action="store_true", help="walk sub-directories"
    )
    batch.add_argument("--limit", type=int, default=0, help="process at most N images")
    batch.add_argument(
        "--continue-on-error",
        action="store_true",
        help="keep going when one image fails",
    )
    _build_shared_detection_args(batch)

    demo = subparsers.add_parser(
        "demo", aliases=["generate-demo"], help="generate a synthetic demo shelf"
    )
    demo.add_argument("--out", required=True, help="demo output directory")
    demo.add_argument(
        "--layout",
        default=None,
        help='explicit grid, rows separated by ";", e.g. "sku-a,sku-b;sku-c,sku-d"',
    )

    validate = subparsers.add_parser(
        "validate", aliases=["validate-skus"], help="check the SKU library"
    )
    validate.add_argument("--sku-dir", required=True)

    analyze = subparsers.add_parser(
        "analyze", help="re-run the merchandising analysis on a saved report"
    )
    analyze.add_argument("--report", required=True, help="report.json path")
    analyze.add_argument(
        "--out", default=None, help="write the re-analysed report to this path"
    )
    return parser


# ------------------------------------------------------------------------- helpers
def _parse_float_list(value: str | None, flag: str) -> tuple[float, ...] | None:
    if not value:
        return None
    try:
        numbers = tuple(
            float(part) for part in value.replace(";", ",").split(",") if part.strip()
        )
    except ValueError as exc:
        raise SystemExit(f"{flag} must be a comma list of numbers: {exc}") from exc
    if not numbers:
        raise SystemExit(f"{flag} must not be empty")
    return numbers


def parse_scales(value: str | None) -> tuple[float, ...] | None:
    return _parse_float_list(value, "--scales")


def parse_factors(value: str | None) -> tuple[float, ...] | None:
    return _parse_float_list(value, "--refine-factors")


def load_names(names_path: str | None) -> list[str] | None:
    if not names_path:
        return None
    if not os.path.isfile(names_path):
        raise SystemExit(f"--names file not found: {names_path}")
    with open(names_path, encoding="utf-8") as handle:
        names = json.load(handle)
    if isinstance(names, dict):  # tolerate {"0": "sku-a"} style files
        names = [names[key] for key in sorted(names, key=lambda item: int(item))]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise SystemExit("--names must be a JSON array of SKU id strings")
    return names


def _template_config(args: argparse.Namespace) -> TemplateConfig:
    base = args._template_base  # type: ignore[attr-defined]
    updates: dict[str, Any] = {}
    if args.scales:
        updates["scales"] = parse_scales(args.scales)
    if args.refine_factors:
        updates["refine_factors"] = parse_factors(args.refine_factors)
    if args.search_max_dim is not None:
        updates["search_max_dim"] = args.search_max_dim
    if args.verify_max_dim is not None:
        updates["verify_max_dim"] = args.verify_max_dim
    if args.search_threshold is not None:
        updates["search_threshold"] = args.search_threshold
    if args.iou_threshold is not None:
        updates["iou_threshold"] = args.iou_threshold
    return TemplateConfig(**{**base, **updates}) if updates else TemplateConfig(**base)


def make_backend(args: argparse.Namespace):
    names = load_names(args.names)
    if args.backend == "template":
        return build_backend(
            "template", template_config=_template_config(args)
        ), names
    onnx_overrides: dict[str, Any] = {
        "confidence": args.confidence,
        "input_size": args.input_size,
    }
    if args.iou_threshold is not None:
        onnx_overrides["iou_threshold"] = args.iou_threshold
    return (
        build_backend(
            "onnx",
            model_path=args.model,
            names=names,
            onnx_config=OnnxConfig(**onnx_overrides),
        ),
        names,
    )


def _expected_aspects(library: SkuLibrary) -> dict[str, float]:
    aspects: dict[str, float] = {}
    for sku in library.skus:
        aspect = library.expected_aspect(sku)
        if aspect:
            aspects[sku.sku_id] = aspect
    return aspects


def run_one(
    image_path: str,
    library: SkuLibrary,
    backend: Any,
    args: argparse.Namespace,
) -> tuple[Report, Any]:
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {image_path}")

    started = time.perf_counter()
    detections: list[Detection] = backend.detect(image, library, args.threshold)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    analysis = None
    if not args.no_analysis:
        analysis = analyze_detections(
            detections,
            (image.shape[1], image.shape[0]),
            AnalysisConfig(),
            _expected_aspects(library),
        )

    warnings = list(getattr(backend, "warnings", []) or [])
    warnings.extend(getattr(analysis, "warnings", []) or [])

    report = Report(
        image=os.path.basename(image_path),
        width=image.shape[1],
        height=image.shape[0],
        detections=detections,
        backend=getattr(backend, "name", args.backend),
        elapsed_ms=elapsed_ms,
        params=dict(getattr(backend, "params", {})),
        analysis=analysis,
        warnings=warnings,
    )
    annotated = annotate(
        image,
        detections,
        analysis=analysis,
        show_summary=args.overlay_summary or None,
    )
    return report, annotated


# ---------------------------------------------------------------------- commands
def command_generate(args: argparse.Namespace) -> int:
    layout = None
    if args.layout:
        layout = [
            [sku.strip() for sku in row.split(",") if sku.strip()]
            for row in args.layout.split(";")
            if row.strip()
        ]
    paths = generate_demo(args.out, layout=layout)
    print(f"Shelf image: {paths['shelf']}")
    print(f"SKU metadata: {paths['metadata']}")
    print(f"References: {paths['references_dir']}")
    print(f"Size: {paths['width']}x{paths['height']} ({CARD_W}x{CARD_H} per facing)")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    metadata = os.path.join(args.sku_dir, "skus.json")
    try:
        library = SkuLibrary.load(metadata)
    except SkuLibraryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    problems = library.validate()
    print(f"SKUs: {len(library)}")
    for sku_id, name, width, height in library.describe():
        print(f"  {sku_id:<12} {name:<20} {width}x{height}")
    if problems:
        print("\nProblems:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nSKU library OK")
    return 0


def command_detect(args: argparse.Namespace) -> int:
    try:
        library = SkuLibrary.load(os.path.join(args.sku_dir, "skus.json"))
    except SkuLibraryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    problems = [item for item in library.validate() if "no texture" not in item]
    if problems:
        for problem in problems:
            print(f"warning: {problem}", file=sys.stderr)

    try:
        backend, _ = make_backend(args)
        report, annotated = run_one(args.image, library, backend, args)
    except (FileNotFoundError, ValueError, ImportError, SkuLibraryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    paths = save_all(report, args.out_dir, annotated)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    elif not args.quiet:
        print(f"Backend: {backend.describe()}")
        print(
            f"Detected {report.detection_count} product(s) in "
            f"{report.elapsed_ms:.0f} ms"
        )
        for detection in report.detections:
            print(
                f"  {detection.sku_id:<12} {detection.sku_name:<20} "
                f"score={detection.score:.3f} box={detection.bbox}"
            )
        for item in report.summary:
            print(f"  total {item.sku_id:<12} x{item.count} @ {item.mean_score:.3f}")
        if report.analysis is not None:
            print(
                f"Shelf score: {report.analysis.total_score:.1f} "
                f"({report.analysis.grade}) rows={report.analysis.row_count}"
            )
        for warning in report.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(f"Annotated image: {paths['annotated']}")
        print(f"JSON report: {paths['json']}")
        print(f"CSV report: {paths['csv']}")
    return 0


def collect_images(
    target: str, recursive: bool = False, limit: int = 0
) -> list[str]:
    if any(char in target for char in "*?["):
        found = sorted(glob.glob(target, recursive=recursive))
    elif os.path.isdir(target):
        pattern = "**/*" if recursive else "*"
        found = sorted(
            os.path.join(target, name)
            for name in glob.glob(pattern, root_dir=target, recursive=recursive)
            if os.path.isfile(os.path.join(target, name))
        )
    else:
        found = [target]

    images = [
        path
        for path in found
        if os.path.isfile(path) and path.lower().endswith(IMAGE_EXTENSIONS)
    ]
    return images[:limit] if limit > 0 else images


def command_batch(args: argparse.Namespace) -> int:
    images = collect_images(args.images, args.recursive, args.limit)
    if not images:
        print(f"error: no images found in {args.images}", file=sys.stderr)
        return 1
    try:
        library = SkuLibrary.load(os.path.join(args.sku_dir, "skus.json"))
        backend, _ = make_backend(args)
    except (SkuLibraryError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []
    failures = 0
    started = time.perf_counter()

    for index, image_path in enumerate(images, start=1):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        image_out = os.path.join(args.out_dir, stem)
        try:
            report, annotated = run_one(image_path, library, backend, args)
        except Exception as exc:  # noqa: BLE001 - reported per image
            failures += 1
            print(f"[{index}/{len(images)}] {stem}: FAILED ({exc})", file=sys.stderr)
            if not args.continue_on_error:
                return 1
            continue

        paths = save_all(report, image_out, annotated)
        row = {
            "image": report.image,
            "detections": report.detection_count,
            "total_score": (
                round(report.analysis.total_score, 1) if report.analysis else ""
            ),
            "elapsed_ms": round(report.elapsed_ms, 1),
            "report_json": paths["json"],
        }
        rows.append(row)
        if not args.quiet:
            print(
                f"[{index}/{len(images)}] {stem}: {report.detection_count} item(s), "
                f"{report.elapsed_ms:.0f} ms"
            )

    summary_path = os.path.join(args.out_dir, "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "images": len(images),
                "failed": failures,
                "elapsed_s": round(time.perf_counter() - started, 2),
                "results": rows,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    if not args.quiet:
        print(f"Batch summary: {summary_path}")
    return 0 if failures == 0 else 1


def command_analyze(args: argparse.Namespace) -> int:
    data = load_json(args.report)
    detections = [
        Detection(
            sku_id=item["sku_id"],
            sku_name=item.get("sku_name", item["sku_id"]),
            x=int(item["x"]),
            y=int(item["y"]),
            w=int(item["w"]),
            h=int(item["h"]),
            score=float(item.get("score", 0.0)),
        )
        for item in data.get("detections", [])
    ]
    analysis = analyze_detections(
        detections, (int(data["width"]), int(data["height"])), AnalysisConfig()
    )
    print(f"image: {data.get('image')}")
    print(f"items: {len(detections)}  rows: {analysis.row_count}")
    for key, dimension in analysis.dimensions.items():
        print(f"  {key:<9} {dimension.score:5.1f}  ({dimension.status}, "
              f"{len(dimension.issues)} issue(s))")
    print(f"total: {analysis.total_score:.1f} ({analysis.grade})")

    if args.out:
        report = Report(
            image=data.get("image", ""),
            width=int(data["width"]),
            height=int(data["height"]),
            detections=detections,
            backend=data.get("backend", "template"),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            params=data.get("params", {}),
            analysis=analysis,
            warnings=data.get("warnings", []),
        )
        save_json(report, args.out)
        print(f"written: {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Store the untouched template defaults so per-flag overrides stay additive.
    defaults = TemplateConfig()
    args._template_base = {  # type: ignore[attr-defined]
        "scales": defaults.scales,
        "search_max_dim": defaults.search_max_dim,
        "verify_max_dim": defaults.verify_max_dim,
        "search_threshold": defaults.search_threshold,
    }

    # Fail before any image is decoded: a missing model used to surface as an
    # opaque backend error in the middle of a batch run.
    if getattr(args, "backend", None) == "onnx" and not args.model:
        print("error: --backend onnx requires --model PATH", file=sys.stderr)
        return 2
    threshold = getattr(args, "threshold", None)
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        print("error: --threshold must be within [0, 1]", file=sys.stderr)
        return 2

    handlers = {
        "detect": command_detect,
        "batch": command_batch,
        "demo": command_generate,
        "generate-demo": command_generate,
        "validate": command_validate,
        "validate-skus": command_validate,
        "analyze": command_analyze,
    }
    handler = handlers.get(args.command)
    if handler is None:  # pragma: no cover - argparse prevents this
        parser.error(f"unknown command: {args.command}")
        return 2
    return handler(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
