"""Measure detector latency, throughput and scale robustness.

    python benchmarks/benchmark.py                 # default suite
    python benchmarks/benchmark.py --repeats 10    # more stable numbers
    python benchmarks/benchmark.py --json out.json # machine-readable results

Everything runs offline on generated images, so the numbers are comparable
across machines without shipping a dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shelf_detector.config import TemplateConfig  # noqa: E402
from shelf_detector.demo_data import PRODUCTS, generate_demo  # noqa: E402
from shelf_detector.detector import TemplateDetector  # noqa: E402
from shelf_detector.sku_library import SkuLibrary  # noqa: E402

SKU_IDS = [str(product["id"]) for product in PRODUCTS]


def timed(detector: TemplateDetector, image, library, repeats: int) -> dict[str, float]:
    """Return best/median/mean latency in milliseconds plus the detection count."""

    detector.detect(image, library)  # warm up caches
    samples: list[float] = []
    detections = 0
    for _ in range(repeats):
        started = time.perf_counter()
        detections = len(detector.detect(image, library))
        samples.append((time.perf_counter() - started) * 1000.0)
    return {
        "detections": detections,
        "best_ms": round(min(samples), 1),
        "median_ms": round(statistics.median(samples), 1),
        "mean_ms": round(statistics.fmean(samples), 1),
    }


def layout(rows: int, cols: int) -> list[list[str]]:
    """Row-major grid of SKU ids, cycling through all references."""

    return [
        [SKU_IDS[(row * cols + col) % len(SKU_IDS)] for col in range(cols)]
        for row in range(rows)
    ]


def build_scenarios(tmp: str) -> dict[str, dict[str, object]]:
    """Generate the demo shelves used by the benchmark."""

    scenarios: dict[str, dict[str, object]] = {}

    for name, rows, cols, gap in (
        ("demo_2x3", 2, 3, 45),
        ("dense_4x5", 4, 5, 12),
        ("wide_2x6", 2, 6, 20),
    ):
        out = os.path.join(tmp, name)
        paths = generate_demo(out, layout=layout(rows, cols), gap_x=gap, gap_y=gap)
        scenarios[name] = {
            "image": cv2.imread(paths["shelf"], cv2.IMREAD_COLOR),
            "library": SkuLibrary.load(paths["metadata"]),
            "facings": rows * cols,
        }

    base = scenarios["demo_2x3"]
    for scale in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
        image = base["image"]
        if scale != 1.0:
            image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
        scenarios[f"scale_x{scale:g}"] = {
            "image": image,
            "library": base["library"],
            "facings": 6,
        }

    return scenarios


def run(repeats: int) -> dict[str, object]:
    config = TemplateConfig()
    detector = TemplateDetector(config)
    results: dict[str, object] = {
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "config": {
            "scales": list(config.effective_scales),
            "refine_factors": list(config.effective_refine),
            "search_max_dim": config.search_max_dim,
            "verify_max_dim": config.verify_max_dim,
            "search_threshold": config.search_threshold,
            "candidate_margin": config.candidate_margin,
            "max_candidates_per_sku": config.max_candidates_per_sku,
        },
        "repeats": repeats,
        "scenarios": [],
    }

    with tempfile.TemporaryDirectory() as tmp:
        scenarios = build_scenarios(tmp)
        for name, scenario in scenarios.items():
            image = scenario["image"]
            entry = {
                "name": name,
                "size": f"{image.shape[1]}x{image.shape[0]}",
                "facings": scenario["facings"],
                **timed(detector, image, scenario["library"], repeats),
            }
            results["scenarios"].append(entry)

    # Batch throughput: reuse one detector and one library, as the CLI does.
    demo = next(item for item in results["scenarios"] if item["name"] == "demo_2x3")
    results["throughput"] = {
        "images_per_second": round(1000.0 / demo["median_ms"], 2),
        "ms_per_image": demo["median_ms"],
    }
    return results


def print_report(results: dict[str, object]) -> None:
    env = results["environment"]
    print(
        f"python {env['python']} | opencv {env['opencv']} | numpy {env['numpy']} | "
        f"cpus {env['cpu_count']}"
    )
    config = results["config"]
    print(
        "config: scales="
        + ",".join(f"{value:g}" for value in config["scales"])
        + " refine="
        + ",".join(f"{value:g}" for value in config["refine_factors"])
        + f" search<={config['search_max_dim']} verify<={config['verify_max_dim']}"
        + f" margins={config['candidate_margin']}"
    )
    print()
    header = (
        f"{'scenario':<14}{'size':>12}{'facings':>9}{'found':>7}"
        f"{'best ms':>10}{'median ms':>11}"
    )
    print(header)
    print("-" * len(header))
    for item in results["scenarios"]:
        print(
            f"{item['name']:<14}{item['size']:>12}{item['facings']:>9}"
            f"{item['detections']:>7}{item['best_ms']:>10.1f}{item['median_ms']:>11.1f}"
        )
    print()
    print(f"single-image throughput: {results['throughput']['images_per_second']} img/s")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per scenario")
    parser.add_argument("--json", help="write the results to this path")
    args = parser.parse_args(argv)

    results = run(max(1, args.repeats))
    print_report(results)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(f"written: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
