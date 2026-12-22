"""Runtime configuration for the web backend.

Every path is environment-overridable, so the same code runs from a checkout,
from Docker, and from the test suite (which points ``SHELF_DATA_DIR`` at a
temporary directory) without touching the source.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default))).expanduser().resolve()


DATA_DIR = _path("SHELF_DATA_DIR", BASE_DIR)

UPLOAD_DIR = _path("UPLOAD_DIR", DATA_DIR / "uploads")
IMAGE_DIR = UPLOAD_DIR / "images"
RESULT_DIR = UPLOAD_DIR / "results"
REFERENCE_DIR = UPLOAD_DIR / "references"

DATASET_DIR = _path("DATASET_DIR", DATA_DIR / "dataset")
DATASET_IMAGES = DATASET_DIR / "images"
DATASET_LABELS = DATASET_DIR / "labels"

RUNS_DIR = _path("RUNS_DIR", DATA_DIR / "runs")
WEIGHTS_DIR = _path("WEIGHTS_DIR", DATA_DIR / "weights")
EXPORT_DIR = _path("EXPORT_DIR", DATA_DIR / "exports")
TMP_DIR = _path("TMP_DIR", DATA_DIR / "tmp")

for _directory in (
    UPLOAD_DIR,
    IMAGE_DIR,
    RESULT_DIR,
    REFERENCE_DIR,
    DATASET_IMAGES,
    DATASET_LABELS,
    RUNS_DIR,
    WEIGHTS_DIR,
    EXPORT_DIR,
    TMP_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv(
    "DATABASE_URL", f"sqlite:///{(DATA_DIR / 'shelf_detector.db').as_posix()}"
)

# --- detection ---------------------------------------------------------------
DETECTOR_BACKEND = os.getenv("DETECTOR_BACKEND", "template").strip().lower()
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.72"))
SEARCH_THRESHOLD = float(os.getenv("SEARCH_THRESHOLD", "0.4"))
ANALYSIS_ENABLED = _flag("ANALYSIS_ENABLED", True)
SEED_DEMO_ON_STARTUP = _flag("SEED_DEMO_ON_STARTUP", True)

ONNX_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", "").strip()
ONNX_NAMES_PATH = os.getenv("ONNX_NAMES_PATH", "").strip()
ONNX_CONFIDENCE = float(os.getenv("ONNX_CONFIDENCE", "0.35"))

# --- uploads -----------------------------------------------------------------
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
# Pixel cap: a small compressed file can still decode to a huge bitmap
# (decompression bomb), so dimensions are checked from the header first.
MAX_IMAGE_PIXELS = int(float(os.getenv("MAX_IMAGE_MEGAPIXELS", "40")) * 1_000_000)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SUFFIXES = tuple(sorted(ALLOWED_EXTENSIONS))

# --- training ----------------------------------------------------------------
BASE_MODEL = os.getenv("BASE_MODEL", "yolov8n.pt")

# --- server ------------------------------------------------------------------
FRONTEND_DIST = _path("FRONTEND_DIST", REPO_ROOT / "frontend" / "dist")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

SERVICE_NAME = "shelf-product-detector"
