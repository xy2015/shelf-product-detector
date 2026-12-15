"""Fine-tune a YOLOv8 model on the annotated shelf dataset.

``ultralytics`` is an optional dependency::

    pip install -r backend/ml-requirements.txt
    python backend/training/train.py --data backend/dataset/dataset.yaml --epochs 50
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(_BACKEND_DIR), str(_BACKEND_DIR.parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(config.DATASET_DIR / "dataset.yaml"))
    parser.add_argument("--model", default=config.BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default=str(config.RUNS_DIR))
    parser.add_argument("--name", default="shelf-detector")
    parser.add_argument("--weights-out", default=str(config.WEIGHTS_DIR / "best.pt"))
    args = parser.parse_args(argv)

    from ultralytics import YOLO  # imported lazily: optional heavy dependency

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.is_file():
        target = Path(args.weights_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best, target)
        print(f"best weights -> {target}")
    print(f"run directory -> {results.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
