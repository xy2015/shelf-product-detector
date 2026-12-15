"""Export a trained YOLO checkpoint to ONNX for the ``onnx`` detection backend.

The exported file is copied to ``backend/exports/model.onnx``; point the server at
it with ``ONNX_MODEL_PATH`` (or drop it into ``backend/weights/model.onnx``).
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
    parser.add_argument("--weights", default=str(config.WEIGHTS_DIR / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--out", default=str(config.EXPORT_DIR))
    args = parser.parse_args(argv)

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"weights not found: {weights}", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    model = YOLO(str(weights))
    exported = Path(
        model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, dynamic=False)
    )
    target_dir = Path(args.out)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "model.onnx"
    shutil.copyfile(exported, target)
    print(f"onnx -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
