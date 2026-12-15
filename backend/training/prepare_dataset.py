"""Build a YOLOv8 dataset from ``dataset/images`` + ``dataset/labels``.

Runs both from the console (``training.prepare_dataset.build_dataset``) and from
the command line::

    python backend/training/prepare_dataset.py --val-ratio 0.2
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

_BACKEND_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(_BACKEND_DIR), str(_BACKEND_DIR.parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import config  # noqa: E402

CLASSES_FILE_NAME = "classes.txt"


def read_classes(dataset_dir: Path) -> list[str]:
    path = dataset_dir / CLASSES_FILE_NAME
    if path.is_file():
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        names = [name for name in names if name]
        if names:
            return names

    try:
        from database import crud, session_scope
    except ImportError:  # running without the backend package
        return []

    db = session_scope()
    try:
        return [row.sku_id for row in crud.list_skus(db)]
    finally:
        db.close()


def validate_labels(
    labels_dir: Path, image_stems: set[str], class_count: int
) -> tuple[list[str], list[str]]:
    """Return ``(problems, usable_stems)`` for the label files on disk."""

    problems: list[str] = []
    usable: list[str] = []
    for path in sorted(labels_dir.glob("*.txt")):
        if path.stem not in image_stems:
            problems.append(f"{path.name}: 没有同名图片，已忽略")
            continue
        lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
        lines = [parts for parts in lines if parts]
        if not lines:
            problems.append(f"{path.name}: 空标注文件，已忽略")
            continue

        valid = True
        for number, parts in enumerate(lines, start=1):
            if len(parts) < 5:
                problems.append(f"{path.name}:{number}: 期望 5 列，实际 {len(parts)} 列")
                valid = False
                continue
            try:
                class_id = int(float(parts[0]))
                coords = [float(value) for value in parts[1:5]]
            except ValueError:
                problems.append(f"{path.name}:{number}: 数值无法解析")
                valid = False
                continue
            if not 0 <= class_id < class_count:
                problems.append(
                    f"{path.name}:{number}: 类别 {class_id} 超出范围 0..{class_count - 1}"
                )
                valid = False
            if any(value < 0.0 or value > 1.0 for value in coords):
                problems.append(f"{path.name}:{number}: 坐标必须在 [0, 1] 内")
                valid = False
        if valid:
            usable.append(path.stem)
    return problems, usable


def build_dataset(
    val_ratio: float = 0.2,
    seed: int = 42,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir or config.DATASET_DIR)
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in config.ALLOWED_EXTENSIONS
    )
    if not images:
        raise ValueError(
            f"{images_dir} 里没有图片：请先在「标注工具」上传图片或从检测记录导入"
        )

    classes = read_classes(dataset_dir)
    if not classes:
        raise ValueError("类别列表为空：请先添加 SKU 或写入 dataset/classes.txt")
    (dataset_dir / CLASSES_FILE_NAME).write_text(
        "\n".join(classes) + "\n", encoding="utf-8"
    )

    image_stems = {path.stem for path in images}
    problems, usable = validate_labels(labels_dir, image_stems, len(classes))
    if not usable:
        raise ValueError(
            "没有可用的标注文件；" + ("；".join(problems[:5]) if problems else "请先标注图片")
        )

    by_stem = {path.stem: path for path in images}
    order = sorted(usable)
    random.Random(seed).shuffle(order)
    val_size = max(1, int(round(len(order) * val_ratio)))
    val_stems = set(order[:val_size])
    train_stems = [stem for stem in order if stem not in val_stems]
    if not train_stems:  # a single labelled image: use it for both splits
        train_stems = [order[0]]

    (dataset_dir / "train.txt").write_text(
        "\n".join(str(by_stem[stem].resolve()) for stem in train_stems) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "val.txt").write_text(
        "\n".join(str(by_stem[stem].resolve()) for stem in sorted(val_stems)) + "\n",
        encoding="utf-8",
    )

    names = ", ".join(f'"{name}"' for name in classes)
    yaml_text = (
        f"path: {dataset_dir.resolve().as_posix()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        f"nc: {len(classes)}\n"
        f"names: [{names}]\n"
    )
    yaml_path = dataset_dir / "dataset.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    return {
        "dataset_yaml": str(yaml_path),
        "classes": classes,
        "train_images": len(train_stems),
        "val_images": len(sorted(val_stems)),
        "labeled_images": len(order),
        "total_images": len(images),
        "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-dir", default=None)
    args = parser.parse_args(argv)

    summary = build_dataset(
        val_ratio=args.val_ratio,
        seed=args.seed,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
    )
    print(f"dataset.yaml : {summary['dataset_yaml']}")
    print(f"classes      : {len(summary['classes'])}")
    print(f"train / val  : {summary['train_images']} / {summary['val_images']}")
    if summary["problems"]:
        print("warnings:")
        for problem in summary["problems"]:
            print(f"  - {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
