"""Full production-style flow for YOLO image classification.

This script covers dataset preparation, training, evaluation, inference, and export.
It expects an ImageFolder layout for raw data:
  data/raw_cls/<class_name>/*.jpg

It builds a split like:
  data/cls/train/<class_name>/*.jpg
  data/cls/val/<class_name>/*.jpg
  data/cls/test/<class_name>/*.jpg
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path
from typing import Iterable, Tuple

from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _iter_images(folder: Path) -> Iterable[Path]:
    for path in folder.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS and path.is_file():
            yield path


def _safe_copy(src: Path, dst: Path, use_symlinks: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if use_symlinks:
        if dst.exists():
            dst.unlink()
        os.symlink(src, dst)
    else:
        shutil.copy2(src, dst)


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    split: Tuple[float, float, float],
    seed: int,
    use_symlinks: bool,
) -> None:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_dir}")

    train_ratio, val_ratio, test_ratio = split
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    class_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class folders found in {raw_dir}")

    rng = random.Random(seed)

    for class_dir in class_dirs:
        images = list(_iter_images(class_dir))
        if not images:
            continue
        rng.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val

        splits = (
            ("train", images[:n_train]),
            ("val", images[n_train : n_train + n_val]),
            ("test", images[n_train + n_val : n_train + n_val + n_test]),
        )

        for split_name, split_images in splits:
            for img_path in split_images:
                rel_name = img_path.name
                dst = out_dir / split_name / class_dir.name / rel_name
                _safe_copy(img_path, dst, use_symlinks)

    print(f"Prepared dataset in {out_dir}")


def train_model(args: argparse.Namespace) -> None:
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
    )


def validate_model(args: argparse.Namespace) -> None:
    model = YOLO(str(args.weights))
    model.val(data=str(args.data), split=args.split)


def predict_images(args: argparse.Namespace) -> None:
    model = YOLO(str(args.weights))
    results = model.predict(
        source=str(args.source),
        save=True,
        project=str(args.project),
        name=args.name,
        stream=False,
    )

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            f.write("image,top1,top1_conf\n")
            for r in results:
                image_name = Path(r.path).name
                if r.probs is None:
                    f.write(f"{image_name},,\n")
                    continue
                top1 = int(r.probs.top1)
                top1_conf = float(r.probs.top1conf)
                class_name = r.names.get(top1, str(top1))
                f.write(f"{image_name},{class_name},{top1_conf:.4f}\n")
        print(f"Wrote report to {report_path}")


def export_model(args: argparse.Namespace) -> None:
    model = YOLO(str(args.weights))
    model.export(format=args.format)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="YOLO classification full flow: prepare, train, val, predict, export"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Prepare ImageFolder split")
    prep.add_argument("--raw-dir", type=Path, default=Path("data/raw_cls"))
    prep.add_argument("--out-dir", type=Path, default=Path("data/cls"))
    prep.add_argument("--split", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--use-symlinks", action="store_true")
    prep.set_defaults(func=lambda args: prepare_dataset(
        args.raw_dir, args.out_dir, tuple(args.split), args.seed, args.use_symlinks
    ))

    train = sub.add_parser("train", help="Train a classifier")
    train.add_argument("--data", type=Path, default=Path("data/cls"))
    train.add_argument("--model", type=str, default="yolov8n-cls.pt")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--imgsz", type=int, default=224)
    train.add_argument("--batch", type=int, default=32)
    train.add_argument("--device", type=str, default="0")
    train.add_argument("--project", type=Path, default=Path("output"))
    train.add_argument("--name", type=str, default="cls_train")
    train.set_defaults(func=train_model)

    val = sub.add_parser("val", help="Validate a classifier")
    val.add_argument("--data", type=Path, default=Path("data/cls"))
    val.add_argument("--weights", type=Path, default=Path("output/cls_train/weights/best.pt"))
    val.add_argument("--split", type=str, default="val", choices=["val", "test", "train"])
    val.set_defaults(func=validate_model)

    pred = sub.add_parser("predict", help="Run inference on images")
    pred.add_argument("--weights", type=Path, default=Path("output/cls_train/weights/best.pt"))
    pred.add_argument("--source", type=Path, default=Path("photos"))
    pred.add_argument("--project", type=Path, default=Path("output"))
    pred.add_argument("--name", type=str, default="cls_predict")
    pred.add_argument("--report", type=Path, default=Path("output/cls_predict/report.csv"))
    pred.set_defaults(func=predict_images)

    export = sub.add_parser("export", help="Export trained model")
    export.add_argument("--weights", type=Path, default=Path("output/cls_train/weights/best.pt"))
    export.add_argument("--format", type=str, default="onnx")
    export.set_defaults(func=export_model)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
