from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from lpr.ccpd import iter_images, parse_ccpd_name, paths_from_split, sample_paths, split_paths, yolo_label_from_bbox


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_item(src: Path, out_dir: Path, split: str, prefix: str, cls: int, mode: str) -> bool:
    ann = parse_ccpd_name(src)
    image = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False
    h, w = image.shape[:2]
    dst_name = f"{prefix}_{src.name}"
    img_dst = out_dir / "images" / split / dst_name
    label_dst = out_dir / "labels" / split / f"{Path(dst_name).stem}.txt"
    link_or_copy(src, img_dst, mode)
    label_dst.parent.mkdir(parents=True, exist_ok=True)
    label_dst.write_text(yolo_label_from_bbox(ann.bbox, w, h, cls), encoding="utf-8")
    return True


def collect_green(root: Path) -> tuple[list[Path], list[Path]]:
    if (root / "train").exists():
        train = list(iter_images(root / "train"))
        val = list(iter_images(root / "val")) if (root / "val").exists() else []
        return train, val
    return split_paths(list(iter_images(root)), 0.1, 42)


def collect_blue(blue_dir: Path, val_ratio: float, seed: int, max_train: int, max_val: int) -> tuple[list[Path], list[Path]]:
    split_dir = blue_dir.parent / "splits"
    dataset_root = blue_dir.parent
    train_file = split_dir / "train.txt"
    val_file = split_dir / "val.txt"
    if train_file.exists() and val_file.exists():
        train = paths_from_split(train_file, dataset_root, max_train if max_train > 0 else None)
        val = paths_from_split(val_file, dataset_root, max_val if max_val > 0 else None)
        return train, val
    return split_paths(list(iter_images(blue_dir)), val_ratio, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a YOLO dataset from CCPD2019 blue plates and CCPD2020 green plates.")
    parser.add_argument("--blue-dir", type=Path, default=Path("CCPD2019/ccpd_base"))
    parser.add_argument("--green-dir", type=Path, default=Path("CCPD2020/ccpd_green"))
    parser.add_argument("--out", type=Path, default=Path("runs/datasets/ccpd_yolo"))
    parser.add_argument("--max-blue-train", type=int, default=10000, help="0 means use all blue training images.")
    parser.add_argument("--max-blue-val", type=int, default=5000, help="0 means use all blue validation images.")
    parser.add_argument("--max-green-train", type=int, default=0, help="0 means use all green training images.")
    parser.add_argument("--max-green-val", type=int, default=0, help="0 means use all green validation images.")
    parser.add_argument("--blue-val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-mode", choices=["hardlink", "copy"], default="hardlink")
    args = parser.parse_args()

    blue_train, blue_val = collect_blue(
        args.blue_dir, args.blue_val_ratio, args.seed, args.max_blue_train, args.max_blue_val
    )
    green_train, green_val = collect_green(args.green_dir)

    if not ((args.blue_dir.parent / "splits" / "train.txt").exists()):
        blue_train = sample_paths(blue_train, args.max_blue_train, args.seed)
        blue_val = sample_paths(blue_val, args.max_blue_val, args.seed + 1)
    green_train = sample_paths(green_train, args.max_green_train, args.seed + 2)
    green_val = sample_paths(green_val, args.max_green_val, args.seed + 3)

    specs = [
        ("train", "blue", 0, blue_train),
        ("val", "blue", 0, blue_val),
        ("train", "green", 1, green_train),
        ("val", "green", 1, green_val),
    ]
    for split, prefix, cls, paths in specs:
        ok = 0
        for i, src in enumerate(paths, 1):
            if write_item(src, args.out, split, prefix, cls, args.image_mode):
                ok += 1
            if i % 2000 == 0:
                print(f"{split}/{prefix}: {i}/{len(paths)} processed")
        print(f"{split}/{prefix}: {ok} images ready")

    data = {
        "path": str(args.out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "blue", 1: "green"},
    }
    yaml_path = args.out / "ccpd_plate.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"YOLO data file: {yaml_path.resolve()}")


if __name__ == "__main__":
    main()
