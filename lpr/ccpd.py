from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


PROVINCES = [
    "\u7696", "\u6caa", "\u6d25", "\u6e1d", "\u5180", "\u664b", "\u8499", "\u8fbd", "\u5409", "\u9ed1",
    "\u82cf", "\u6d59", "\u4eac", "\u95fd", "\u8d63", "\u9c81", "\u8c6b", "\u9102", "\u6e58", "\u7ca4",
    "\u6842", "\u743c", "\u5ddd", "\u8d35", "\u4e91", "\u85cf", "\u9655", "\u7518", "\u9752", "\u5b81",
    "\u65b0",
]

LETTERS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
]

ADS = LETTERS + [str(i) for i in range(10)]
PLATE_CHARS = PROVINCES + LETTERS + [str(i) for i in range(10)]


@dataclass(frozen=True)
class CCPDAnnotation:
    image_path: Path
    bbox: tuple[int, int, int, int]
    points: list[tuple[int, int]]
    plate: str


def parse_ccpd_name(image_path: str | Path) -> CCPDAnnotation:
    path = Path(image_path)
    stem = path.stem
    parts = stem.split("-")
    if len(parts) < 5:
        raise ValueError(f"Not a CCPD filename: {path.name}")

    left_top, right_bottom = parts[2].split("_")
    x1, y1 = (int(v) for v in left_top.split("&"))
    x2, y2 = (int(v) for v in right_bottom.split("&"))

    points = []
    for token in parts[3].split("_"):
        x, y = (int(v) for v in token.split("&"))
        points.append((x, y))

    label_indices = [int(v) for v in parts[4].split("_")]
    plate = decode_ccpd_label(label_indices)
    return CCPDAnnotation(path, (x1, y1, x2, y2), points, plate)


def decode_ccpd_label(indices: Sequence[int]) -> str:
    chars: list[str] = []
    for pos, idx in enumerate(indices):
        table = PROVINCES if pos == 0 else LETTERS if pos == 1 else ADS
        chars.append(table[idx] if idx < len(table) else "?")
    return "".join(chars)


def iter_images(folder: str | Path) -> Iterable[Path]:
    folder = Path(folder)
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        yield from folder.glob(suffix)


def paths_from_split(split_file: str | Path, dataset_root: str | Path, limit: int | None = None) -> list[Path]:
    split_file = Path(split_file)
    dataset_root = Path(dataset_root)
    paths: list[Path] = []
    with split_file.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            rel = line.strip().replace("\\", "/")
            if not rel:
                continue
            path = dataset_root.joinpath(*rel.split("/"))
            if path.exists():
                paths.append(path)
            if limit and limit > 0 and len(paths) >= limit:
                break
    return paths


def sample_paths(paths: Sequence[Path], limit: int | None, seed: int) -> list[Path]:
    paths = list(paths)
    if not limit or limit <= 0 or limit >= len(paths):
        return paths
    rng = random.Random(seed)
    return rng.sample(paths, limit)


def split_paths(paths: Sequence[Path], val_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    paths = list(paths)
    rng = random.Random(seed)
    rng.shuffle(paths)
    val_count = max(1, int(len(paths) * val_ratio)) if paths else 0
    return paths[val_count:], paths[:val_count]


def yolo_label_from_bbox(bbox: tuple[int, int, int, int], width: int, height: int, cls: int) -> str:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = max(1, x2 - x1) / width
    bh = max(1, y2 - y1) / height
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def crop_plate(image: np.ndarray, ann: CCPDAnnotation, out_w: int = 160, out_h: int = 48) -> np.ndarray:
    if len(ann.points) >= 4:
        pts = np.asarray(ann.points[:4], dtype=np.float32)
        ordered = order_points(pts)
        target = np.asarray(
            [[out_w - 1, out_h - 1], [0, out_h - 1], [0, 0], [out_w - 1, 0]],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(ordered, target)
        return cv2.warpPerspective(image, mat, (out_w, out_h))

    return crop_plate_bbox(image, ann, out_w, out_h)


def crop_plate_bbox(
    image: np.ndarray,
    ann: CCPDAnnotation,
    out_w: int = 160,
    out_h: int = 48,
    pad_ratio: float = 0.08,
    jitter_ratio: float = 0.0,
    rng: random.Random | None = None,
) -> np.ndarray:
    x1, y1, x2, y2 = ann.bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    pad_x = width * pad_ratio
    pad_y = height * pad_ratio
    shift_x = shift_y = 0.0
    if jitter_ratio > 0:
        rng = rng or random.Random()
        shift_x = rng.uniform(-width * jitter_ratio, width * jitter_ratio)
        shift_y = rng.uniform(-height * jitter_ratio, height * jitter_ratio)

    xx1 = int(round(x1 - pad_x + shift_x))
    yy1 = int(round(y1 - pad_y + shift_y))
    xx2 = int(round(x2 + pad_x + shift_x))
    yy2 = int(round(y2 + pad_y + shift_y))
    xx1 = max(0, min(xx1, image.shape[1] - 1))
    xx2 = max(1, min(xx2, image.shape[1]))
    yy1 = max(0, min(yy1, image.shape[0] - 1))
    yy2 = max(1, min(yy2, image.shape[0]))
    crop = image[yy1:yy2, xx1:xx2]
    if crop.size == 0:
        crop = image[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def augment_plate(crop: np.ndarray, rng: random.Random, glare: bool = False) -> np.ndarray:
    if rng.random() < 0.45:
        alpha = rng.uniform(0.75, 1.25)
        beta = rng.uniform(-18, 18)
        crop = cv2.convertScaleAbs(crop, alpha=alpha, beta=beta)
    if glare and rng.random() < 0.35:
        overlay = crop.copy()
        h, w = crop.shape[:2]
        center = (rng.randint(w // 5, max(w // 5, w - w // 5)), rng.randint(h // 5, max(h // 5, h - h // 5)))
        axes = (rng.randint(max(8, w // 8), max(9, w // 3)), rng.randint(max(4, h // 8), max(5, h // 2)))
        angle = rng.uniform(-18, 18)
        cv2.ellipse(overlay, center, axes, angle, 0, 360, (245, 245, 245), -1)
        crop = cv2.addWeighted(overlay, rng.uniform(0.22, 0.45), crop, 1.0 - rng.uniform(0.22, 0.45), 0)
    if rng.random() < 0.25:
        k = 3 if rng.random() < 0.8 else 5
        crop = cv2.GaussianBlur(crop, (k, k), 0)
    if rng.random() < 0.20:
        noise = np.random.default_rng(rng.randint(0, 2**32 - 1)).normal(0, 6, crop.shape).astype(np.int16)
        crop = np.clip(crop.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return crop


def order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    rect[0] = points[np.argmax(sums)]
    rect[1] = points[np.argmax(diffs)]
    rect[2] = points[np.argmin(sums)]
    rect[3] = points[np.argmin(diffs)]
    return rect


def build_charset() -> list[str]:
    seen: set[str] = set()
    charset: list[str] = []
    for ch in PLATE_CHARS:
        if ch not in seen:
            charset.append(ch)
            seen.add(ch)
    return charset
