from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from lpr.ccpd import crop_plate, imread, iter_images, parse_ccpd_name
from lpr.crnn import decode_logits, levenshtein, load_checkpoint
from lpr.draw import draw_label, find_chinese_font


COLORS = {
    "blue": (255, 0, 0),
    "green": (0, 190, 0),
    "unknown": (0, 255, 255),
}


@dataclass
class EvalRow:
    image: str
    gt_plate: str
    pred_plate: str
    gt_color: str
    pred_color: str
    conf: float
    iou: float


def infer_gt_color(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("blue_"):
        return "blue"
    if name.startswith("green_"):
        return "green"
    if "ccpd_green" in str(path).lower():
        return "green"
    return "blue"


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def class_to_color(cls_id: int | None) -> str:
    if cls_id == 0:
        return "blue"
    if cls_id == 1:
        return "green"
    return "unknown"


def recognize(model, charset, image_size, crop, device) -> str:
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(cv2.resize(crop, image_size), cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    return decode_logits(logits, charset)[0]


def choose_detection(result, gt_bbox: tuple[int, int, int, int]):
    if result.boxes is None or len(result.boxes) == 0:
        return None
    best = None
    best_iou = -1.0
    for box in result.boxes:
        pred_bbox = tuple(int(v) for v in box.xyxy[0].detach().cpu().tolist())
        iou = bbox_iou(pred_bbox, gt_bbox)
        if iou > best_iou:
            best = box
            best_iou = iou
    return best


def draw_result(image, row: EvalRow, bbox: tuple[int, int, int, int], out_path: Path, font_path: str | None) -> None:
    color = COLORS.get(row.pred_color, COLORS["unknown"])
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    label = f"{row.pred_plate} / GT:{row.gt_plate}"
    draw_label(image, label, x1, y1, color, font_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", image)[1].tofile(str(out_path))


def summarize(rows: list[EvalRow], iou_threshold: float) -> dict[str, float]:
    total = len(rows)
    detected = sum(row.iou >= iou_threshold for row in rows)
    plate_exact = sum(row.pred_plate == row.gt_plate for row in rows)
    color_exact = sum(row.pred_color == row.gt_color for row in rows)
    edit_distance = sum(levenshtein(row.pred_plate, row.gt_plate) for row in rows)
    chars = sum(len(row.gt_plate) for row in rows)
    return {
        "samples": total,
        "detected@iou": detected / max(1, total),
        "plate_exact": plate_exact / max(1, total),
        "color_acc": color_exact / max(1, total),
        "cer": edit_distance / max(1, chars),
        "avg_iou": sum(row.iou for row in rows) / max(1, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO + CRNN license plate recognition on CCPD images.")
    parser.add_argument("--yolo", type=Path, default=Path("runs/detect/runs/yolo/ccpd_plate/weights/best.pt"))
    parser.add_argument("--crnn", type=Path, default=Path("runs/crnn/ccpd_crnn/best.pt"))
    parser.add_argument("--images", type=Path, default=Path("runs/datasets/ccpd_yolo/images/val"))
    parser.add_argument("--max", type=int, default=500, help="0 means evaluate all images.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--save-dir", type=Path, default=Path("runs/eval_lpr"))
    parser.add_argument("--save-samples", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = list(iter_images(args.images))
    if args.max and args.max > 0:
        paths = paths[: args.max]
    if not paths:
        raise RuntimeError(f"No images found in {args.images}")

    device = torch.device(args.device)
    detector = YOLO(str(args.yolo))
    recognizer, charset, image_size, _ = load_checkpoint(args.crnn, device)
    font_path = find_chinese_font()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    rows: list[EvalRow] = []
    for idx, path in enumerate(paths, 1):
        image = imread(path)
        if image is None:
            continue
        ann = parse_ccpd_name(path)
        gt_color = infer_gt_color(path)
        result = detector.predict(image, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        box = choose_detection(result, ann.bbox)
        if box is None:
            row = EvalRow(path.name, ann.plate, "", gt_color, "unknown", 0.0, 0.0)
            rows.append(row)
            continue

        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].detach().cpu().tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1] - 1, x2), min(image.shape[0] - 1, y2)
        pred_bbox = (x1, y1, x2, y2)
        crop = image[y1:y2, x1:x2]
        pred_plate = recognize(recognizer, charset, image_size, crop, device)
        cls_id = int(box.cls[0].item()) if box.cls is not None else None
        pred_color = class_to_color(cls_id)
        conf = float(box.conf[0].item()) if box.conf is not None else 0.0
        row = EvalRow(path.name, ann.plate, pred_plate, gt_color, pred_color, conf, bbox_iou(pred_bbox, ann.bbox))
        rows.append(row)

        if idx <= args.save_samples:
            draw_result(image, row, pred_bbox, args.save_dir / "samples" / f"{idx:03d}_{path.name}", font_path)
        if idx % 100 == 0:
            metrics = summarize(rows, args.iou)
            print(
                f"{idx}/{len(paths)} "
                f"det={metrics['detected@iou']:.4f} "
                f"plate={metrics['plate_exact']:.4f} "
                f"color={metrics['color_acc']:.4f} "
                f"cer={metrics['cer']:.4f}"
            )

    metrics = summarize(rows, args.iou)
    csv_path = args.save_dir / "predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EvalRow.__annotations__.keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)

    print("Evaluation complete")
    print(f"samples: {int(metrics['samples'])}")
    print(f"detected@IoU{args.iou}: {metrics['detected@iou']:.4f}")
    print(f"plate_exact: {metrics['plate_exact']:.4f}")
    print(f"color_acc: {metrics['color_acc']:.4f}")
    print(f"cer: {metrics['cer']:.4f}")
    print(f"avg_iou: {metrics['avg_iou']:.4f}")
    print(f"csv: {csv_path.resolve()}")
    print(f"samples_dir: {(args.save_dir / 'samples').resolve()}")


if __name__ == "__main__":
    main()
