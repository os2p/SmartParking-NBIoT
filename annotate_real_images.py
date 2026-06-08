from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from lpr.ccpd import imread, iter_images
from lpr.color import estimate_plate_color
from lpr.crnn import decode_logits, load_checkpoint
from lpr.draw import draw_label, find_chinese_font
from realtime_lpr import class_to_color, preprocess_plate_crop


def recognize(model, charset, image_size, crop, device, preprocess: str) -> str:
    crop = preprocess_plate_crop(crop, preprocess)
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(cv2.resize(crop, image_size), cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    return decode_logits(logits, charset)[0]


def safe_stem(path: Path, det_idx: int) -> str:
    return f"{path.stem}_{det_idx:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-annotate real parking-lot images for manual correction.")
    parser.add_argument("--images", type=Path, default=Path("ccpdadd"))
    parser.add_argument("--out", type=Path, default=Path("runs/real_annotations/ccpdadd"))
    parser.add_argument("--yolo", type=Path, default=Path("runs/detect/runs/yolo/ccpd_plate/weights/best.pt"))
    parser.add_argument("--crnn", type=Path, default=Path("runs/crnn/ccpd_crnn_green_balanced/best.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--green-preprocess", choices=["none", "green", "clahe"], default="none")
    parser.add_argument("--blue-preprocess", choices=["none", "green", "clahe"], default="none")
    args = parser.parse_args()

    paths = list(iter_images(args.images))
    if not paths:
        raise RuntimeError(f"No images found in {args.images}")

    args.out.mkdir(parents=True, exist_ok=True)
    crops_dir = args.out / "crops"
    previews_dir = args.out / "previews"
    crops_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    detector = YOLO(str(args.yolo))
    recognizer, charset, image_size, _ = load_checkpoint(args.crnn, device)
    font_path = find_chinese_font()
    rows: list[dict[str, str]] = []

    for img_idx, path in enumerate(paths, 1):
        image = imread(path)
        if image is None:
            continue
        preview = image.copy()
        result = detector.predict(image, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            rows.append(
                {
                    "image": str(path),
                    "crop": "",
                    "preview": "",
                    "label": "",
                    "prediction": "",
                    "plate_color": "none",
                    "conf": "0.0000",
                    "bbox": "",
                    "use": "0",
                }
            )
            continue

        for det_idx, box in enumerate(result.boxes, 1):
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].detach().cpu().tolist()]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image.shape[1] - 1, x2)
            y2 = min(image.shape[0] - 1, y2)
            crop = image[y1:y2, x1:x2]
            cls_id = int(box.cls[0].item()) if box.cls is not None else None
            plate_color = class_to_color(cls_id)
            hsv_color = estimate_plate_color(crop)
            if plate_color == "unknown" and hsv_color != "unknown":
                plate_color = hsv_color
            preprocess = args.green_preprocess if plate_color == "green" else args.blue_preprocess
            prediction = recognize(recognizer, charset, image_size, crop, device, preprocess)
            conf = float(box.conf[0].item()) if box.conf is not None else 0.0

            stem = safe_stem(path, det_idx)
            crop_path = crops_dir / f"{stem}_{plate_color}_{prediction}.jpg"
            cv2.imencode(".jpg", crop)[1].tofile(str(crop_path))

            color = (0, 190, 0) if plate_color == "green" else (255, 0, 0)
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, max(2, image.shape[1] // 700))
            draw_label(preview, prediction or plate_color, x1, y1, color, font_path)
            rows.append(
                {
                    "image": str(path),
                    "crop": str(crop_path),
                    "preview": str(previews_dir / f"{path.stem}.jpg"),
                    "label": prediction,
                    "prediction": prediction,
                    "plate_color": plate_color,
                    "conf": f"{conf:.4f}",
                    "bbox": f"{x1},{y1},{x2},{y2}",
                    "use": "1",
                }
            )

        preview_path = previews_dir / f"{path.stem}.jpg"
        cv2.imencode(".jpg", preview)[1].tofile(str(preview_path))
        print(f"{img_idx}/{len(paths)} {path.name}: {0 if result.boxes is None else len(result.boxes)} detections")

    csv_path = args.out / "annotations.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image", "crop", "preview", "label", "prediction", "plate_color", "conf", "bbox", "use"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"annotation csv: {csv_path.resolve()}")
    print(f"crops: {crops_dir.resolve()}")
    print(f"previews: {previews_dir.resolve()}")


if __name__ == "__main__":
    main()
