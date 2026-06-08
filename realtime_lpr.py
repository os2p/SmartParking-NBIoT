from __future__ import annotations

import argparse
import csv
import json
import urllib.error
import urllib.request
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from lpr.color import estimate_plate_color
from lpr.crnn import decode_logits, load_checkpoint
from lpr.draw import draw_label, find_chinese_font


COLORS = {
    "blue": (255, 0, 0),
    "green": (0, 190, 0),
    "unknown": (0, 255, 255),
}


def post_json(url: str, payload: dict) -> dict | None:
    if not url:
        return None
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def preprocess_plate_crop(crop, mode: str = "none"):
    if crop.size == 0 or mode == "none":
        return crop
    if mode == "green":
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        enhanced = cv2.merge((l_channel, a_channel, b_channel))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = cv2.normalize(hsv[:, :, 2], None, 20, 235, cv2.NORM_MINMAX)
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 5, 45, 45)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mode == "clahe":
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return crop


def recognize_plate(model, charset, image_size, crop, device, preprocess: str = "none"):
    if crop.size == 0:
        return ""
    crop = preprocess_plate_crop(crop, preprocess)
    gray = cv2.cvtColor(cv2.resize(crop, image_size), cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    return decode_logits(logits, charset)[0]


def class_to_color(cls_id: int | None) -> str:
    if cls_id == 0:
        return "blue"
    if cls_id == 1:
        return "green"
    return "unknown"


def valid_plate_length(text: str, plate_color: str) -> bool:
    if plate_color == "blue":
        return len(text) == 7
    if plate_color == "green":
        return len(text) == 8
    return len(text) in (7, 8)


def stable_vote(history: deque[str], current: str, min_votes: int, province_prior: str = "") -> str:
    if not current:
        return ""
    candidates = [item for item in history if item]
    if not candidates:
        return current

    full_vote, full_count = Counter(candidates).most_common(1)[0]
    if full_count >= min_votes:
        return full_vote

    same_len = [item for item in candidates if len(item) == len(current)]
    if len(same_len) < min_votes:
        return current

    chars: list[str] = []
    for pos in range(len(current)):
        counts = Counter(item[pos] for item in same_len)
        if pos == 0 and province_prior and counts.get(province_prior, 0) >= min_votes:
            chars.append(province_prior)
        else:
            chars.append(counts.most_common(1)[0][0])
    return "".join(chars)


def stable_vote_by_length(
    history: deque[str],
    current: str,
    min_votes: int,
    expected_length: int,
    province_prior: str = "",
) -> str:
    if len(current) == expected_length:
        history.append(current)
    candidates = [item for item in history if len(item) == expected_length]
    if not candidates:
        return current
    full_vote, full_count = Counter(candidates).most_common(1)[0]
    if full_count >= min_votes or len(current) != expected_length:
        return full_vote

    chars: list[str] = []
    for pos in range(expected_length):
        counts = Counter(item[pos] for item in candidates)
        if pos == 0 and province_prior and counts.get(province_prior, 0) >= min_votes:
            chars.append(province_prior)
        else:
            chars.append(counts.most_common(1)[0][0])
    return "".join(chars)


def save_debug_sample(
    save_dir: Path,
    frame,
    crop,
    row: dict[str, str],
    index: int,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = save_dir / "crops"
    frames_dir = save_dir / "frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    crop_path = crops_dir / f"{index:05d}_{stamp}_{row['plate_color']}_{row['raw_text']}.jpg"
    frame_path = frames_dir / f"{index:05d}_{stamp}.jpg"
    if crop.size:
        cv2.imencode(".jpg", crop)[1].tofile(str(crop_path))
    cv2.imencode(".jpg", frame)[1].tofile(str(frame_path))
    csv_path = save_dir / "predictions.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*row.keys(), "crop_path", "frame_path"])
        if write_header:
            writer.writeheader()
        writer.writerow({**row, "crop_path": str(crop_path), "frame_path": str(frame_path)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime webcam license plate detection and CRNN recognition.")
    parser.add_argument("--yolo", type=Path, required=True, help="YOLO weights, e.g. runs/yolo/ccpd_plate/weights/best.pt")
    parser.add_argument("--crnn", type=Path, required=True, help="CRNN weights, e.g. runs/crnn/ccpd_crnn/best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--window", default="SmartParking LPR")
    parser.add_argument("--vote-window", type=int, default=8, help="Number of recent frames used for plate text voting.")
    parser.add_argument("--vote-min", type=int, default=3, help="Minimum votes before replacing the current frame text.")
    parser.add_argument("--province-prior", default="", help="Optional province prior, e.g. 鄂 for Wuhan parking lots.")
    parser.add_argument("--save-debug", type=Path, default=None, help="Save detected plate crops, frames and predictions.")
    parser.add_argument("--save-every", type=int, default=5, help="Save one debug sample every N detected plates.")
    parser.add_argument("--green-preprocess", choices=["none", "green", "clahe"], default="green")
    parser.add_argument("--blue-preprocess", choices=["none", "green", "clahe"], default="none")
    parser.add_argument("--backend-url", default="", help="Parking backend base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--backend-action", choices=["entry", "exit"], default="entry")
    parser.add_argument("--camera-name", default="入口摄像头")
    args = parser.parse_args()

    device = torch.device(args.device)
    detector = YOLO(str(args.yolo))
    recognizer, charset, image_size, _ = load_checkpoint(args.crnn, device)
    font_path = find_chinese_font()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    text_histories = {
        "blue": deque(maxlen=max(1, args.vote_window)),
        "green": deque(maxlen=max(1, args.vote_window)),
        "unknown": deque(maxlen=max(1, args.vote_window)),
    }
    debug_index = 0
    print("Press q or ESC to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = detector.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].detach().cpu().tolist()]
                cls_id = int(box.cls[0].item()) if box.cls is not None else None
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1] - 1, x2)
                y2 = min(frame.shape[0] - 1, y2)
                crop = frame[y1:y2, x1:x2]
                plate_color = class_to_color(cls_id)
                hsv_color = estimate_plate_color(crop)
                if plate_color == "unknown" and hsv_color != "unknown":
                    plate_color = hsv_color
                preprocess = args.green_preprocess if plate_color == "green" else args.blue_preprocess
                processed_crop = preprocess_plate_crop(crop, preprocess)
                text = recognize_plate(recognizer, charset, image_size, processed_crop, device)
                raw_text = text
                if text:
                    if args.backend_url and valid_plate_length(text, plate_color):
                        backend_result = post_json(
                            args.backend_url.rstrip("/") + "/api/recognition/observe",
                            {
                                "plate": text,
                                "color": plate_color,
                                "confidence": float(box.conf[0].item()) if box.conf is not None else 0.0,
                                "camera": args.camera_name,
                                "action": args.backend_action,
                            },
                        )
                        if backend_result and backend_result.get("message"):
                            print(backend_result["message"])
                    history = text_histories.get(plate_color, text_histories["unknown"])
                    if plate_color == "green":
                        text = stable_vote_by_length(history, text, args.vote_min, 8, args.province_prior)
                    elif plate_color == "blue":
                        text = stable_vote_by_length(history, text, args.vote_min, 7, args.province_prior)
                    else:
                        history.append(text)
                        text = stable_vote(history, text, args.vote_min, args.province_prior)
                color = COLORS.get(plate_color, COLORS["unknown"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = text if text else plate_color
                draw_label(frame, label, x1, y1, color, font_path)
                if args.save_debug:
                    debug_index += 1
                    if debug_index % max(1, args.save_every) == 0:
                        conf = float(box.conf[0].item()) if box.conf is not None else 0.0
                        save_debug_sample(
                            args.save_debug,
                            frame,
                            processed_crop,
                            {
                                "raw_text": raw_text,
                                "stable_text": text,
                                "plate_color": plate_color,
                                "hsv_color": hsv_color,
                                "preprocess": preprocess,
                                "conf": f"{conf:.4f}",
                                "bbox": f"{x1},{y1},{x2},{y2}",
                            },
                            debug_index,
                        )

        cv2.imshow(args.window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
