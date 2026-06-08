from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO plate detector with blue/green classes.")
    parser.add_argument("--data", type=Path, default=Path("runs/datasets/ccpd_yolo/ccpd_plate.yaml"))
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/yolo")
    parser.add_argument("--name", default="ccpd_plate")
    args = parser.parse_args()

    model = YOLO(args.model)
    kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    model.train(**kwargs)


if __name__ == "__main__":
    main()

