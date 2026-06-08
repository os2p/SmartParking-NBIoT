from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lpr.ccpd import (
    augment_plate,
    build_charset,
    crop_plate,
    crop_plate_bbox,
    iter_images,
    parse_ccpd_name,
    paths_from_split,
    sample_paths,
    split_paths,
    imread,
)
from lpr.crnn import CRNN, decode_logits, encode_text, levenshtein, load_checkpoint, save_checkpoint


class CCPDPlateDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        charset: list[str],
        image_size: tuple[int, int],
        crop_mode: str = "perspective",
        augment: bool = False,
        bbox_pad: float = 0.08,
        bbox_jitter: float = 0.0,
        glare_augment: bool = False,
        seed: int = 42,
    ):
        self.paths = paths
        self.charset = charset
        self.char_to_idx = {ch: i + 1 for i, ch in enumerate(charset)}
        self.image_size = image_size
        self.crop_mode = crop_mode
        self.augment = augment
        self.bbox_pad = bbox_pad
        self.bbox_jitter = bbox_jitter
        self.glare_augment = glare_augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        ann = parse_ccpd_name(path)
        image = imread(path)
        if image is None:
            raise RuntimeError(f"Failed to read {path}")
        rng = random.Random(self.seed + idx + int(torch.initial_seed() % 100000))
        if self.crop_mode == "bbox" or (self.crop_mode == "mixed" and rng.random() < 0.5):
            plate = crop_plate_bbox(
                image,
                ann,
                self.image_size[0],
                self.image_size[1],
                pad_ratio=self.bbox_pad,
                jitter_ratio=self.bbox_jitter if self.augment else 0.0,
                rng=rng,
            )
        else:
            plate = crop_plate(image, ann, self.image_size[0], self.image_size[1])
        if self.augment:
            plate = augment_plate(plate, rng, self.glare_augment)
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        gray = gray.astype("float32") / 255.0
        tensor = torch.from_numpy(gray).unsqueeze(0)
        target = torch.tensor(encode_text(ann.plate, self.char_to_idx), dtype=torch.long)
        return tensor, target, ann.plate


def collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = torch.cat([item[1] for item in batch])
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    texts = [item[2] for item in batch]
    return images, targets, target_lengths, texts


def collect_blue_paths(
    blue_dir: Path, seed: int, max_train: int | None = None, max_val: int | None = None
) -> tuple[list[Path], list[Path]]:
    train_file = blue_dir.parent / "splits" / "train.txt"
    val_file = blue_dir.parent / "splits" / "val.txt"
    if train_file.exists() and val_file.exists():
        blue_train = paths_from_split(train_file, blue_dir.parent, max_train)
        blue_val = paths_from_split(val_file, blue_dir.parent, max_val)
    else:
        blue_train, blue_val = split_paths(list(iter_images(blue_dir)), 0.1, seed)
        blue_train = sample_paths(blue_train, max_train, seed)
        blue_val = sample_paths(blue_val, max_val, seed + 1)
    return blue_train, blue_val


def collect_green_paths(
    green_dir: Path, seed: int, max_train: int | None = None, max_val: int | None = None
) -> tuple[list[Path], list[Path]]:
    if (green_dir / "train").exists():
        green_train = list(iter_images(green_dir / "train"))
        green_val = list(iter_images(green_dir / "val")) if (green_dir / "val").exists() else []
    else:
        green_train, green_val = split_paths(list(iter_images(green_dir)), 0.1, seed)
    green_train = sample_paths(green_train, max_train, seed + 2)
    green_val = sample_paths(green_val, max_val, seed + 3)
    return green_train, green_val


def collect_paths(
    blue_dir: Path,
    green_dir: Path,
    seed: int,
    max_blue_train: int | None = None,
    max_blue_val: int | None = None,
    max_green_train: int | None = None,
    max_green_val: int | None = None,
) -> tuple[list[Path], list[Path]]:
    blue_train, blue_val = collect_blue_paths(blue_dir, seed, max_blue_train, max_blue_val)
    green_train, green_val = collect_green_paths(green_dir, seed, max_green_train, max_green_val)
    return blue_train + green_train, blue_val + green_val


def repeat_paths(paths: list[Path], repeat: int) -> list[Path]:
    if repeat <= 1:
        return paths
    return paths * repeat


def province_of(path: Path) -> str:
    return parse_ccpd_name(path).plate[:1]


def summarize_provinces(paths: list[Path]) -> Counter:
    counter: Counter = Counter()
    for path in paths:
        try:
            counter[province_of(path)] += 1
        except Exception:
            continue
    return counter


def select_province_balanced(
    paths: list[Path],
    max_per_province: int | None,
    target_province: str,
    target_min: int,
    seed: int,
) -> list[Path]:
    rng = random.Random(seed)
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        try:
            groups[province_of(path)].append(path)
        except Exception:
            continue

    selected: list[Path] = []
    for province, group in groups.items():
        cap = len(group) if not max_per_province or max_per_province <= 0 else min(max_per_province, len(group))
        selected.extend(rng.sample(group, cap))

    if target_province and target_min > 0 and target_province in groups:
        current = sum(1 for path in selected if province_of(path) == target_province)
        needed = target_min - current
        if needed > 0:
            selected.extend(rng.choices(groups[target_province], k=needed))

    rng.shuffle(selected)
    return selected


def run_eval(model, loader, criterion, charset, device):
    model.eval()
    losses = []
    total_edits = 0
    total_chars = 0
    exact = 0
    total = 0
    with torch.no_grad():
        for images, targets, target_lengths, texts in loader:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            logits = model(images)
            log_probs = logits.log_softmax(2).permute(1, 0, 2)
            input_lengths = torch.full((images.size(0),), logits.size(1), dtype=torch.long, device=device)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            losses.append(loss.item())
            preds = decode_logits(logits, charset)
            for pred, gt in zip(preds, texts):
                exact += int(pred == gt)
                total_edits += levenshtein(pred, gt)
                total_chars += len(gt)
                total += 1
    model.train()
    return {
        "loss": sum(losses) / max(1, len(losses)),
        "acc": exact / max(1, total),
        "cer": total_edits / max(1, total_chars),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CRNN + CTC recognizer on CCPD plate crops.")
    parser.add_argument("--blue-dir", type=Path, default=Path("CCPD2019/ccpd_base"))
    parser.add_argument("--green-dir", type=Path, default=Path("CCPD2020/ccpd_green"))
    parser.add_argument("--out", type=Path, default=Path("runs/crnn/ccpd_crnn"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-blue-train", type=int, default=10000, help="0 means use all blue training crops.")
    parser.add_argument("--max-blue-val", type=int, default=1000, help="0 means use all blue validation crops.")
    parser.add_argument("--max-green-train", type=int, default=0, help="0 means use all green training crops.")
    parser.add_argument("--max-green-val", type=int, default=0, help="0 means use all green validation crops.")
    parser.add_argument("--green-repeat", type=int, default=1, help="Repeat green training crops to reduce the 7-char blue bias.")
    parser.add_argument("--green-only", action="store_true", help="Fine tune only on green plates.")
    parser.add_argument("--province-balanced", action="store_true", help="Use more blue plates with per-province balance.")
    parser.add_argument("--blue-max-per-province", type=int, default=2500, help="Used only with --province-balanced.")
    parser.add_argument("--target-province", default="鄂", help="Province to emphasize during fine tuning.")
    parser.add_argument("--target-province-min", type=int, default=8000, help="Oversample target province to at least this count.")
    parser.add_argument("--resume-crnn", type=Path, default=None, help="Continue training from an existing CRNN checkpoint.")
    parser.add_argument("--crop-mode", choices=["perspective", "bbox", "mixed"], default="perspective")
    parser.add_argument("--val-crop-mode", choices=["perspective", "bbox", "mixed"], default="perspective")
    parser.add_argument("--augment", action="store_true", help="Apply brightness, blur and noise augmentation to CRNN crops.")
    parser.add_argument("--glare-augment", action="store_true", help="Simulate reflective highlights on plate crops.")
    parser.add_argument("--bbox-pad", type=float, default=0.08)
    parser.add_argument("--bbox-jitter", type=float, default=0.06)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.province_balanced:
        blue_train, blue_val = collect_blue_paths(
            args.blue_dir,
            args.seed,
            None,
            args.max_blue_val if args.max_blue_val > 0 else None,
        )
        blue_train = select_province_balanced(
            blue_train,
            args.blue_max_per_province,
            args.target_province,
            args.target_province_min,
            args.seed,
        )
        green_train, green_val = collect_green_paths(
            args.green_dir,
            args.seed,
            args.max_green_train if args.max_green_train > 0 else None,
            args.max_green_val if args.max_green_val > 0 else None,
        )
        green_train = repeat_paths(green_train, args.green_repeat)
        train_paths = green_train if args.green_only else blue_train + green_train
        val_paths = green_val if args.green_only else blue_val + green_val
        print("province-balanced blue training set:")
        for province, count in summarize_provinces(blue_train).most_common():
            print(f"  {province}: {count}")
    else:
        train_paths, val_paths = collect_paths(
            args.blue_dir,
            args.green_dir,
            args.seed,
            args.max_blue_train if args.max_blue_train > 0 else None,
            args.max_blue_val if args.max_blue_val > 0 else None,
            args.max_green_train if args.max_green_train > 0 else None,
            args.max_green_val if args.max_green_val > 0 else None,
        )
        if args.green_repeat > 1 or args.green_only:
            blue_train, blue_val = collect_blue_paths(
                args.blue_dir,
                args.seed,
                args.max_blue_train if args.max_blue_train > 0 else None,
                args.max_blue_val if args.max_blue_val > 0 else None,
            )
            green_train, green_val = collect_green_paths(
                args.green_dir,
                args.seed,
                args.max_green_train if args.max_green_train > 0 else None,
                args.max_green_val if args.max_green_val > 0 else None,
            )
            green_train = repeat_paths(green_train, args.green_repeat)
            train_paths = green_train if args.green_only else blue_train + green_train
            val_paths = green_val if args.green_only else blue_val + green_val
    print(f"train samples: {len(train_paths)}")
    print(f"val samples: {len(val_paths)}")

    charset = build_charset()
    image_size = (args.width, args.height)
    train_loader = DataLoader(
        CCPDPlateDataset(
            train_paths,
            charset,
            image_size,
            crop_mode=args.crop_mode,
            augment=args.augment,
            bbox_pad=args.bbox_pad,
            bbox_jitter=args.bbox_jitter,
            glare_augment=args.glare_augment,
            seed=args.seed,
        ),
        batch_size=args.batch,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        CCPDPlateDataset(
            val_paths,
            charset,
            image_size,
            crop_mode=args.val_crop_mode,
            augment=False,
            bbox_pad=args.bbox_pad,
            bbox_jitter=0.0,
            glare_augment=False,
            seed=args.seed + 10000,
        ),
        batch_size=args.batch,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate,
    )

    device = torch.device(args.device)
    if args.resume_crnn:
        model, saved_charset, saved_image_size, _ = load_checkpoint(args.resume_crnn, device)
        if saved_charset != charset:
            raise RuntimeError("Resume checkpoint charset does not match the current CCPD charset.")
        if tuple(saved_image_size) != image_size:
            print(f"resume checkpoint image size is {saved_image_size}, fine-tuning with requested {image_size}")
        print(f"resumed CRNN from {args.resume_crnn}")
    else:
        model = CRNN(num_classes=len(charset) + 1).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_cer = 1.0

    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (images, targets, target_lengths, _) in enumerate(train_loader, 1):
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            logits = model(images)
            log_probs = logits.log_softmax(2).permute(1, 0, 2)
            input_lengths = torch.full((images.size(0),), logits.size(1), dtype=torch.long, device=device)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} loss {running / 50:.4f}")
                running = 0.0

        metrics = run_eval(model, val_loader, criterion, charset, device)
        print(
            f"epoch {epoch}: val_loss={metrics['loss']:.4f} "
            f"val_acc={metrics['acc']:.4f} val_cer={metrics['cer']:.4f}"
        )
        save_checkpoint(args.out / "latest.pt", model, charset, image_size, epoch=epoch, metrics=metrics)
        if metrics["cer"] < best_cer:
            best_cer = metrics["cer"]
            save_checkpoint(args.out / "best.pt", model, charset, image_size, epoch=epoch, metrics=metrics)


if __name__ == "__main__":
    main()
