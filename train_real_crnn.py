from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lpr.ccpd import augment_plate, build_charset, imread
from lpr.crnn import CRNN, decode_logits, encode_text, levenshtein, load_checkpoint, save_checkpoint


class RealPlateDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, str]],
        charset: list[str],
        image_size: tuple[int, int],
        repeat: int = 1,
        augment: bool = True,
        glare_augment: bool = True,
        seed: int = 42,
    ):
        self.samples = samples * max(1, repeat)
        self.charset = charset
        self.char_to_idx = {ch: i + 1 for i, ch in enumerate(charset)}
        self.image_size = image_size
        self.augment = augment
        self.glare_augment = glare_augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = imread(path)
        if image is None:
            raise RuntimeError(f"Failed to read {path}")
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)
        if self.augment:
            rng = random.Random(self.seed + idx + int(torch.initial_seed() % 100000))
            image = augment_plate(image, rng, self.glare_augment)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
        tensor = torch.from_numpy(gray).unsqueeze(0)
        target = torch.tensor(encode_text(label, self.char_to_idx), dtype=torch.long)
        return tensor, target, label


def collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = torch.cat([item[1] for item in batch])
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    texts = [item[2] for item in batch]
    return images, targets, target_lengths, texts


def load_real_samples(
    csv_path: Path,
    charset: list[str],
    only_green: bool,
    expected_length: int,
) -> tuple[list[tuple[Path, str]], list[dict[str, str]]]:
    allowed = set(charset)
    samples: list[tuple[Path, str]] = []
    skipped: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = row.get("label", "").strip().replace(" ", "")
            crop = row.get("crop", "").strip()
            use = row.get("use", "").strip()
            color = row.get("plate_color", "").strip()
            if use != "1" or not label or not crop:
                continue
            if only_green and color != "green":
                continue
            path = Path(crop)
            if not path.is_absolute():
                candidates = [Path.cwd() / path, csv_path.parent / path]
                path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
            reason = ""
            if expected_length > 0 and len(label) != expected_length:
                reason = f"length={len(label)}"
            elif any(ch not in allowed for ch in label):
                bad = "".join(ch for ch in label if ch not in allowed)
                reason = f"bad_chars={bad}"
            elif not path.exists():
                reason = "missing_crop"
            if reason:
                skipped.append({**row, "skip_reason": reason})
                continue
            samples.append((path, label))
    return samples, skipped


def split_samples(samples: list[tuple[Path, str]], val_ratio: float, seed: int):
    samples = list(samples)
    rng = random.Random(seed)
    rng.shuffle(samples)
    if val_ratio <= 0:
        return samples, []
    val_count = max(1, int(len(samples) * val_ratio)) if len(samples) >= 5 else 0
    return samples[val_count:], samples[:val_count]


def run_eval(model, loader, criterion, charset, device):
    if not loader:
        return {"loss": 0.0, "acc": 0.0, "cer": 0.0}
    model.eval()
    losses = []
    exact = 0
    total = 0
    edits = 0
    chars = 0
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
                edits += levenshtein(pred, gt)
                chars += len(gt)
                total += 1
    model.train()
    return {
        "loss": sum(losses) / max(1, len(losses)),
        "acc": exact / max(1, total),
        "cer": edits / max(1, chars),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine tune CRNN on manually corrected real plate crops.")
    parser.add_argument("--csv", type=Path, default=Path("runs/real_annotations/ccpdadd/annotations.csv"))
    parser.add_argument("--resume-crnn", type=Path, default=Path("runs/crnn/ccpd_crnn_green_balanced/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/crnn/ccpd_crnn_real_green"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--repeat", type=int, default=80)
    parser.add_argument("--expected-length", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--only-green", action="store_true", default=True)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--glare-augment", action="store_true", default=True)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    charset = build_charset()
    samples, skipped = load_real_samples(args.csv, charset, args.only_green, args.expected_length)
    if len(samples) < 3:
        raise RuntimeError(f"Only {len(samples)} usable samples found. Please correct more labels or set use=0 for bad rows.")

    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)
    print(f"usable real samples: {len(samples)}")
    print(f"train real samples: {len(train_samples)} x repeat {args.repeat} = {len(train_samples) * args.repeat}")
    print(f"val real samples: {len(val_samples)}")
    if skipped:
        print("skipped rows:")
        for row in skipped[:20]:
            print(f"  {row.get('label','')} {row.get('crop','')} ({row['skip_reason']})")

    device = torch.device(args.device)
    if args.resume_crnn:
        model, saved_charset, saved_image_size, _ = load_checkpoint(args.resume_crnn, device)
        if saved_charset != charset:
            raise RuntimeError("Resume checkpoint charset does not match current charset.")
        if tuple(saved_image_size) != (args.width, args.height):
            print(f"resume checkpoint image size is {saved_image_size}, fine-tuning with {(args.width, args.height)}")
    else:
        model = CRNN(num_classes=len(charset) + 1).to(device)

    train_loader = DataLoader(
        RealPlateDataset(
            train_samples,
            charset,
            (args.width, args.height),
            repeat=args.repeat,
            augment=not args.no_augment,
            glare_augment=args.glare_augment,
            seed=args.seed,
        ),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )
    val_loader = None
    if val_samples:
        val_loader = DataLoader(
            RealPlateDataset(
                val_samples,
                charset,
                (args.width, args.height),
                repeat=1,
                augment=False,
                glare_augment=False,
                seed=args.seed + 1000,
            ),
            batch_size=args.batch,
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_cer = 999.0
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

        metrics = run_eval(model, val_loader, criterion, charset, device)
        train_loss = running / max(1, len(train_loader))
        print(
            f"epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} "
            f"val_acc={metrics['acc']:.4f} val_cer={metrics['cer']:.4f}"
        )
        save_checkpoint(args.out / "latest.pt", model, charset, (args.width, args.height), epoch=epoch, metrics=metrics)
        score = metrics["cer"] if val_samples else train_loss
        if score < best_cer:
            best_cer = score
            save_checkpoint(args.out / "best.pt", model, charset, (args.width, args.height), epoch=epoch, metrics=metrics)


if __name__ == "__main__":
    main()
