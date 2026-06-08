from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from lpr.ccpd import PROVINCES, build_charset


class CRNN(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 1, hidden_size: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(512, hidden_size, num_layers=2, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(x)
        feats = feats.mean(dim=2).permute(0, 2, 1)
        feats, _ = self.rnn(feats)
        return self.classifier(feats)


def encode_text(text: str, char_to_idx: dict[str, int]) -> list[int]:
    return [char_to_idx[ch] for ch in text if ch in char_to_idx]


def decode_logits(logits: torch.Tensor, charset: Sequence[str]) -> list[str]:
    preds = logits.softmax(dim=-1).argmax(dim=-1).detach().cpu().tolist()
    return [decode_indices(row, charset) for row in preds]


def decode_indices(indices: Sequence[int], charset: Sequence[str]) -> str:
    out: list[str] = []
    prev = -1
    for idx in indices:
        if idx != 0 and idx != prev:
            out.append(charset[idx - 1])
        prev = idx
    return "".join(out)


def save_checkpoint(path: str | Path, model: nn.Module, charset: Sequence[str], image_size: tuple[int, int], **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "charset": list(charset),
            "image_size": image_size,
            "meta": meta,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[CRNN, list[str], tuple[int, int], dict]:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    charset = repair_charset(ckpt["charset"])
    image_size = tuple(ckpt.get("image_size", (160, 48)))
    model = CRNN(num_classes=len(charset) + 1)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, charset, image_size, ckpt.get("meta", {})


def repair_charset(charset: Sequence[str]) -> list[str]:
    charset = list(charset)
    expected = build_charset()
    if len(charset) == len(expected) and charset[: len(PROVINCES)] != PROVINCES:
        return expected
    return charset


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]
