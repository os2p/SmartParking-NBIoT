from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def find_chinese_font() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for item in candidates:
        if Path(item).exists():
            return item
    return None


def draw_label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], font_path: str | None = None) -> None:
    if not text:
        return
    font_path = font_path or find_chinese_font()
    font_size = 24
    if font_path:
        font = ImageFont.truetype(font_path, font_size)
    else:
        font = ImageFont.load_default()

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0] + 10
    h = bbox[3] - bbox[1] + 8
    y0 = max(0, y - h - 2)
    x0 = max(0, min(x, image.shape[1] - w))
    draw.rectangle((x0, y0, x0 + w, y0 + h), fill=(0, 0, 0))
    rgb_color = (color[2], color[1], color[0])
    draw.text((x0 + 5, y0 + 3), text, font=font, fill=rgb_color)
    image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

