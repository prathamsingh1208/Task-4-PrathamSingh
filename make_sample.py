"""Create a noisy, unevenly lit, slightly tilted sample invoice for the OCR demo."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LINES = [
    "INVOICE NUMBER 0042",
    "DATE 2026-10-27",
    "ITEM SERVER RACK UNIT",
    "QUANTITY 2",
    "TOTAL AMOUNT 499.00",
    "THANK YOU FOR YOUR BUSINESS",
]


def load_font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def main():
    folder = Path("samples")
    folder.mkdir(exist_ok=True)

    page = Image.new("RGB", (1000, 620), "white")
    draw = ImageDraw.Draw(page)
    for i, line in enumerate(LINES):
        draw.text((80, 70 + i * 85), line, font=load_font(40), fill=(25, 25, 60))

    img = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
    matrix = cv2.getRotationMatrix2D((500, 310), 3, 1.0)
    img = cv2.warpAffine(img, matrix, (1000, 620), borderValue=(255, 255, 255))

    shadow = np.linspace(1.0, 0.65, 1000)[None, :, None]
    noise = np.random.default_rng(42).normal(0, 8, img.shape)
    img = np.clip(img * shadow + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(str(folder / "invoice.png"), img)
    (folder / "invoice.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
