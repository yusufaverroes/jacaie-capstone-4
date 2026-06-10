"""Visualization helpers: draw detection boxes and build a calorie breakdown.

Kept dependency-light (numpy + PIL) so it works both in notebooks and in the
Streamlit app without a GUI backend.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .calorie_estimator import Detection

# Distinct-ish colors cycled per class id (RGB).
_PALETTE = [
    (255, 99, 71), (60, 179, 113), (65, 105, 225), (255, 165, 0),
    (186, 85, 211), (0, 206, 209), (220, 20, 60), (154, 205, 50),
    (255, 215, 0), (123, 104, 238), (244, 164, 96), (32, 178, 170),
    (199, 21, 133),
]


def _font(size: int = 16) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Return a copy of ``image`` with labelled bounding boxes drawn."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    font = _font(16)

    for det in detections:
        color = _PALETTE[det.class_id % len(_PALETTE)]
        draw.rectangle([det.x1, det.y1, det.x2, det.y2], outline=color, width=3)
        label = f"{det.name} {det.confidence:.0%}"

        # Label background for readability.
        bbox = draw.textbbox((det.x1, det.y1), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ly = max(0, det.y1 - th - 4)
        draw.rectangle([det.x1, ly, det.x1 + tw + 6, ly + th + 4], fill=color)
        draw.text((det.x1 + 3, ly + 2), label, fill=(255, 255, 255), font=font)

    return img
