"""What the VLM is shown: a padded crop around the candidate and, optionally, the whole frame with the box outlined."""
from __future__ import annotations

import base64
import io

from PIL import Image, ImageDraw


def crop_view(img: Image.Image, box, pad: float = 1.5, min_side: int = 32, max_side: int = 448,
              min_long_side: int = 224) -> Image.Image:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max((x2 - x1) * pad, min_side)
    h = max((y2 - y1) * pad, min_side)
    l, t = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
    r, b = min(img.width, int(round(cx + w / 2))), min(img.height, int(round(cy + h / 2)))
    if r <= l or b <= t:
        l, t, r, b = 0, 0, img.width, img.height
    crop = img.crop((l, t, r, b))
    long_side = max(crop.size)
    target = min(max(long_side, min_long_side), max_side)
    if target != long_side:
        s = target / long_side
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BICUBIC)
    if min(crop.size) < 28:
        canvas = Image.new("RGB", (max(crop.width, 28), max(crop.height, 28)), (114, 114, 114))
        canvas.paste(crop, ((canvas.width - crop.width) // 2, (canvas.height - crop.height) // 2))
        crop = canvas
    return crop


def scene_view(img: Image.Image, box, max_side: int = 768, color=(255, 0, 0)) -> Image.Image:
    s = min(1.0, max_side / max(img.size))
    scene = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC) if s < 1 else img.copy()
    x1, y1, x2, y2 = (v * s for v in box)
    lw = max(2, round(max(scene.size) / 200))
    ImageDraw.Draw(scene).rectangle([x1 - lw, y1 - lw, x2 + lw, y2 + lw], outline=color, width=lw)
    return scene


def to_data_url(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
