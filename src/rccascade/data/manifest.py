"""The canonical frame manifest shared by every dataset.

One JSON object per line:
    frame_id   unique id, "<source>/<stem>"
    image      absolute path to the original image
    width, height
    source     sub-dataset (sh17, dfire, usrt, ucf)
    orig_split split in the original release
    split      train | det_val | pool | pool_dup | pool_leak | unused  (primary: leakage-filtered, de-duplicated pool)
    split_unfiltered  same, but without the detector-training leakage filter (pool_leak frames are "pool" here)
    phash      64-bit perceptual hash, 16 hex digits (null if unreadable)
    leak_dist  min Hamming distance to any detector-training frame (64 if none); leaks_train = leak_dist <= leakage_hamming
    video_key, scene_key  never empty; "frame:<frame_id>" when no key could be derived; has_video_key, has_scene_key
    coarse_group  coarse pHash group (Hamming <= 10, size-guarded)
    domain     source | target (only used by the shift study)
    group      frames sharing a group never straddle calibration and test
    dup_cluster  near-duplicate cluster (perceptual hash)
    boxes      [[x1, y1, x2, y2, class_index], ...] in pixels, class index into the dataset's `classes`
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (w, h)


def write_manifest(frames: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(frames: list[dict], classes: list[str]) -> dict:
    out: dict = {"frames": Counter(), "boxes": {}, "frames_with_alert": Counter()}
    for fr in frames:
        out["frames"][fr["split"]] += 1
        box_counts = out["boxes"].setdefault(fr["split"], Counter())
        for b in fr["boxes"]:
            box_counts[classes[int(b[4])]] += 1
    out["frames"] = dict(out["frames"])
    out["boxes"] = {k: dict(v) for k, v in out["boxes"].items()}
    return out


def find_image(directory: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS + tuple(e.upper() for e in IMAGE_EXTS):
        p = directory / f"{stem}{ext}"
        if p.exists():
            return p
    return None
