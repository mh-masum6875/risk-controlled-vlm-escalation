"""SH17 (Ahmad & Rahimi): derive a 'head without helmet' alert class from head and helmet boxes.

Expected layout (GitHub release, https://github.com/ahmadmughees/sh17dataset):
    <root>/images/*.jpg
    <root>/labels/*.txt          YOLO format: cls cx cy w h (normalised)
    <root>/train_files.txt       one image name or path per line
    <root>/val_files.txt
    <names_yaml>                 yaml with `names` (list or {index: name}); class order differs between
                                 copies of SH17, so names are always read from this file, never hard-coded.

Derived classes: 0 = head_no_helmet (alert), 1 = head_helmet.
A head counts as covered when some helmet box overlaps it with overlap coefficient
|head ∩ helmet| / min(|head|, |helmet|) >= helmet_overlap_threshold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..boxes import overlap_coefficient, yolo_to_xyxy
from ..utils import LOG
from .manifest import IMAGE_EXTS, image_size

HEAD_NO_HELMET, HEAD_HELMET = 0, 1


def read_names(names_yaml: str | Path) -> list[str]:
    with open(names_yaml, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    names = y["names"] if isinstance(y, dict) and "names" in y else y
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n).strip().lower() for n in names]


def index_of(names: list[str], wanted: str) -> int:
    hits = [i for i, n in enumerate(names) if n == wanted]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one class named {wanted!r} in SH17 names, got {names}")
    return hits[0]


def derive_helmet_labels(heads: np.ndarray, helmets: np.ndarray, thr: float) -> np.ndarray:
    """Class per head box: HEAD_HELMET if a helmet overlaps it enough, else HEAD_NO_HELMET."""
    heads = np.asarray(heads, float).reshape(-1, 4)
    helmets = np.asarray(helmets, float).reshape(-1, 4)
    if len(heads) == 0:
        return np.zeros(0, dtype=int)
    if len(helmets) == 0:
        return np.full(len(heads), HEAD_NO_HELMET)
    covered = overlap_coefficient(heads, helmets).max(axis=1) >= thr
    return np.where(covered, HEAD_HELMET, HEAD_NO_HELMET)


def read_yolo_labels(path: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        out.append((c, *yolo_to_xyxy(cx, cy, bw, bh, w, h)))
    return out


def _read_split_file(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {Path(line.strip()).stem for line in path.read_text().splitlines() if line.strip()}


def load(cfg: dict, limit: int | None = None) -> list[dict]:
    root = Path(cfg["root"])
    names = read_names(cfg["names_yaml"])
    i_head, i_helmet = index_of(names, "head"), index_of(names, "helmet")
    thr = float(cfg.get("helmet_overlap_threshold", 0.3))
    train = _read_split_file(root / "train_files.txt")
    val = _read_split_file(root / "val_files.txt")
    if not train and not val:
        raise FileNotFoundError(f"No train_files.txt / val_files.txt under {root}")

    images = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if limit:
        images = images[:limit]
    frames, unlisted = [], 0
    for img in images:
        w, h = image_size(img)
        raw = read_yolo_labels(root / "labels" / f"{img.stem}.txt", w, h)
        heads = np.array([b[1:] for b in raw if b[0] == i_head]).reshape(-1, 4)
        helmets = np.array([b[1:] for b in raw if b[0] == i_helmet]).reshape(-1, 4)
        cls = derive_helmet_labels(heads, helmets, thr)
        boxes = [[*map(float, hb), int(c)] for hb, c in zip(heads, cls)]
        if img.stem in val:
            orig = "val"
        elif img.stem in train:
            orig = "train"
        else:
            orig, unlisted = "train", unlisted + 1
        frames.append({
            "frame_id": f"sh17/{img.stem}", "image": str(img.resolve()), "width": w, "height": h,
            "source": "sh17", "orig_split": orig, "domain": "source", "boxes": boxes,
            "n_raw_helmets": int(len(helmets)),
        })
    if unlisted:
        LOG.warning("SH17: %d images were in neither split file; treated as train.", unlisted)
    LOG.info("SH17 class indices: head=%d helmet=%d (from %s)", i_head, i_helmet, cfg["names_yaml"])
    return frames
