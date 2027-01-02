"""Pyro-SDIS (Pyronear with French fire services): wildfire smoke boxes from fixed hilltop cameras.

Layout written by pyro/download_pyro.py:
    <root>/metadata.csv                      name, file, split, partner, camera, date, width, height, n_boxes
    <root>/images/<split>/<name>.jpg         <name> = <partner-camera>__<original stem>
    <root>/labels/<split>/<name>.txt         YOLO format, class 0 = smoke; empty for frames without smoke
Output class: 0 = smoke (alert).
"""
from __future__ import annotations

import csv
from pathlib import Path

from ..utils import LOG
from .sh17 import read_yolo_labels


def load(cfg: dict, limit: int | None = None) -> list[dict]:
    root = Path(cfg["root"])
    frames, other = [], 0
    with open(root / "metadata.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            w, h = int(r["width"]), int(r["height"])
            lab = read_yolo_labels(root / "labels" / r["split"] / f"{r['name']}.txt", w, h)
            other += sum(1 for b in lab if b[0] != 0)
            frames.append({
                "frame_id": f"pyro/{r['name']}", "image": str((root / r["file"]).resolve()), "width": w,
                "height": h, "source": "pyro", "orig_split": r["split"],
                "camera": f"{r['partner']}|{r['camera']}",
                "boxes": [[float(x1), float(y1), float(x2), float(y2), 0] for c, x1, y1, x2, y2 in lab if c == 0]})
    if other:
        LOG.warning("Pyro-SDIS: %d boxes with a class other than 0 were ignored", other)
    LOG.info("Pyro-SDIS: %d frames, %d with smoke", len(frames), sum(bool(f["boxes"]) for f in frames))
    return frames[:limit] if limit else frames
