"""Export the manifest to Ultralytics YOLO and COCO (RF-DETR) layouts using links, not copies."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import yaml

from ..utils import LOG

YOLO_SPLITS = {"train": "train", "det_val": "val", "pool": "pool"}
COCO_SPLITS = {"train": "train", "det_val": "valid", "pool": "test"}


def default_link_mode() -> str:
    return "copy" if os.name == "nt" else "symlink"


def link_or_copy(src: str | Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(Path(src).resolve())
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def export_name(frame: dict) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(frame["image"]).stem)
    return f"{frame['source']}__{stem}{Path(frame['image']).suffix.lower()}"


def assign_export_names(frames: list[dict]) -> None:
    seen: dict[str, int] = {}
    for fr in frames:
        name = export_name(fr)
        if name in seen:
            seen[name] += 1
            p = Path(name)
            name = f"{p.stem}__{seen[name]}{p.suffix}"
        else:
            seen[name] = 0
        fr["export_name"] = name


def export_yolo(frames: list[dict], classes: list[str], out_dir: Path, link_mode: str) -> Path:
    out_dir = Path(out_dir)
    n = 0
    for fr in frames:
        sub = YOLO_SPLITS.get(fr["split"])
        if sub is None:
            continue
        img_dst = out_dir / "images" / sub / fr["export_name"]
        link_or_copy(fr["image"], img_dst, link_mode)
        lab = out_dir / "labels" / sub / f"{Path(fr['export_name']).stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        w, h = fr["width"], fr["height"]
        lines = []
        for x1, y1, x2, y2, c in fr["boxes"]:
            x1, x2 = max(0.0, x1), min(float(w), x2)
            y1, y2 = max(0.0, y1), min(float(h), y2)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        lab.write_text("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(out_dir.resolve()), "train": "images/train", "val": "images/val", "test": "images/pool",
        "names": {i: c for i, c in enumerate(classes)},
    }, sort_keys=False))
    LOG.info("YOLO export: %d images -> %s", n, out_dir)
    return data_yaml


def export_coco(frames: list[dict], classes: list[str], out_dir: Path, link_mode: str) -> Path:
    """RF-DETR layout: <out>/{train,valid,test}/_annotations.coco.json with the images alongside.

    Category ids are 0..K-1 in the order of `classes`; candidate extraction checks the class-id
    convention of the trained model on det_val frames before using it.
    """
    out_dir = Path(out_dir)
    cats = [{"id": i, "name": c, "supercategory": "object"} for i, c in enumerate(classes)]
    per_split: dict[str, dict] = {s: {"images": [], "annotations": [], "categories": cats} for s in COCO_SPLITS.values()}
    ann_id = 0
    for fr in frames:
        sub = COCO_SPLITS.get(fr["split"])
        if sub is None:
            continue
        link_or_copy(fr["image"], out_dir / sub / fr["export_name"], link_mode)
        d = per_split[sub]
        img_id = len(d["images"])
        d["images"].append({"id": img_id, "file_name": fr["export_name"], "width": fr["width"], "height": fr["height"]})
        for x1, y1, x2, y2, c in fr["boxes"]:
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            d["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": int(c),
                                     "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0})
            ann_id += 1
    for sub, d in per_split.items():
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
        (out_dir / sub / "_annotations.coco.json").write_text(json.dumps(d))
    LOG.info("COCO export -> %s (%s)", out_dir, {k: len(v["images"]) for k, v in per_split.items()})
    return out_dir
