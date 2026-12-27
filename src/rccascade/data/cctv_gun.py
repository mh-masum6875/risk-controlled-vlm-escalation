"""CCTV-Gun (Yellapragada et al.): handgun boxes on real CCTV frames from USRT and UCF.

Follow `dataset_instructions.md` in https://github.com/srikarym/CCTV-Gun to download the three source
datasets and run its copy scripts. The expected layout is the repo's `data/` folder:
    <root>/{usrt,ucf}/images/...
    <root>/{usrt,ucf}/annotation_detection/annotations_{train,val,test,all}.json   (COCO)
    <root>/all_images/...                                                              (optional)

Output classes: 0 = handgun (alert), 1 = person.
`split_map` in the config maps (source, original split) to our split; `domain` maps source to
source/target for the camera-shift study.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..utils import LOG

OUT = {"handgun": 0, "person": 1}


def category_map(categories: list[dict]) -> dict[int, int]:
    out = {}
    for c in categories:
        name = str(c["name"]).lower()
        if "gun" in name or "pistol" in name or "weapon" in name:
            out[int(c["id"])] = OUT["handgun"]
        elif "person" in name or "people" in name or "human" in name:
            out[int(c["id"])] = OUT["person"]
    if OUT["handgun"] not in out.values():
        raise ValueError(f"No handgun category among {[c['name'] for c in categories]}")
    return out


def resolve_image(root: Path, source: str, file_name: str) -> Path | None:
    for cand in (root / source / "images" / file_name, root / "all_images" / file_name,
                 root / source / "images" / Path(file_name).name, root / "all_images" / Path(file_name).name,
                 root / file_name):
        if cand.exists():
            return cand
    return None


def load(cfg: dict, limit: int | None = None) -> list[dict]:
    root = Path(cfg["root"])
    split_map: dict = cfg["split_map"]
    domains: dict = cfg.get("domain", {})
    frames: dict[str, dict] = {}
    missing = 0
    for source, mapping in split_map.items():
        ann_dir = root / source / "annotation_detection"
        for orig_split in mapping:
            path = ann_dir / f"annotations_{orig_split}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            coco = json.loads(path.read_text())
            cmap = category_map(coco["categories"])
            by_image: dict[int, list] = {}
            for a in coco["annotations"]:
                if int(a["category_id"]) not in cmap:
                    continue
                x, y, w, h = a["bbox"]
                by_image.setdefault(a["image_id"], []).append([x, y, x + w, y + h, cmap[int(a["category_id"])]])
            for im in coco["images"]:
                img = resolve_image(root, source, im["file_name"])
                if img is None:
                    missing += 1
                    continue
                fid = f"{source}/{Path(im['file_name']).stem}"
                if fid in frames:  # e.g. present in both annotations_all and a split file
                    continue
                frames[fid] = {
                    "frame_id": fid, "image": str(img.resolve()), "width": int(im["width"]),
                    "height": int(im["height"]), "source": source, "orig_split": orig_split,
                    "domain": domains.get(source, "source"),
                    "boxes": [[float(v) for v in b[:4]] + [int(b[4])] for b in by_image.get(im["id"], [])],
                }
            LOG.info("CCTV-Gun %s/%s: %d images", source, orig_split, len(coco["images"]))
    if missing:
        LOG.warning("CCTV-Gun: %d annotated images were not found on disk (run the repo's copy scripts).", missing)
    out = list(frames.values())
    return out[:limit] if limit else out


def our_split(cfg: dict, frame: dict) -> str:
    return cfg["split_map"][frame["source"]][frame["orig_split"]]
