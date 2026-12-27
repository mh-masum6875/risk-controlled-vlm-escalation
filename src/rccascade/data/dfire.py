"""D-Fire (GAIA): fire and smoke boxes in YOLO format.

Any layout where images sit in folders named `images` with a sibling `labels` folder works, e.g.
    <root>/train/images, <root>/train/labels, <root>/test/images, <root>/test/labels
The split is read from the path (train / val / test). Images without a label file are negatives.

Which YOLO index is fire and which is smoke is not documented on the dataset page, so by default
it is inferred from box counts: the published totals are 14,692 fire and 11,865 smoke boxes.
Set `class_map: {fire: i, smoke: j}` in the config to override.

Output classes: 0 = fire, 1 = smoke (both are alert classes).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..utils import LOG
from .manifest import IMAGE_EXTS, image_size
from .sh17 import read_yolo_labels

PUBLISHED_COUNTS = {"fire": 14692, "smoke": 11865}
OUT = {"fire": 0, "smoke": 1}


def split_from_path(p: Path) -> str:
    parts = [s.lower() for s in p.parts]
    for key, names in (("test", ("test", "testing")), ("val", ("val", "valid", "validation")),
                       ("train", ("train", "training"))):
        if any(s in names for s in parts):
            return key
    return "unknown"


def infer_class_map(counts: Counter) -> dict[str, int]:
    if set(counts) - {0, 1}:
        raise ValueError(f"Unexpected D-Fire class indices {sorted(counts)}; set class_map in the config.")
    a, b = counts.get(0, 0), counts.get(1, 0)
    # assign fire to whichever index makes the counts closest to the published totals
    err_0fire = abs(a - PUBLISHED_COUNTS["fire"]) + abs(b - PUBLISHED_COUNTS["smoke"])
    err_1fire = abs(b - PUBLISHED_COUNTS["fire"]) + abs(a - PUBLISHED_COUNTS["smoke"])
    mapping = {"fire": 0, "smoke": 1} if err_0fire <= err_1fire else {"fire": 1, "smoke": 0}
    LOG.info("D-Fire box counts by raw index %s -> inferred %s (published: %s)",
             dict(counts), mapping, PUBLISHED_COUNTS)
    if a + b > 0 and abs(a + b - sum(PUBLISHED_COUNTS.values())) > 0.05 * sum(PUBLISHED_COUNTS.values()):
        LOG.warning("D-Fire total box count %d differs from the published %d; check the download "
                    "or set class_map explicitly.", a + b, sum(PUBLISHED_COUNTS.values()))
    return mapping


def load(cfg: dict, limit: int | None = None) -> list[dict]:
    root = Path(cfg["root"])
    image_dirs = sorted(d for d in root.rglob("images") if d.is_dir())
    if not image_dirs:
        raise FileNotFoundError(f"No folders named 'images' under {root}")
    items = []
    for d in image_dirs:
        for img in sorted(d.iterdir()):
            if img.suffix.lower() in IMAGE_EXTS:
                items.append((img, d.parent / "labels" / f"{img.stem}.txt"))
    if limit:
        items = items[:limit]

    raw_frames, counts, missing = [], Counter(), 0
    for img, lab in items:
        w, h = image_size(img)
        if not lab.exists():
            missing += 1
        boxes = read_yolo_labels(lab, w, h)
        counts.update(b[0] for b in boxes)
        raw_frames.append((img, w, h, boxes))
    if missing:
        LOG.warning("D-Fire: %d images have no label file; treated as negatives.", missing)

    cmap = cfg.get("class_map", "auto")
    cmap = infer_class_map(counts) if cmap in (None, "auto") else {k: int(v) for k, v in cmap.items()}
    raw_to_out = {cmap["fire"]: OUT["fire"], cmap["smoke"]: OUT["smoke"]}

    frames = []
    for img, w, h, boxes in raw_frames:
        frames.append({
            "frame_id": f"dfire/{img.stem}", "image": str(img.resolve()), "width": w, "height": h,
            "source": "dfire", "orig_split": split_from_path(img.relative_to(root)), "domain": "source",
            "boxes": [[*map(float, b[1:]), raw_to_out[b[0]]] for b in boxes],
        })
    LOG.info("D-Fire: %d images, original splits %s", len(frames), dict(Counter(f["orig_split"] for f in frames)))
    return frames
