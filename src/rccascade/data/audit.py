"""Hand-check derived labels: draw boxes on a random sample and record agreement in a CSV.

    rcc audit --dataset sh17 --n 200          # writes images + audit.csv
    (open audit.csv, fill the `correct` column with 1 or 0 for each image)
    rcc audit-score --csv <path>/audit.csv    # agreement rate with a 95% Wilson interval
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..utils import LOG, dataset_dir, save_json
from .manifest import read_manifest

COLORS = [(230, 30, 30), (30, 170, 60), (30, 90, 230), (230, 160, 0)]


def draw(frame: dict, classes: list[str], max_side: int = 1024) -> Image.Image:
    im = Image.open(frame["image"]).convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    d = ImageDraw.Draw(im)
    lw = max(2, int(round(max(im.size) / 300)))
    for x1, y1, x2, y2, c in frame["boxes"]:
        col = COLORS[int(c) % len(COLORS)]
        d.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], outline=col, width=lw)
        d.text((x1 * scale + 3, max(0, y1 * scale - 12)), classes[int(c)], fill=col)
    return im


def audit(ds: str, classes: list[str], n: int = 200, split: str | None = None, seed: int = 0,
          require_boxes: bool = True) -> Path:
    frames = read_manifest(dataset_dir(ds) / "manifest.jsonl")
    pool = [f for f in frames if (split is None or f["split"] == split) and (f["boxes"] or not require_boxes)]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    out = dataset_dir(ds) / "audit"
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, i in enumerate(sorted(pick)):
        fr = pool[i]
        name = f"{k:04d}_{Path(fr['image']).stem}.jpg"
        draw(fr, classes).save(out / "images" / name, quality=90)
        counts = {c: sum(1 for b in fr["boxes"] if int(b[4]) == j) for j, c in enumerate(classes)}
        rows.append({"file": name, "frame_id": fr["frame_id"], **counts, "correct": "", "note": ""})
    with open(out / "audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    LOG.info("Audit sample: %d images -> %s (fill the `correct` column with 1/0)", len(rows), out)
    return out / "audit.csv"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def audit_score(csv_path: str | Path) -> dict:
    with open(csv_path, newline="", encoding="utf-8") as f:
        vals = [r["correct"].strip() for r in csv.DictReader(f) if r["correct"].strip() in ("0", "1")]
    k, n = sum(v == "1" for v in vals), len(vals)
    lo, hi = wilson(k, n)
    res = {"checked": n, "correct": k, "agreement": k / n if n else math.nan, "ci95": [lo, hi]}
    LOG.info("Label audit: %s", res)
    return res


# ---------------------------------------------------------------------------------------------------
# Head-level audit: 200 heads the rule labels "without helmet" and 200 labelled
# "with helmet", drawn from the pool, judged independently by two annotators.
#
#   rcc audit --dataset sh17 --level head --n 200   -> audit_heads/{images,crops}, annotator_A.csv, annotator_B.csv, key.csv
#   (each annotator fills `judgement` with helmet / no_helmet / unsure; do NOT open key.csv)
#   rcc audit-score --key key.csv --a annotator_A.csv --b annotator_B.csv
# ---------------------------------------------------------------------------------------------------
JUDGEMENTS = ("helmet", "no_helmet", "unsure")
HEAD_RULE = {0: "no_helmet", 1: "helmet"}   # derived class index -> rule label


def sample_heads(frames: list[dict], n_per_class: int, seed: int, split: str = "pool") -> list[dict]:
    """Random heads from pool frames: n_per_class with rule label no_helmet and n_per_class with helmet."""
    rng = np.random.default_rng(seed)
    heads = [{"frame_id": fr["frame_id"], "image": fr["image"], "box_idx": j, "box": [float(v) for v in b[:4]],
              "rule": HEAD_RULE[int(b[4])]}
             for fr in frames if fr["split"] == split for j, b in enumerate(fr["boxes"]) if int(b[4]) in HEAD_RULE]
    chosen = []
    for rule in ("no_helmet", "helmet"):
        pool = [h for h in heads if h["rule"] == rule]
        pick = rng.choice(len(pool), size=min(n_per_class, len(pool)), replace=False) if pool else []
        if len(pool) < n_per_class:
            LOG.warning("Only %d pool heads with rule label %s (wanted %d)", len(pool), rule, n_per_class)
        chosen += [pool[i] for i in sorted(pick)]
    return chosen


def _draw_head(h: dict, max_side: int = 1024) -> tuple[Image.Image, Image.Image]:
    im = Image.open(h["image"]).convert("RGB")
    x1, y1, x2, y2 = h["box"]
    pad = 0.6 * max(x2 - x1, y2 - y1)
    crop = im.crop((int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(im.width, x2 + pad)), int(min(im.height, y2 + pad))))
    scale = min(1.0, max_side / max(im.size))
    full = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale)))) if scale < 1 else im
    d = ImageDraw.Draw(full)
    d.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], outline=(230, 30, 30), width=max(2, int(round(max(full.size) / 300))))
    return full, crop


def audit_heads(ds: str, n_per_class: int = 200, seed: int = 0, split: str = "pool", annotators=("A", "B")) -> Path:
    frames = read_manifest(dataset_dir(ds) / "manifest.jsonl")
    heads = sample_heads(frames, n_per_class, seed, split)
    out = dataset_dir(ds) / "audit_heads"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    items = []
    for k, h in enumerate(heads):
        item = f"h{k:04d}"
        full, crop = _draw_head(h)
        full.save(out / "images" / f"{item}.jpg", quality=90)
        crop.save(out / "crops" / f"{item}.jpg", quality=92)
        items.append({"item_id": item, "frame_id": h["frame_id"], "box_idx": h["box_idx"], "rule": h["rule"]})
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "frame_id", "box_idx", "rule"])
        w.writeheader()
        w.writerows(items)
    for a_i, a in enumerate(annotators):
        order = np.random.default_rng(seed + 1 + a_i).permutation(len(items))
        with open(out / f"annotator_{a}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["item_id", "image", "crop", "judgement", "note"])
            w.writeheader()
            for i in order:
                it = items[i]["item_id"]
                w.writerow({"item_id": it, "image": f"images/{it}.jpg", "crop": f"crops/{it}.jpg", "judgement": "", "note": ""})
    LOG.info("Head audit: %d heads (%d per rule class) -> %s. Annotators fill `judgement` (%s); keep key.csv away from them.",
             len(items), n_per_class, out, "/".join(JUDGEMENTS))
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over equal-length label lists (any number of categories)."""
    n = len(a)
    if n == 0 or n != len(b):
        return math.nan
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def _read_judgements(path: str | Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        j = (r.get("judgement") or "").strip().lower()
        if j in JUDGEMENTS:
            out[r["item_id"]] = j
        elif j:
            raise ValueError(f"{path}: item {r['item_id']} has judgement {j!r}; allowed: {JUDGEMENTS}")
    return out


def _agree_block(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (rule label, judgement); 'unsure' counts as disagreement with the rule."""
    k, n = sum(r == j for r, j in pairs), len(pairs)
    lo, hi = wilson(k, n)
    return {"n": n, "agree": k, "rate": k / n if n else math.nan, "wilson95": [lo, hi],
            "n_unsure": sum(j == "unsure" for _, j in pairs)}


def audit_heads_score(key_csv: str | Path, a_csv: str | Path, b_csv: str | Path, out_json: str | Path | None = None) -> dict:
    """Head-level audit statistics. Written to `out_json` (default: audit_score.json next to key.csv) when given."""
    with open(key_csv, newline="", encoding="utf-8") as f:
        rule = {r["item_id"]: r["rule"] for r in csv.DictReader(f)}
    ja, jb = _read_judgements(a_csv), _read_judgements(b_csv)
    unknown = (set(ja) | set(jb)) - set(rule)
    if unknown:
        raise ValueError(f"Items not in the key: {sorted(unknown)[:5]}")
    both = sorted(set(ja) & set(jb))
    res: dict = {"n_items": len(rule), "n_judged_a": len(ja), "n_judged_b": len(jb), "n_judged_both": len(both)}
    for name, j in (("annotator_a", ja), ("annotator_b", jb)):
        res[name] = {cls: _agree_block([(rule[i], j[i]) for i in j if rule[i] == cls]) for cls in ("no_helmet", "helmet")}
        res[name]["kappa_vs_rule"] = cohen_kappa([rule[i] for i in j], [j[i] for i in j])
    # consensus: both annotators give the same judgement; counted against the rule
    cons = {cls: _agree_block([(rule[i], ja[i]) for i in both if rule[i] == cls and ja[i] == jb[i]]) for cls in ("no_helmet", "helmet")}
    for cls in cons:  # denominator = all items judged by both, items with annotator disagreement count as not agreeing
        tot = sum(1 for i in both if rule[i] == cls)
        k = cons[cls]["agree"]
        lo, hi = wilson(k, tot)
        cons[cls] = {"n": tot, "agree": k, "rate": k / tot if tot else math.nan, "wilson95": [lo, hi],
                     "n_annotators_disagree": sum(1 for i in both if rule[i] == cls and ja[i] != jb[i])}
    res["consensus"] = cons
    res["kappa_a_vs_b"] = cohen_kappa([ja[i] for i in both], [jb[i] for i in both])
    # Flat keys: the names `rcc report` copies into numbers.json under audit.* (docs/NUMBERS_KEYS.md).
    res["no_helmet"] = cons["no_helmet"]      # consensus agreement with the rule label "no helmet" (rate, wilson95, n, agree)
    res["helmet"] = cons["helmet"]
    ka, kb = res["annotator_a"]["kappa_vs_rule"], res["annotator_b"]["kappa_vs_rule"]
    res["kappa_vs_rule_a"], res["kappa_vs_rule_b"] = ka, kb
    res["kappa_vs_rule"] = float(np.mean([ka, kb])) if not (math.isnan(ka) or math.isnan(kb)) else math.nan
    res["raw_agreement_a_vs_b"] = (sum(ja[i] == jb[i] for i in both) / len(both)) if both else math.nan
    LOG.info("Head audit: %s", res)
    if out_json is not None:
        save_json(res, out_json)
    return res
