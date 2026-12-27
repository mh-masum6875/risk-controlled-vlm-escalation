"""`python -m rccascade.data.cv_folds --dataset sh17 --folds 5`: K cross-fitting datasets.

Every frame of the detector training split and of the pool (including the frames the pHash filter
or the de-duplication removed) goes to exactly one fold, whole coarse near-duplicate clusters at a
time, so a held-out frame never has a near-duplicate in the training part of its fold. Dataset
`<ds>_cv<i>` trains on the other folds (split train), holds fold i out as its pool (split pool,
one frame per fine near-duplicate cluster) and keeps the original det_val split unchanged.
The existing train, extract and score steps then run on each `<ds>_cv<i>` without change.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import yaml

from ..utils import LOG, dataset_dir, save_json
from .export import default_link_mode, export_coco, export_yolo
from .manifest import read_manifest, summarize, write_manifest

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "datasets"
UNIVERSE = ("train", "pool", "pool_leak", "pool_dup")


def build(ds: str, folds: int = 5, seed: int = 0, export: bool = True) -> dict:
    cfg_path = CONFIGS / f"{ds}.yaml"
    text = cfg_path.read_text()
    classes = yaml.safe_load(text)["classes"]
    frames = read_manifest(dataset_dir(ds) / "manifest.jsonl")
    univ = [f for f in frames if f["split"] in UNIVERSE]
    rng = random.Random(seed)
    clusters: dict = defaultdict(list)
    for f in univ:
        clusters[f["coarse_group"]].append(f["frame_id"])
    keys = sorted(clusters)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(clusters[k]))
    load = [0] * folds
    fold_of = {}
    for k in keys:
        i = min(range(folds), key=lambda j: load[j])
        fold_of[k] = i
        load[i] += len(clusters[k])
    frame_fold = {f["frame_id"]: fold_of[f["coarse_group"]] for f in univ}
    report = {"dataset": ds, "folds": folds, "seed": seed, "universe": len(univ), "fold_sizes": load, "per_fold": []}
    for i in range(folds):
        held = [f for f in univ if frame_fold[f["frame_id"]] == i]
        rng.shuffle(held)
        seen, keep = set(), set()
        for f in held:
            if f["dup_cluster"] not in seen:
                seen.add(f["dup_cluster"])
                keep.add(f["frame_id"])
        out_frames = []
        for f in frames:
            g = dict(f)
            if f["split"] == "det_val":
                pass
            elif f["frame_id"] in frame_fold:
                if frame_fold[f["frame_id"]] == i:
                    g["split"] = "pool" if f["frame_id"] in keep else "pool_dup"
                else:
                    g["split"] = "train"
            else:
                continue
            g["split_unfiltered"] = g["split"]
            g["leaks_train"] = False
            out_frames.append(g)
        name = f"{ds}_cv{i}"
        out = dataset_dir(name)
        out.mkdir(parents=True, exist_ok=True)
        write_manifest(out_frames, out / "manifest.jsonl")
        summary = summarize(out_frames, classes)
        summary["cv"] = {"source": ds, "fold": i, "folds": folds, "seed": seed}
        save_json(summary, out / "summary.json")
        (CONFIGS / f"{name}.yaml").write_text(text.replace(f"name: {ds}\n", f"name: {name}\n", 1))
        if export:
            mode = default_link_mode()
            export_yolo(out_frames, classes, out / "yolo", mode)
            export_coco(out_frames, classes, out / "coco", mode)
        n = {s: sum(g["split"] == s for g in out_frames) for s in ("train", "det_val", "pool", "pool_dup")}
        report["per_fold"].append({"name": name, **n})
        LOG.info("%s: %s", name, n)
    save_json(report, dataset_dir(ds) / "cv_folds.json")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    build(a.dataset, a.folds, a.seed, export=not a.no_export)


if __name__ == "__main__":
    main()
