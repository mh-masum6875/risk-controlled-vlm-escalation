"""`rcc make-unfiltered`: derive the "pool without the leakage filter" dataset from a prepared one.

`rcc prepare` already stores `split_unfiltered` on every frame: the split the frame would have had without the
pHash filter against the detector training split (pool frames removed as `pool_leak` are `pool` there; the
near-duplicate de-duplication is applied in both versions). This command writes a second manifest in which `split`
is that value, under the dataset name `<ds>_unfiltered`. Train and det_val frames are identical in both manifests,
so the detector trained on the main dataset is valid for the derived one: its folder is linked, not retrained.

Next steps for the derived dataset (GPU): `rcc extract`, `rcc score` (+ `score-merge`), then `rcc evaluate` with
configs/experiment_unfiltered.yaml. Nothing is written to the main dataset's folders.
"""
from __future__ import annotations

import os
import shutil
from collections import Counter

from ..utils import LOG, dataset_dir, detector_dir, save_json
from .manifest import read_manifest, summarize, write_manifest

SUFFIX = "_unfiltered"


def unfiltered_name(ds: str) -> str:
    return ds + SUFFIX


def link_detectors(src_ds: str, dst_ds: str) -> list[str]:
    """Make every trained detector of `src_ds` available under `dst_ds` (a directory symlink; a copy where
    symlinks are not allowed). Existing entries are left alone. Returns the detector names handled."""
    src_root, dst_root = detector_dir(src_ds, "x").parent, detector_dir(dst_ds, "x").parent
    done: list[str] = []
    if not src_root.exists():
        LOG.warning("No trained detectors under %s yet; link them later by rerunning this command.", src_root)
        return done
    dst_root.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in src_root.iterdir() if p.is_dir()):
        dst = dst_root / d.name
        if dst.exists() or dst.is_symlink():
            done.append(d.name)
            continue
        try:
            os.symlink(d.resolve(), dst, target_is_directory=True)
        except OSError:
            shutil.copytree(d, dst)
        done.append(d.name)
    return done


def make_unfiltered(ds: str, classes: list[str], name: str | None = None, link: bool = True) -> dict:
    if ds.endswith(SUFFIX):
        raise ValueError(f"{ds} is already an unfiltered dataset; give the prepared dataset (e.g. {ds[:-len(SUFFIX)]}).")
    out_name = name or unfiltered_name(ds)
    frames = read_manifest(dataset_dir(ds) / "manifest.jsonl")
    if not frames or any("split_unfiltered" not in f for f in frames):
        raise RuntimeError(f"{ds}: the manifest has no split_unfiltered field; rerun `rcc prepare --dataset {ds}`.")
    derived = []
    for f in frames:
        g = dict(f)
        g["split_main"] = f["split"]
        g["split"] = f["split_unfiltered"]
        derived.append(g)
    out = dataset_dir(out_name)
    write_manifest(derived, out / "manifest.jsonl")
    pool_main = sum(f["split"] == "pool" for f in frames)
    pool_new = sum(f["split"] == "pool" for f in derived)
    added = sum(f["split"] == "pool" and f["split_main"] != "pool" for f in derived)
    summary = {"derived_from": ds, "frames": dict(Counter(f["split"] for f in derived)),
               "pool_main": pool_main, "pool_unfiltered": pool_new, "pool_frames_added": added,
               "added_by_split_main": dict(Counter(f["split_main"] for f in derived if f["split"] == "pool" and f["split_main"] != "pool")),
               "summary": summarize(derived, classes)}
    detectors = link_detectors(ds, out_name) if link else []
    summary["detectors_linked"] = detectors
    save_json(summary, out / "summary.json")
    LOG.info("%s: pool %d -> %d frames (%d leaking frames kept); detectors linked: %s", out_name, pool_main, pool_new, added,
             ", ".join(detectors) or "none")
    return summary
