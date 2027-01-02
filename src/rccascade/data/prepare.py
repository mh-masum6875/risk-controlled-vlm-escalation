"""`rcc prepare`: raw dataset -> manifest with splits and groups -> YOLO + COCO exports."""
from __future__ import annotations

import numpy as np

from ..utils import LOG, dataset_dir, save_json
from . import cctv_gun, dfire, pyro_sdis, sh17
from .export import assign_export_names, default_link_mode, export_coco, export_yolo
from .grouping import assign_groups, min_hamming_to
from .manifest import summarize, write_manifest

LOADERS = {"sh17": sh17.load, "dfire": dfire.load, "cctv_gun": cctv_gun.load, "pyro_sdis": pyro_sdis.load}


def map_split(cfg: dict, frame: dict) -> str:
    sm = cfg["split_map"]
    first = next(iter(sm.values()))
    table = sm[frame["source"]] if isinstance(first, dict) else sm
    return table.get(frame["orig_split"], "unused")


def carve_det_val(frames: list[dict], fraction: float, seed: int) -> None:
    """Move whole groups from train to det_val until `fraction` of train frames are moved."""
    train = [f for f in frames if f["split"] == "train"]
    groups = sorted({f["group"] for f in train})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    sizes: dict[str, int] = {}
    for f in train:
        sizes[f["group"]] = sizes.get(f["group"], 0) + 1
    target, moved, chosen = fraction * len(train), 0, set()
    for g in groups:
        if moved >= target:
            break
        chosen.add(g)
        moved += sizes[g]
    for f in train:
        if f["group"] in chosen:
            f["split"] = "det_val"
    LOG.info("Carved det_val: %d of %d train frames (%d groups)", moved, len(train), len(chosen))


def dedup_pool(frames: list[dict], seed: int, field: str = "split") -> int:
    """Keep one random frame per near-duplicate cluster inside the calibration/test pool.

    Operates on the value `frame[field]` ("split" or "split_unfiltered"); returns the number dropped."""
    rng = np.random.default_rng(seed)
    by_cluster: dict[int, list[dict]] = {}
    for f in frames:
        if f[field] == "pool":
            by_cluster.setdefault(f["dup_cluster"], []).append(f)
    dropped = 0
    for members in by_cluster.values():
        if len(members) > 1:
            keep = int(rng.integers(len(members)))
            for i, f in enumerate(members):
                if i != keep:
                    f[field] = "pool_dup"
                    dropped += 1
    LOG.info("Pool de-duplication (%s): dropped %d near-duplicate frames", field, dropped)
    return dropped


def flag_training_leakage(frames: list[dict], max_hamming: int = 4) -> None:
    """Set `leak_dist` (minimum pHash Hamming distance to any frame of the detector training split, 64 if
    none) and `leaks_train` (leak_dist <= max_hamming) on every frame whose split is "pool"."""
    hashes = np.array([int(f["phash"], 16) if f.get("phash") else 0 for f in frames], dtype=np.uint64)
    bad = np.array([not f.get("phash") for f in frames])
    train = np.array([i for i, f in enumerate(frames) if f["split"] == "train" and not bad[i]], dtype=int)
    pool = np.array([i for i, f in enumerate(frames) if f["split"] == "pool"], dtype=int)
    d = min_hamming_to(hashes, pool, train)
    for f in frames:
        f["leak_dist"], f["leaks_train"] = 64, False
    for i, dist in zip(pool, d):
        frames[i]["leak_dist"] = int(dist)
        frames[i]["leaks_train"] = bool(dist <= max_hamming and not bad[i])


def _n_distinct(frames: list[dict], field: str, pred=lambda f: True) -> int:
    return len({f[field] for f in frames if pred(f)})


def group_counts(frames: list[dict], pool_field: str) -> dict:
    sel = [f for f in frames if f[pool_field] == "pool"]
    return {"frames": len(sel),
            "video_keys": _n_distinct(sel, "video_key", lambda f: f["has_video_key"]),
            "frames_with_video_key": sum(f["has_video_key"] for f in sel),
            "scene_keys": _n_distinct(sel, "scene_key", lambda f: f["has_scene_key"]),
            "frames_with_scene_key": sum(f["has_scene_key"] for f in sel),
            "fine_groups": _n_distinct(sel, "group"),
            "dup_clusters": _n_distinct(sel, "dup_cluster"),
            "coarse_groups": _n_distinct(sel, "coarse_group")}


def prepare(cfg: dict, limit: int | None = None, workers: int = 8, link_mode: str | None = None,
            skip_export: bool = False, leakage_filter: bool | None = None) -> dict:
    name = cfg["name"]
    loader = LOADERS[cfg["loader"]]
    frames = loader(cfg, limit=limit)
    if not frames:
        raise RuntimeError(f"No frames loaded for {name}; check `root` in its config.")
    for f in frames:
        f["split"] = map_split(cfg, f)
    gstats = assign_groups(frames, cfg, workers=workers)
    gstats.pop("hashes", None)
    seed = int(cfg.get("seed", 0))
    if not any(f["split"] == "det_val" for f in frames) and cfg.get("det_val_fraction", 0.1) > 0:
        carve_det_val(frames, float(cfg.get("det_val_fraction", 0.1)), seed)

    apply_leak = bool(cfg.get("leakage_filter", True)) if leakage_filter is None else bool(leakage_filter)
    leak_h = int(cfg.get("leakage_hamming", 4))
    pool_mapped = sum(f["split"] == "pool" for f in frames)
    # unfiltered version: de-duplication only (v0 behaviour)
    for f in frames:
        f["split_unfiltered"] = f["split"]
    dedup_u = dedup_pool(frames, seed, "split_unfiltered") if cfg.get("pool_dedup", True) else 0
    # filtered version (primary): remove pool frames that have a near-duplicate in the detector training split
    flag_training_leakage(frames, leak_h)
    n_leak = 0
    if apply_leak:
        for f in frames:
            if f["split"] == "pool" and f["leaks_train"]:
                f["split"] = "pool_leak"
                n_leak += 1
    n_leak_flagged = sum(f["leaks_train"] for f in frames)
    dedup_f = dedup_pool(frames, seed) if cfg.get("pool_dedup", True) else 0
    assign_export_names(frames)

    out = dataset_dir(name)
    write_manifest(frames, out / "manifest.jsonl")
    summary = summarize(frames, cfg["classes"])
    summary["groups_in_pool"] = len({f["group"] for f in frames if f["split"] == "pool"})
    after_leak = pool_mapped - n_leak
    summary["groups"] = {"pool": group_counts(frames, "split"), "pool_unfiltered": group_counts(frames, "split_unfiltered")}
    summary["dedup"] = {
        "pool_mapped": pool_mapped, "removed": dedup_f, "fraction_removed": dedup_f / after_leak if after_leak else 0.0,
        "removed_unfiltered": dedup_u, "fraction_removed_unfiltered": dedup_u / pool_mapped if pool_mapped else 0.0,
        "pool_final": sum(f["split"] == "pool" for f in frames),
        "pool_final_unfiltered": sum(f["split_unfiltered"] == "pool" for f in frames)}
    summary["cluster_stats"] = {k: v for k, v in gstats.items() if k in ("fine", "coarse")}
    summary["key_coverage"] = {"video": gstats["video_keys"], "scene": gstats["scene_keys"]}
    summary["leakage"] = {
        "hamming": leak_h, "filter_applied": apply_leak, "reference_split": "train",
        "pool_mapped": pool_mapped, "n_leaking": n_leak_flagged,
        "fraction_leaking": n_leak_flagged / pool_mapped if pool_mapped else 0.0,
        "removed": n_leak, "pool_final": summary["dedup"]["pool_final"],
        "pool_final_unfiltered": summary["dedup"]["pool_final_unfiltered"]}
    save_json(summary, out / "summary.json")
    LOG.info("Summary for %s: %s", name, summary)
    if not skip_export:
        mode = link_mode or default_link_mode()
        export_yolo(frames, cfg["classes"], out / "yolo", mode)
        export_coco(frames, cfg["classes"], out / "coco", mode)
    return summary
