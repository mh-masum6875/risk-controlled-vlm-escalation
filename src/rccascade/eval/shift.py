"""`rcc shift`: does the guarantee survive a dataset (source) shift, and how many target frames restore it?

Uses a dataset prepared with source/target domains (configs/datasets/cctv_gun_shift*.yaml): the detector is trained
on the source datasets, the pool holds held-out source frames and all frames of the target dataset. The study is
frame-level whatever `unit` says for the main analysis.

Scenarios
    source_to_source  calibrate on source frames, test on other source frames (in-domain reference)
    source_to_target  calibrate on source frames, test on all target frames
    target_recal      calibrate on k target frames (drawn from the calibration reservoir of a target partition),
                      test on the test reservoir of that partition; besides the standard methods, ours_transfer
                      picks a short list of settings on the source frames and certifies them on the k target frames
    target_one_video  per-video design: k frames drawn from ONE target video, tested on all
                      frames of all other target videos. One "partition" here is one calibration video.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..calib.ltt import estimate
from ..utils import LOG, results_dir, save_json, write_table
from .methods import SplitContext, choose, GUARANTEED, DELTA_FREE
from .design import deltas
from .run import PartitionContext, evaluate_tables, load_tables, metrics_row, summarize

SHIFT_METHODS = ("det_ltt", "verify_all", "ours_bonf", "ours_pt")
RECAL_METHODS = SHIFT_METHODS + ("ours_transfer",)


def run_shift(ds_cfg: dict, det: str, vlm: str, view: str, exp: dict, methods=None,
              n_splits: int | None = None) -> pd.DataFrame:
    t_start = time.perf_counter()
    if n_splits:
        exp = {**exp, "n_splits": n_splits}
    methods = list(methods or exp.get("shift", {}).get("methods", SHIFT_METHODS))
    t = load_tables(ds_cfg, det, vlm, view, exp, unit="frame")
    src = np.flatnonzero(t.domains == "source")
    tgt = np.flatnonzero(t.domains == "target")
    if len(src) == 0 or len(tgt) == 0:
        raise ValueError("The shift study needs both source and target frames in the pool.")
    LOG.info("Shift study: %d source units, %d target units", len(src), len(tgt))
    tag = {"dataset": ds_cfg["name"], "detector": det, "vlm": vlm, "view": view}
    parts = [
        evaluate_tables(t, exp, methods, {**tag, "scenario": "source_to_source"}, cal_rows_pool=src),
        evaluate_tables(t, exp, methods, {**tag, "scenario": "source_to_target"}, cal_rows_pool=src,
                        test_rows_fixed=tgt),
    ]
    parts += target_recalibration(t, exp, src, tgt, list(methods) + ["ours_transfer"], tag)
    parts.append(one_video_recalibration(t, exp, src, tgt, list(methods) + ["ours_transfer"], tag))
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    out = results_dir(ds_cfg["name"], det, vlm, view, exp.get("results_tag")) / "shift"
    write_table(df, out / "splits.parquet")
    summ = summarize(df)
    summ.to_csv(out / "summary.csv", index=False)
    save_json({**tag, "total_seconds": time.perf_counter() - t_start}, out / "timing.json")
    LOG.info("Wrote %s", out)
    return summ


def _shift_exp(exp: dict, **kw) -> dict:
    sh = exp.get("shift", {})
    return {**exp, "min_cal_units": int(sh.get("min_cal_units", 0)),
            "min_test_units": int(sh.get("min_test_units", 100)), **kw}


def target_recalibration(t, exp: dict, src: np.ndarray, tgt: np.ndarray, methods, tag: dict) -> list[pd.DataFrame]:
    """Calibrate on k labelled target frames and test on the held-out part of the target domain."""
    ks = exp.get("shift", {}).get("target_calibration_sizes", [50, 100, 250, 500])
    order_est = estimate(t, src)
    parts = []
    for k in ks:
        exp_k = _shift_exp(exp, calibration_sizes=[k], _order_est=order_est)
        parts.append(evaluate_tables(t, exp_k, methods, {**tag, "scenario": "target_recal", "k_target": k},
                                     cal_rows_pool=tgt))
    return parts


def one_video_recalibration(t, exp: dict, src: np.ndarray, tgt: np.ndarray, methods, tag: dict) -> pd.DataFrame:
    """k frames from one target video, test on every frame of the other target videos."""
    pv = exp.get("shift", {}).get("per_video", {})
    ks = pv.get("k", [50, 100, 250])
    max_videos, draws = int(pv.get("max_videos", 30)), int(pv.get("draws", 3))
    order_est = estimate(t, src)
    seed = int(exp.get("seed", 0))
    groups = t.groups[tgt]
    vids, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    min_test = int(exp.get("shift", {}).get("min_test_units", 100))
    alphas, betas, dl = exp["targets"]["alpha"], exp["targets"]["beta"], deltas(exp)
    rows = []
    for k in ks:
        eligible = np.flatnonzero(sizes >= k)
        if len(eligible) < 2:
            LOG.warning("Per-video design: fewer than 2 target videos have %d frames; k=%d skipped.", k, k)
            continue
        rng = np.random.default_rng([seed, 31337, k])
        chosen = rng.choice(eligible, size=min(max_videos, len(eligible)), replace=False)
        cfg = _shift_exp(exp, _order_est=order_est)
        for vi, v in enumerate(chosen):
            in_v = inv == v
            test = tgt[~in_v]
            if len(test) < min_test:
                continue
            pc = PartitionContext(t, test)
            pc.set_pool(tgt)   # the target pool (calibration video + the other videos)
            for d in range(draws):
                cal = rng.choice(tgt[in_v], size=k, replace=False)
                sub = rng.choice(len(test), min(300, len(test)), replace=False)
                ctx = SplitContext(t, cal, cfg, rng)
                base = {**tag, "scenario": "target_one_video", "k_target": k, "partition": vi, "draw": d,
                        "split": vi * draws + d, "n_cal": k, "n_cal_target": k, "n_test": len(test),
                        "calibration_video": str(vids[v])}
                for a in alphas:
                    for b in betas:
                        free: dict = {}
                        for delta in dl:
                            for m in methods:
                                if m in DELTA_FREE and m in free:
                                    ch = free[m]
                                else:
                                    ch = choose(m, ctx, a, b, delta)
                                    if m in DELTA_FREE:
                                        free[m] = ch
                                rows.append({**base, "method": m, "guaranteed": m in GUARANTEED, "alpha": a, "beta": b,
                                             "delta": delta, **metrics_row(t, ch, a, b, pc, sub, m)})
    return pd.DataFrame(rows)
