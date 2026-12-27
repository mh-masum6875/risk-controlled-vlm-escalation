"""Feasibility map and required calibration size.

For every calibration set of the evaluation design (the same partitions and draws as `evaluate_tables`, so the same
splits) and for a finer (alpha, beta) grid than the evaluation targets, record whether Learn then Test with
Bonferroni finds at least one valid setting, for each delta. `ours_bonf` tests the full grid, `det_ltt` the
detector-only settings. Feasibility of Bonferroni needs no selection, only the smallest of the combined p-values
max(p_FA, p_miss) over the allowed settings compared with delta / m.

Outputs
    feasibility.csv   method, n_cal_target, alpha, beta, delta, feasible_rate (+ partition-bootstrap interval)
    required_n.csv    smallest allowed n with feasible_rate >= 0.5 and >= 0.9 for each (method, alpha, beta, delta)
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ..calib.ltt import estimate
from ..calib.pvalues import PVALUES
from .design import allowed_sizes, deltas, design, group_split
from .stats import partition_bootstrap

DEFAULT_ALPHA = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2]
DEFAULT_BETA = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def feasibility_map(t, exp: dict, tag: dict | None = None, methods=("ours_bonf", "det_ltt")):
    cfg = exp.get("feasibility") if isinstance(exp.get("feasibility"), dict) else {}
    alphas = cfg.get("alpha", DEFAULT_ALPHA)
    betas = cfg.get("beta", DEFAULT_BETA)
    sizes_all = sorted(set(exp["calibration_sizes"]) | set(cfg.get("extra_sizes", [4000])))
    dl = deltas(exp)
    dz = design(exp)
    P, D, seed = dz["partitions"], dz["draws"], dz["seed"]
    pv = PVALUES[exp.get("pvalue", "hb")]
    g = t.grid
    masks = {"ours_bonf": np.ones(len(g), bool), "det_ltt": g.is_detector_only}
    pool = np.arange(t.n_frames)
    acc: dict = {}
    for r in range(P):
        prng = np.random.default_rng([seed, 7919, r])
        cal_loc, test_loc = group_split(t.groups[pool], int(np.ceil(dz["reservoir_fraction"] * len(pool))), prng)
        cal_res = pool[cal_loc]
        for n in allowed_sizes(sizes_all, len(cal_res), dz):
            for d in range(D):
                rng = np.random.default_rng([seed, n, r, d])
                cl, _ = group_split(t.groups[cal_res], n, rng)
                est = estimate(t, cal_res[cl])
                p_fa = {a: pv(est.fa, est.n_fa, a) for a in alphas}
                p_m = {b: pv(est.miss, est.n_miss, b) for b in betas}
                for m in methods:
                    mask = masks[m]
                    k = int(mask.sum())
                    if k == 0:
                        continue
                    for a, b in itertools.product(alphas, betas):
                        pmin = float(np.max([p_fa[a][mask], p_m[b][mask]], axis=0).min())
                        for delta in dl:
                            e = acc.setdefault((m, n, a, b, delta, r), [0, 0])
                            e[0] += int(pmin <= delta / k)
                            e[1] += 1
    rows = [dict(zip(("method", "n_cal_target", "alpha", "beta", "delta", "partition"), k), feasible=v[0], splits=v[1])
            for k, v in acc.items()]
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(rows)
    brng = np.random.default_rng(seed)
    out = []
    for k, g_ in df.groupby(["method", "n_cal_target", "alpha", "beta", "delta"]):
        lo, hi = partition_bootstrap(g_.feasible.to_numpy(), g_.splits.to_numpy(), brng, 1000)
        out.append({**(tag or {}), **dict(zip(("method", "n_cal_target", "alpha", "beta", "delta"), k)),
                    "feasible_rate": g_.feasible.sum() / g_.splits.sum(), "feasible_ci_lo": lo, "feasible_ci_hi": hi,
                    "splits": int(g_.splits.sum())})
    fm = pd.DataFrame(out)
    req = []
    for k, g_ in fm.groupby(["method", "alpha", "beta", "delta"]):
        g_ = g_.sort_values("n_cal_target")
        row = {**(tag or {}), **dict(zip(("method", "alpha", "beta", "delta"), k))}
        for thr in (0.5, 0.9):
            ok = g_[g_.feasible_rate >= thr]
            row[f"n_feasible_{int(thr * 100)}"] = int(ok.n_cal_target.iloc[0]) if len(ok) else np.nan
        row["largest_n_tried"] = int(g_.n_cal_target.max())
        req.append(row)
    return fm, pd.DataFrame(req)
