"""`rcc evaluate`: repeated reservoir-partition evaluation of every method and target.

For each partition r = 1..P the pool is split at random, whole groups at a time, into a calibration reservoir and a
test reservoir. Calibration sets of size n are drawn without replacement from the calibration reservoir only
(`draws_per_partition` draws per n and partition). Each method picks λ on the calibration set only. A split
violates a target when the finite-population risk of the selected setting on the WHOLE test reservoir exceeds it
(`violation`); the risk on a random 300-unit test subsample is kept as a descriptive second version
(`violation_sub`). A split with no valid setting deploys nothing and counts as no violation; it is reported as
infeasible. Intervals are bootstrapped over partitions (one partition = one cluster); Clopper-Pearson intervals
that treat all splits as independent are given for reference only.

Outputs under results/<dataset>/<detector>/<vlm>/<view>/:
    splits.parquet  summary.csv  meta.json                       (one row per split; summary per method, target and size)
    paired_cost.csv  feasibility.csv  required_n.csv  effective_hypotheses.csv  diagnostics.json
    prevalence/{splits.parquet,summary.csv}                      (when `prevalence` is configured)
    alt_unit_<unit>/{splits.parquet,summary.csv}                 (unit sensitivity, when configured)
"""
from __future__ import annotations

import itertools
import os
import platform
import time

import numpy as np
import pandas as pd

from ..calib.grid import build_grid
from ..calib.ltt import effective_hypotheses, estimate
from ..calib.tables import LossTables, aggregate_by_group, build_tables, frames_per_unit
from ..utils import LOG, candidates_dir, dataset_dir, read_table, results_dir, save_json, write_table
from .design import allowed_sizes, deltas, design, group_split, main_delta
from .methods import ALL_METHODS, DELTA_FREE, EVAL_METHODS, GUARANTEED, POOLED, SplitContext, choose
from .stats import auroc, clopper_pearson, paired_cost, partition_bootstrap

__all__ = ["group_split", "evaluate_tables", "summarize", "load_tables", "run", "ALL_METHODS", "GUARANTEED"]

PAIRS = [("ours_bonf", "verify_all"), ("ours_bonf", "best_f1_gate_all"), ("ours_bonf", "fused_ltt"),
         ("ours_bonf", "gate_ltt"), ("ours_bonf", "ctd_adapted"), ("ours_pt", "verify_all"),
         ("ours_pt", "best_f1_gate_all"), ("ours_pt", "ours_bonf"), ("ours_bonf_wsr", "ours_bonf"),
         ("ours_pt_wsr", "ours_pt"), ("ours_pt_prec", "ours_pt")]
EPS = 1e-12


class PartitionContext:
    """Quantities of one test reservoir, shared by all splits of the partition."""

    def __init__(self, t: LossTables, test_rows: np.ndarray):
        self.test = np.asarray(test_rows)
        self.pool: np.ndarray | None = None   # calibration + test reservoir of the partition (set_pool)
        self._est: dict = {}
        self._mat: dict = {}
        _, self.ginv = np.unique(t.groups[self.test], return_inverse=True)
        self.gcount = np.bincount(self.ginv)

    def set_pool(self, rows: np.ndarray) -> None:
        """Rows of the whole pool population of this partition (calibration reservoir + test reservoir)."""
        self.pool = np.asarray(rows)
        self._est = {k: v for k, v in self._est.items() if not (isinstance(k, tuple) and k and k[0] == "pool")}

    def est_pool(self, tab):
        k = ("pool", id(tab))
        if k not in self._est:
            self._est[k] = estimate(tab, self.pool)
        return self._est[k]

    def est_pool_pooled(self, tab, alpha):
        k = ("pool", id(tab), alpha)
        if k not in self._est:
            self._est[k] = estimate(tab, self.pool, alpha)
        return self._est[k]

    def est(self, tab):
        k = id(tab)
        if k not in self._est:
            self._est[k] = estimate(tab, self.test)
        return self._est[k]

    def est_pooled(self, tab, alpha):
        k = (id(tab), alpha)
        if k not in self._est:
            self._est[k] = estimate(tab, self.test, alpha)
        return self._est[k]

    def mats(self, tab):
        """(false-alert losses, miss losses) of the test rows, column-contiguous."""
        k = id(tab)
        if k not in self._mat:
            self._mat[k] = (np.asfortranarray(tab.fa[self.test]), np.asfortranarray(tab.miss[self.test]))
        return self._mat[k]


def _group_risk(pc: PartitionContext, tab, idx, alpha, beta) -> dict:
    fa, miss = pc.mats(tab)
    gi, gc = pc.ginv, pc.gcount
    g_fa = np.bincount(gi, weights=fa[:, idx].astype(np.float64), minlength=len(gc)) / gc
    out = {"n_test_groups": len(gc), "grp_fa_exceed": float((g_fa > alpha + EPS).mean()),
           "grp_fa_q90": float(np.quantile(g_fa, 0.9))}
    if beta is not None:
        m = miss[:, idx].astype(np.float64)
        ok = ~np.isnan(m)
        if ok.any():
            c = np.bincount(gi[ok], minlength=len(gc))
            s = np.bincount(gi[ok], weights=m[ok], minlength=len(gc))
            has = c > 0
            g_m = s[has] / c[has]
            out.update(grp_miss_exceed=float((g_m > beta + EPS).mean()), grp_miss_q90=float(np.quantile(g_m, 0.9)),
                       n_test_groups_gt=int(has.sum()))
    return out


def metrics_row(t: LossTables, ch, alpha: float, beta: float | None, pc: PartitionContext, sub: np.ndarray,
                method: str) -> dict:
    if ch.infeasible:
        return {"infeasible": True, "violation": False, "viol_fa": False, "viol_miss": False, "viol_pooled": False,
                "violation_sub": False, "violation_pool": False}
    fa_l, mi_l, fa_s, mi_s = [], [], [], []
    tp = al = cost = n_gt = 0.0
    for tab, idx in ch.parts:
        e = pc.est(tab)
        fa_l.append(float(e.fa[idx]))
        mi_l.append(float(e.miss[idx]))
        tp += e.tp[idx]
        al += e.alerts[idx]
        cost += float(e.cost[idx])
        n_gt += float(e.n_gt)
        fa_m, mi_m = pc.mats(tab)
        fa_s.append(float(fa_m[sub, idx].mean()))
        ms = mi_m[sub, idx]
        ms = ms[~np.isnan(ms)]
        mi_s.append(float(ms.mean()) if len(ms) else np.nan)
    r_fa, r_fa_s = max(fa_l), max(fa_s)
    r_miss = np.nan if np.isnan(mi_l).all() else float(np.nanmax(mi_l))
    r_miss_s = np.nan if np.isnan(mi_s).all() else float(np.nanmax(mi_s))
    v_pool = False
    single = len(ch.parts) == 1
    tab0, idx0 = ch.parts[0]
    if single:
        v_pool = bool(pc.est_pooled(tab0, alpha).fa[idx0] > alpha + EPS)
    viol_fa = bool(r_fa > alpha + EPS)
    viol_miss = bool(beta is not None and not np.isnan(r_miss) and r_miss > beta + EPS)
    primary_fa = v_pool if (ch.pooled and single) else viol_fa
    pool_cols: dict = {}
    if pc.pool is not None:   # judged against the mean over the whole pool (calibration + test reservoirs), not on the test reservoir alone
        fa_p, mi_p = [], []
        for tab, idx in ch.parts:
            e = pc.est_pool(tab)
            fa_p.append(float(e.fa[idx]))
            mi_p.append(float(e.miss[idx]))
        r_fa_p = max(fa_p)
        r_miss_p = np.nan if np.isnan(mi_p).all() else float(np.nanmax(mi_p))
        fa_over = (bool(pc.est_pool_pooled(tab0, alpha).fa[idx0] > alpha + EPS) if (ch.pooled and single)
                   else bool(r_fa_p > alpha + EPS))
        miss_over = bool(beta is not None and not np.isnan(r_miss_p) and r_miss_p > beta + EPS)
        pool_cols = {"violation_pool": bool(fa_over or miss_over), "R_FA_pool": r_fa_p, "R_miss_pool": r_miss_p}
    row = {"infeasible": False, "R_FA": r_fa, "R_miss": r_miss, "precision": tp / al if al > 0 else np.nan,
           "recall": tp / n_gt if n_gt > 0 else np.nan, "calls_per_1k": 1000.0 * cost,
           "viol_fa": viol_fa, "viol_miss": viol_miss, "viol_pooled": v_pool,
           "violation": bool(primary_fa or viol_miss),
           "R_FA_sub": r_fa_s, "R_miss_sub": r_miss_s,
           "violation_sub": bool(r_fa_s > alpha + EPS or (beta is not None and not np.isnan(r_miss_s) and r_miss_s > beta + EPS)),
           "risk_type": "pooled" if ch.pooled else "frame", **pool_cols}
    if single:
        row.update(tab0.grid.describe(idx0))
        row["lambda_idx"] = idx0
        row.update(_group_risk(pc, tab0, idx0, alpha, beta))
        if tab0 is t and t.by_class:
            for k, tk in t.by_class.items():
                ek = pc.est(tk)
                row[f"R_FA_c{k}"] = float(ek.fa[idx0])
                row[f"R_miss_c{k}"] = float(ek.miss[idx0])
    elif method == "ours_per_class":
        for (tab, idx), k in zip(ch.parts, sorted(t.by_class)):
            e = pc.est(tab)
            row[f"R_FA_c{k}"], row[f"R_miss_c{k}"] = float(e.fa[idx]), float(e.miss[idx])
    return row


def _usable(methods, t: LossTables) -> list[str]:
    out = []
    for m in methods:
        if m == "ours_per_class" and not t.by_class:
            LOG.info("Skipping ours_per_class: this pool has a single alert class.")
        elif m == "fused_ltt" and "fused" not in t.extra:
            LOG.warning("Skipping fused_ltt: no fused-score table attached (build_tables(extras=True)).")
        else:
            out.append(m)
    return out


def evaluate_tables(t: LossTables, exp: dict, methods=None, tag: dict | None = None,
                    cal_rows_pool: np.ndarray | None = None, test_rows_fixed: np.ndarray | None = None,
                    collect: dict | None = None) -> pd.DataFrame:
    """Run all partitions, draws, targets, δ values and methods.

    By default the pool is all rows of `t`. `cal_rows_pool` restricts the pool that is partitioned;
    `test_rows_fixed` replaces the test reservoir by a fixed set (shift study). `collect`, if a dict, receives
    'effective' (effective hypotheses per calibration set) and 'allowed_n'.
    """
    methods = _usable(list(methods or exp.get("methods", ALL_METHODS)), t)
    alphas, betas, dl = exp["targets"]["alpha"], exp["targets"]["beta"], deltas(exp)
    dz = design(exp)
    P, D, seed = dz["partitions"], dz["draws"], dz["seed"]
    pool = np.arange(t.n_frames) if cal_rows_pool is None else np.asarray(cal_rows_pool)
    targets = list(itertools.product(alphas, betas))
    frames_out: list[pd.DataFrame] = []
    eff_rows: list[dict] = []
    allowed_seen: set[int] = set()
    skipped: set[int] = set()
    fixed_pc = PartitionContext(t, test_rows_fixed) if test_rows_fixed is not None else None
    t0 = time.time()
    for r in range(P):
        prng = np.random.default_rng([seed, 7919, r])
        k_res = int(np.ceil(dz["reservoir_fraction"] * len(pool)))
        cal_loc, test_loc = group_split(t.groups[pool], k_res, prng)
        cal_res = pool[cal_loc]
        test_res = pool[test_loc] if test_rows_fixed is None else np.asarray(test_rows_fixed)
        if len(test_res) < min(dz["min_test_units"], max(1, len(pool) // 4)) or len(cal_res) == 0:
            LOG.warning("Partition %d skipped: test reservoir has %d units (need %d).", r, len(test_res), dz["min_test_units"])
            continue
        pc = fixed_pc or PartitionContext(t, test_res)
        pc.set_pool(np.concatenate([cal_res, test_res]))
        sizes = allowed_sizes(exp["calibration_sizes"], len(cal_res), dz)
        skipped |= set(int(n) for n in exp["calibration_sizes"]) - set(sizes)
        allowed_seen |= set(sizes)
        rows: list[dict] = []
        for n in sizes:
            for d in range(D):
                rng = np.random.default_rng([seed, n, r, d])
                cl, _ = group_split(t.groups[cal_res], n, rng, exact=True)   # exactly n units (R04)
                cal = cal_res[cl]
                rng.shuffle(cal)
                sub = rng.choice(len(test_res), min(dz["test_subsample"], len(test_res)), replace=False)
                ctx = SplitContext(t, cal, exp, rng)
                if collect is not None:
                    eff_rows.append({**(tag or {}), "n_cal_target": n, "partition": r, "draw": d,
                                     **effective_hypotheses(t, cal)})
                base = {**(tag or {}), "partition": r, "draw": d, "split": r * D + d, "n_cal": len(cal),
                        "n_cal_target": n, "n_test": len(test_res)}
                for alpha, beta in targets:
                    free: dict = {}
                    for delta in dl:
                        for m in methods:
                            if m in DELTA_FREE and m in free:
                                ch = free[m]
                            else:
                                ch = choose(m, ctx, alpha, beta, delta)
                                if m in DELTA_FREE:
                                    free[m] = ch
                            rows.append({**base, "method": m, "guaranteed": m in GUARANTEED, "alpha": alpha,
                                         "beta": beta, "delta": delta, **metrics_row(t, ch, alpha, beta, pc, sub, m)})
        if rows:
            frames_out.append(pd.DataFrame(rows))
        LOG.info("partition %d/%d done (%.0f s)", r + 1, P, time.time() - t0)
    if skipped - allowed_seen:
        LOG.warning("Calibration sizes never allowed (need min_cal_units <= n <= max_cal_fraction x reservoir): %s",
                    sorted(skipped - allowed_seen))
    if collect is not None:
        collect["effective"] = pd.DataFrame(eff_rows)
        collect["allowed_n"] = sorted(allowed_seen)
    return pd.concat(frames_out, ignore_index=True) if frames_out else pd.DataFrame()


# ------------------------------------------------------------------ summaries
def _mean(c):
    return (c, "mean")


def summarize(df: pd.DataFrame, keys=None, seed: int = 0) -> pd.DataFrame:
    if df.empty:
        return df
    keys = keys or [c for c in ("dataset", "detector", "vlm", "view", "scenario", "k_target", "prevalence") if c in df.columns]
    keys = keys + ["method", "alpha", "beta"] + (["delta"] if "delta" in df.columns else []) + ["n_cal_target"]
    d = df.copy()
    for c in ("R_FA", "R_miss", "precision", "recall", "calls_per_1k"):   # absent when every split was infeasible
        if c not in d.columns:
            d[c] = np.nan
    d["beta"] = d["beta"].fillna(-1)
    d["infeasible"] = d["infeasible"].astype(bool)
    for c in ("violation", "viol_fa", "viol_miss", "viol_pooled", "violation_sub", "violation_pool"):
        if c in d.columns:
            d[c] = d[c].astype("boolean").fillna(False).astype(bool)
    q90 = lambda x: np.nanquantile(x, 0.9) if x.notna().any() else np.nan  # noqa: E731
    spec = dict(
        splits=("split", "count"), infeasible_rate=("infeasible", "mean"), violation_rate=("violation", "mean"),
        R_FA_mean=("R_FA", "mean"), R_FA_p90=("R_FA", q90), R_miss_mean=("R_miss", "mean"), R_miss_p90=("R_miss", q90),
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        calls_per_1k_mean=("calls_per_1k", "mean"), calls_per_1k_std=("calls_per_1k", "std"))
    for name, col in (("viol_fa_rate", "viol_fa"), ("viol_miss_rate", "viol_miss"), ("viol_pooled_rate", "viol_pooled"),
                      ("violation_sub_rate", "violation_sub"), ("violation_pool_rate", "violation_pool")):
        if col in d.columns:
            spec[name] = (col, "mean")
    if "n_cal" in d.columns:
        spec["n_cal_mean"] = ("n_cal", "mean")   # realised calibration size (equals n_cal_target)
    for c in d.columns:
        if c.startswith(("grp_", "R_FA_c", "R_miss_c")) or c in ("n_test_groups", "R_FA_sub", "R_miss_sub", "R_FA_pool", "R_miss_pool"):
            spec[f"{c}_mean"] = (c, "mean")
    agg = d.groupby(keys, dropna=False).agg(**spec).reset_index()
    if "partition" in d.columns:
        rng = np.random.default_rng(seed)
        pg = d.groupby(keys + ["partition"], dropna=False).agg(
            v=("violation", "sum"), i=("infeasible", "sum"), n=("violation", "count")).reset_index()
        recs = []
        for k, g in pg.groupby(keys, dropna=False):
            lo, hi = partition_bootstrap(g.v.to_numpy(), g.n.to_numpy(), rng)
            ilo, ihi = partition_bootstrap(g.i.to_numpy(), g.n.to_numpy(), rng)
            clo, chi = clopper_pearson(g.v.sum(), g.n.sum())
            recs.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "violation_ci_lo": lo,
                         "violation_ci_hi": hi, "infeasible_ci_lo": ilo, "infeasible_ci_hi": ihi,
                         "violation_cp_lo": clo, "violation_cp_hi": chi, "partitions": len(g)})
        agg = agg.merge(pd.DataFrame(recs), on=keys, how="left")
    agg["beta"] = agg["beta"].replace(-1, np.nan)
    # share of violations among the splits that returned a setting (infeasible splits are not violations by construction)
    agg["violation_given_feasible"] = np.where(agg["infeasible_rate"] < 1.0,
                                               agg["violation_rate"] / (1.0 - agg["infeasible_rate"]).clip(lower=1e-12), np.nan)
    return agg


# ------------------------------------------------------------------ loading
def _class_counts(ds_cfg: dict, frames: pd.DataFrame) -> pd.DataFrame:
    """Per-class ground-truth counts n_gt_c<k> for datasets with several alert classes, if the extraction did not
    write them: counted from the manifest (box class ids)."""
    names = ds_cfg.get("alert_classes", [])
    if len(names) < 2 or any(c.startswith("n_gt_c") for c in frames.columns):
        return frames
    from ..data.manifest import read_manifest
    try:
        man = {f["frame_id"]: f for f in read_manifest(dataset_dir(ds_cfg["name"]) / "manifest.jsonl")}
    except OSError:
        LOG.warning("No manifest for per-class counts; the per-class variant is skipped.")
        return frames
    ids = [ds_cfg["classes"].index(c) for c in names]
    for k in ids:
        frames[f"n_gt_c{k}"] = [sum(1 for b in man[fid]["boxes"] if int(b[4]) == k) if fid in man else 0
                                for fid in frames.frame_id]
    return frames


def unit_for(ds: str, exp: dict) -> str:
    return exp.get("unit_by_dataset", {}).get(ds, exp.get("unit", "frame"))


def load_tables(ds_cfg: dict, det: str, vlm: str, view: str, exp: dict, split: str = "pool",
                unit: str | None = None) -> LossTables:
    from ..vlm.score import load_scores

    ds = ds_cfg["name"]
    cands = read_table(candidates_dir(ds, det) / "candidates.parquet")
    frames = read_table(candidates_dir(ds, det) / "frames.parquet")
    frames = frames[frames.split == split].reset_index(drop=True)
    if exp.get("group_key"):   # e.g. coarse_group, the coarse pHash group (sensitivity); never silently ignored
        if exp["group_key"] not in frames.columns:
            raise ValueError(f"group_key {exp['group_key']!r} is not a column of frames.parquet for {ds}/{det} "
                             f"(re-run `rcc extract` after `rcc prepare`).")
        frames["group"] = frames[exp["group_key"]]
    frames = _class_counts(ds_cfg, frames)
    cands = cands[cands.frame_idx.isin(frames.frame_idx)].reset_index(drop=True)
    if exp.get("iou_match") is not None:  # sensitivity check: count candidates as true at another IoU
        from ..detect.extract import rematch
        cands = rematch(cands, ds, float(exp["iou_match"]))
    sc = load_scores(ds, det, vlm, view)
    scores = sc.set_index("cand_id")
    p = cands.cand_id.map(scores.p_yes).values.astype(float)
    if np.isnan(p).any():
        LOG.warning("%d candidates have no VLM score; treated as p=0.5.", int(np.isnan(p).sum()))
    na = cands.cand_id.map(scores.no_answer).astype(float).mean() if "no_answer" in scores else np.nan
    g = exp["grid"]
    grid = build_grid(g["tau"], g["tau_v"], g.get("include_never", True))
    from ..calib import tables as _tables
    from ..calib.fusion import fit_fusion
    _tables.FUSION = fit_fusion(ds, det, vlm, view)
    LOG.info("fusion weights (logit s, logit p, bias): %s", getattr(_tables.FUSION, "weights", "product"))
    t = build_tables(cands, frames, p, grid)
    pp = np.where(np.isnan(p), 0.5, p)
    diag = {"candidates": int(len(cands)), "true_candidates": int(cands.is_true.sum()),
            "auroc_s": auroc(cands.is_true, cands.score), "auroc_p": auroc(cands.is_true, pp),
            "auroc_fused": auroc(cands.is_true, (_tables.FUSION(cands.score.values, pp) if _tables.FUSION is not None else cands.score.values * pp)), "auroc_product": auroc(cands.is_true, cands.score.values * pp), "no_answer_share": float(na),
            "auroc_p_within_s_ge_0.3": auroc(cands.is_true[cands.score >= 0.3], pp[(cands.score >= 0.3).values])}
    t.meta.update({"dataset": ds, "detector": det, "vlm": vlm, "view": view, "frames": len(frames),
                   "candidates": len(cands), "grid_size": len(grid),
                   "recall_ceiling": float(cands.is_true.sum() / max(1, frames.n_gt.sum())),
                   "iou_match_override": exp.get("iou_match"), "group_key": exp.get("group_key"), "diagnostics": diag,
                   "groups": int(frames.group.nunique()), "alert_classes": sorted(t.by_class)})
    unit = unit or unit_for(ds, exp)
    if unit == "group":
        t = aggregate_by_group(t)
    t.meta["unit"] = unit
    return t


# ------------------------------------------------------------------ run
def _json_meta(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if not isinstance(v, np.ndarray)}


def _run_one(t: LossTables, exp: dict, methods, tag: dict, out) -> pd.DataFrame:
    from .feasibility import feasibility_map
    coll: dict = {}
    df = evaluate_tables(t, exp, methods, tag, collect=coll)
    if df.empty:
        LOG.warning("No splits were evaluated (pool too small for the allowed calibration sizes).")
        return df
    write_table(df, out / "splits.parquet")
    summ = summarize(df)
    summ.to_csv(out / "summary.csv", index=False)
    pc = paired_cost(df, [p for p in exp.get("paired_pairs", PAIRS)])
    pc.to_csv(out / "paired_cost.csv", index=False)
    coll["effective"].to_csv(out / "effective_hypotheses.csv", index=False)
    if exp.get("feasibility", True):
        fm, rn = feasibility_map(t, exp, tag)
        fm.to_csv(out / "feasibility.csv", index=False)
        rn.to_csv(out / "required_n.csv", index=False)
    save_json({**_json_meta(t.meta), "experiment": {k: v for k, v in exp.items() if not k.startswith("_")},
               "design": {**design(exp), "allowed_n": coll["allowed_n"], "deltas": deltas(exp)}},
              out / "meta.json")
    save_json(t.meta.get("diagnostics", {}), out / "diagnostics.json")
    return summ


def prevalence_runs(t: LossTables, exp: dict, tag: dict, out) -> pd.DataFrame:
    """Sensitivity: keep all frames without events and a nested random subset of the
    frames with events (100%, 10%, 1% of their share in the pool); report feasibility and cost."""
    pv = exp.get("prevalence")
    if not pv:
        return pd.DataFrame()
    fig = exp.get("figures", {})
    rng = np.random.default_rng([int(exp.get("seed", 0)), 4242])
    pos = np.flatnonzero(t.n_gt > 0)
    neg = np.flatnonzero(t.n_gt == 0)
    order = rng.permutation(pos)
    e = {k: v for k, v in exp.items() if k != "n_splits"}
    e["partitions"] = int(pv.get("partitions", 10))
    e["targets"] = {"alpha": [fig.get("alpha", 0.1)], "beta": [fig.get("beta", 0.2)], "delta": [main_delta(exp)]}
    parts = []
    for f in pv.get("fractions", [1.0, 0.1, 0.01]):
        keep = order[:max(1, int(round(f * len(pos))))]
        rows = np.sort(np.concatenate([neg, keep]))
        tf = t.subset(rows)
        df = evaluate_tables(tf, e, pv.get("methods", ["det_ltt", "verify_all", "ours_bonf", "ours_pt"]),
                             {**tag, "prevalence": f})
        if not df.empty:
            df["positive_units"] = len(keep)
            df["units"] = len(rows)
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    write_table(df, out / "prevalence" / "splits.parquet")
    summ = summarize(df)
    summ.to_csv(out / "prevalence" / "summary.csv", index=False)
    return summ


def cpu_info() -> dict:
    model = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu_model": model or platform.processor() or None, "cpu_count": os.cpu_count(),
            "platform": platform.platform(), "python": platform.python_version()}


def time_calibration(t: LossTables, exp: dict, reps: int = 20, methods=("ours_bonf", "ours_pt")) -> dict:
    """Wall-clock seconds to calibrate ONE calibration set from scratch (fresh SplitContext, nothing cached: the
    loss-table summaries, p-values over the whole grid and the choice of the setting) at the figure target and
    calibration size, over `reps` independent calibration sets."""
    fig = exp.get("figures", {})
    alpha, beta = float(fig.get("alpha", 0.1)), fig.get("beta", 0.2)
    beta = None if beta is None else float(beta)
    delta = main_delta(exp)
    dz = design(exp)
    seed = dz["seed"]
    res: dict = {m: [] for m in methods}
    n_used = None
    rng = np.random.default_rng([seed, 99])
    for r in range(reps):
        prng = np.random.default_rng([seed, 8191, r])
        cal_loc, _ = group_split(t.groups, int(np.ceil(dz["reservoir_fraction"] * t.n_frames)), prng)
        sizes = allowed_sizes(exp["calibration_sizes"], len(cal_loc), dz)
        n_fig = int(fig.get("n_cal", 1000))
        n = n_fig if n_fig in sizes else (max(sizes) if sizes else min(n_fig, len(cal_loc)))
        cl, _ = group_split(t.groups[cal_loc], n, rng, exact=True)
        cal = cal_loc[cl]
        rng.shuffle(cal)
        n_used = int(len(cal))
        for m in methods:
            ctx = SplitContext(t, cal, exp, rng)
            t0 = time.perf_counter()
            choose(m, ctx, alpha, beta, delta)
            res[m].append(time.perf_counter() - t0)
    out = {"n_units": n_used, "reps": reps, "alpha": alpha, "beta": beta, "delta": delta}
    for m, v in res.items():
        a = np.asarray(v, float)
        out[m] = {"seconds_mean": float(a.mean()), "seconds_median": float(np.median(a)), "seconds_max": float(a.max())}
    return out


def design_effect(t_frame: LossTables, t_group: LossTables, idx: int) -> dict:
    """Ratio of the variance of the group-level (clip-level) loss estimator to that of the frame-level estimator at
    equal numbers of frames, for the setting `idx`: Var(clip loss) x (mean frames per clip) / Var(frame loss).
    Computed separately for the false-alert and the miss loss."""
    fpu = frames_per_unit(t_group)
    mbar = float(np.mean(fpu)) if fpu is not None and len(fpu) else float("nan")
    out = {"setting_index": int(idx), "frames_per_group_mean": mbar, "groups": int(t_group.n_frames),
           "frames": int(t_frame.n_frames)}
    for name in ("fa", "miss"):
        vf = float(np.nanvar(getattr(t_frame, name)[:, idx].astype(np.float64)))
        vg = float(np.nanvar(getattr(t_group, name)[:, idx].astype(np.float64)))
        out[f"var_frame_{name}"], out[f"var_group_{name}"] = vf, vg
        out[f"design_effect_{name}"] = vg * mbar / vf if vf > 0 else float("nan")
    return out


def modal_setting(df: pd.DataFrame, exp: dict, method: str = "ours_bonf") -> int | None:
    """Most frequently selected setting of `method` at the figure target (alpha, beta, delta) and size."""
    if df.empty or "lambda_idx" not in df.columns:
        return None
    fig = exp.get("figures", {})
    d = df[(df.method == method) & ~df.infeasible.astype(bool)]
    d = d[np.isclose(d.alpha, float(fig.get("alpha", 0.1)))]
    if fig.get("beta", 0.2) is not None:
        d = d[np.isclose(d.beta.astype(float), float(fig.get("beta", 0.2)))]
    d = d[np.isclose(d.delta, main_delta(exp))]
    if d.empty:
        return None
    d = d[d.n_cal_target == (int(fig.get("n_cal", 1000)) if (d.n_cal_target == int(fig.get("n_cal", 1000))).any()
                              else d.n_cal_target.max())]
    return int(d.lambda_idx.mode().iloc[0])


def results_label(ds_cfg: dict, exp: dict) -> str:
    """Dataset folder name under results*/. A derived dataset (`results_name` in its config, e.g. dfire_unfiltered ->
    dfire) is reported under the name of the dataset it comes from, so every results_<tag>/ folder has the same layout
    as results/. Such a dataset may only be evaluated with an experiment config that has its own results tag, because
    otherwise it would overwrite the main results of the dataset it is derived from."""
    label = ds_cfg.get("results_name") or ds_cfg["name"]
    if label != ds_cfg["name"] and not exp.get("results_tag"):
        raise ValueError(f"{ds_cfg['name']} reports under {label}/ and needs an experiment config with a results tag "
                         f"(configs/experiment_unfiltered.yaml); the main results/ would be overwritten.")
    return label


def run(ds_cfg: dict, det: str, vlm: str, view: str, exp: dict, methods=None, n_splits: int | None = None) -> pd.DataFrame:
    """Evaluate one (dataset, detector, VLM, view). Wall-clock times (loading, calibration of one set, the whole
    evaluation) are written to timing.json, which `rcc report` reads (numbers.json: timing.*)."""
    t_run0 = time.perf_counter()
    if n_splits:
        exp = {**exp, "n_splits": n_splits}
    ds = ds_cfg["name"]
    label = results_label(ds_cfg, exp)
    t = load_tables(ds_cfg, det, vlm, view, exp)
    load_s = time.perf_counter() - t_run0
    LOG.info("Loss tables: %s", _json_meta(t.meta))
    tag = {"dataset": label, "detector": det, "vlm": vlm, "view": view}
    out = results_dir(label, det, vlm, view, exp.get("results_tag"))
    t_eval0 = time.perf_counter()
    summ = _run_one(t, exp, methods, tag, out)
    prevalence_runs(t, exp, tag, out)
    if ds in exp.get("unit_sensitivity", []):
        alt = "frame" if t.meta.get("unit") == "group" else "group"
        ta = load_tables(ds_cfg, det, vlm, view, exp, unit=alt)
        e = {**exp, "feasibility": False}
        df = evaluate_tables(ta, e, ["det_ltt", "verify_all", "ours_bonf", "ours_pt"], {**tag, "unit": alt})
        if not df.empty:
            write_table(df, out / f"alt_unit_{alt}" / "splits.parquet")
            summarize(df).to_csv(out / f"alt_unit_{alt}" / "summary.csv", index=False)
    if exp.get("design_effect", False):
        try:
            alt = "frame" if t.meta.get("unit") == "group" else "group"
            ta = load_tables(ds_cfg, det, vlm, view, exp, unit=alt)
            tf, tg = (t, ta) if alt == "group" else (ta, t)
            idx = modal_setting(read_table(out / "splits.parquet"), exp)
            if idx is not None:
                save_json({"method": "ours_bonf", "unit_main": t.meta.get("unit"), **design_effect(tf, tg, idx)},
                          out / "design_effect.json")
        except Exception as ex:   # noqa: BLE001  (a missing table must not lose the evaluation)
            LOG.warning("Design effect not computed: %r", ex)
    eval_s = time.perf_counter() - t_eval0
    cal = time_calibration(t, exp, reps=int(exp.get("timing_reps", 20)))
    save_json({**tag, "load_tables_seconds": load_s, "evaluation_seconds": eval_s,
               "total_seconds": time.perf_counter() - t_run0, "evaluation_minutes": eval_s / 60.0,
               "calibration": cal, "n_splits_per_n": design(exp)["partitions"] * design(exp)["draws"],
               **cpu_info()}, out / "timing.json")
    LOG.info("Wrote %s", out)
    return summ
