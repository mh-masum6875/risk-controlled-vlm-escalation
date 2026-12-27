"""Statistics for the evaluation: partition bootstrap, Clopper-Pearson, paired cost differences, AUROC.

The unit of replication is the PARTITION (one random calibration/test reservoir split of the pool). The splits
that share a partition reuse the same test reservoir and overlapping calibration reservoirs, so they are not
independent; intervals are therefore bootstrapped over partitions (cluster bootstrap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta as _beta
from scipy.stats import rankdata

N_BOOT = 2000


def clopper_pearson(k: float, n: float, conf: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval treating all n splits as independent (reference only)."""
    if n <= 0:
        return (np.nan, np.nan)
    a = (1 - conf) / 2
    k = int(round(k))
    lo = 0.0 if k == 0 else _beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def partition_bootstrap(sums: np.ndarray, counts: np.ndarray, rng: np.random.Generator, B: int = N_BOOT,
                        conf: float = 0.95) -> tuple[float, float]:
    """Interval for a mean when the data come as per-partition (sum, count): resample partitions."""
    sums, counts = np.asarray(sums, float), np.asarray(counts, float)
    P = len(sums)
    if P < 2 or counts.sum() == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, P, size=(B, P))
    den = counts[idx].sum(1)
    ok = den > 0
    est = sums[idx].sum(1)[ok] / den[ok]
    a = (1 - conf) / 2
    return float(np.quantile(est, a)), float(np.quantile(est, 1 - a))


def auroc(y_true, score) -> float:
    """Area under the ROC curve by ranks (ties get average ranks). NaN if one class is missing."""
    y = np.asarray(y_true, bool)
    s = np.asarray(score, float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


KEYS = ["alpha", "beta", "delta", "n_cal_target"]


def paired_cost(df: pd.DataFrame, pairs, seed: int = 0, B: int = N_BOOT, conf: float = 0.95) -> pd.DataFrame:
    """Cost differences between two methods over the splits in which BOTH returned a setting.

    For each pair (A, B) and each (alpha, beta, delta, n): feasibility of each method over all splits, the number of
    splits in which both are feasible, mean VLM calls per 1,000 units of each on those splits, the difference
    A - B and the reduction 1 - sum(A) / sum(B), each with a paired bootstrap interval over partitions and, for
    reference, over splits treated as independent.
    """
    if df.empty or "partition" not in df:
        return pd.DataFrame()
    d = df[["method", "alpha", "beta", "delta", "n_cal_target", "partition", "split", "infeasible", "calls_per_1k"]].copy()
    d["beta"] = d["beta"].fillna(-1)
    d["infeasible"] = d["infeasible"].astype(bool)
    have = set(d.method.unique())
    rng = np.random.default_rng(seed)
    out = []
    for a, b in pairs:
        if a not in have or b not in have:
            continue
        da = d[d.method == a].drop(columns="method")
        db = d[d.method == b].drop(columns="method")
        m = da.merge(db, on=KEYS + ["partition", "split"], suffixes=("_a", "_b"))
        for key, g in m.groupby(KEYS, dropna=False):
            feas_a, feas_b = 1 - g.infeasible_a.mean(), 1 - g.infeasible_b.mean()
            both = g[~g.infeasible_a & ~g.infeasible_b]
            row = dict(zip(KEYS, key), method_a=a, method_b=b, n_splits=len(g), n_both=len(both),
                       feasible_a=feas_a, feasible_b=feas_b)
            row["beta"] = np.nan if row["beta"] == -1 else row["beta"]
            if len(both):
                ca, cb = both.calls_per_1k_a.to_numpy(float), both.calls_per_1k_b.to_numpy(float)
                row.update(calls_a=ca.mean(), calls_b=cb.mean(), diff=(ca - cb).mean(),
                           reduction_pct=100 * (1 - ca.sum() / cb.sum()) if cb.sum() > 0 else np.nan)
                parts = both.groupby("partition")
                sa, sb = parts.calls_per_1k_a.sum().to_numpy(float), parts.calls_per_1k_b.sum().to_numpy(float)
                cnt = parts.size().to_numpy(float)
                P = len(sa)
                if P >= 2:
                    ix = rng.integers(0, P, size=(B, P))
                    ta, tb, tc = sa[ix].sum(1), sb[ix].sum(1), cnt[ix].sum(1)
                    ok = (tb > 0) & (tc > 0)
                    red = 100 * (1 - ta[ok] / tb[ok])
                    dif = (ta[ok] - tb[ok]) / tc[ok]
                    q = [(1 - conf) / 2, 1 - (1 - conf) / 2]
                    row.update(reduction_lo=(np.quantile(red, q[0]) if red.size else np.nan), reduction_hi=(np.quantile(red, q[1]) if red.size else np.nan),
                               diff_lo=(np.quantile(dif, q[0]) if dif.size else np.nan), diff_hi=(np.quantile(dif, q[1]) if dif.size else np.nan), n_partitions=P)
                if len(both) >= 5:
                    ix = rng.integers(0, len(both), size=(min(B, 1000), len(both)))
                    dd = (ca - cb)[ix].mean(1)
                    row.update(diff_split_lo=np.quantile(dd, 0.025), diff_split_hi=np.quantile(dd, 0.975))
            out.append(row)
    return pd.DataFrame(out)
