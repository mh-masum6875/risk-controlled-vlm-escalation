"""Learn then Test calibration of the three thresholds.

Null hypothesis for each λ:  H_λ: R_FA(λ) > α  or  R_miss(λ) > β.
The intersection-union p-value is max(p_FA, p_miss). Any family-wise error control at level δ
then gives, with probability at least 1 - δ over the calibration draw, R_FA <= α and R_miss <= β
for every rejected λ, so the cheapest rejected λ can be chosen afterwards.

Two FWER procedures:
  * Bonferroni over the whole grid.
  * Pareto testing (Laufer-Goldshtein et al., ICLR 2023): a random part of the calibration set
    finds the Pareto front of (R_FA, R_miss, cost) and orders it; the rest is used for
    fixed-sequence testing along that order, which needs no multiplicity correction.

Two p-value families: Hoeffding-Bentkus on the empirical means (`pvalues`) and hedged-capital betting
p-values on the per-unit losses (`wsr_pvalues`, calib/wsr.py). The secondary pooled-precision risk replaces
the false-alert loss by l_i(λ) = (F_i - α A_i + α K) / K in [0, 1] (`estimate(..., pooled_alpha=α)`):
E[l] <= α holds if and only if E[F] <= α E[A].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pvalues import PVALUES
from .tables import CAND_CAP, LossTables, frames_per_unit
from .wsr import wsr_pvalue


@dataclass
class Estimates:
    fa: np.ndarray        # (L,) mean false-alert loss (or mean pooled-precision loss when pooled)
    miss: np.ndarray      # (L,) mean miss loss over units with ground truth
    cost: np.ndarray      # (L,) mean VLM calls per unit
    n_fa: int
    n_miss: int
    tp: np.ndarray        # (L,) pooled counts, for precision / recall / F1
    alerts: np.ndarray
    n_gt: float


def _per_frame(t: LossTables, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Counts of a unit expressed per frame (units made of several frames hold sums)."""
    x = x[rows].astype(np.float64)
    fpu = frames_per_unit(t)
    return x if fpu is None else x / fpu[rows][:, None]


def estimate(t: LossTables, rows: np.ndarray | None = None, pooled_alpha: float | None = None,
             cap: int = CAND_CAP) -> Estimates:
    if rows is None:
        rows = np.arange(t.n_frames)
    fa = t.fa[rows]
    miss = t.miss[rows]
    pos = ~np.isnan(miss[:, 0]) if miss.shape[1] else np.zeros(len(rows), bool)
    n_miss = int(pos.sum())
    if len(rows) == 0:
        fa_mean = np.full(len(t.grid), np.nan)
    elif pooled_alpha is None:
        fa_mean = fa.mean(0, dtype=np.float64)
    else:
        a = pooled_alpha
        A, TP = _per_frame(t, t.alerts, rows), _per_frame(t, t.tp, rows)
        fa_mean = ((1.0 - a) * A.mean(0) - TP.mean(0) + a * cap) / cap
    return Estimates(
        fa=fa_mean,
        miss=miss[pos].mean(0, dtype=np.float64) if n_miss else np.full(len(t.grid), np.nan),
        cost=t.esc[rows].mean(0, dtype=np.float64) if len(rows) else np.zeros(len(t.grid)),
        n_fa=len(rows), n_miss=n_miss,
        tp=t.tp[rows].sum(0, dtype=np.float64), alerts=t.alerts[rows].sum(0, dtype=np.float64),
        n_gt=float(t.n_gt[rows].sum()),
    )


def pvalues(est: Estimates, alpha: float, beta: float | None, method: str = "hb") -> np.ndarray:
    pv = PVALUES[method]
    p = pv(est.fa, est.n_fa, alpha)
    if beta is not None:
        p = np.maximum(p, pv(est.miss, est.n_miss, beta))
    return p


def wsr_pvalues(t: LossTables, rows: np.ndarray, alpha: float, beta: float | None, est: Estimates,
                idx: np.ndarray | None = None) -> np.ndarray:
    """Betting p-values max(p_FA, p_miss) for the settings `idx` (default: all); the others get p = 1.

    Settings whose empirical risk already exceeds a target get p = 1 without computing the capital. Because the
    reported p is either the betting p-value or 1, it is never smaller than the betting p-value, so it is still a
    valid p-value (Pr(p <= u) <= Pr(p_betting <= u) <= u). `rows` must be in the order the units were drawn.
    """
    L = len(t.grid)
    out = np.ones(L)
    ok = est.fa <= alpha
    if beta is not None:
        ok &= np.nan_to_num(est.miss, nan=1.0) <= beta
    if idx is not None:
        m = np.zeros(L, bool)
        m[idx] = True
        ok &= m
    todo = np.flatnonzero(ok)
    if len(todo) == 0:
        return out
    rows = np.asarray(rows)
    p = wsr_pvalue(t.fa[rows][:, todo], alpha)
    if beta is not None:
        pos = ~np.isnan(t.miss[rows][:, 0])
        p = np.maximum(p, wsr_pvalue(t.miss[rows][pos][:, todo], beta))
    out[todo] = p
    return out


def cheapest(valid: np.ndarray, est: Estimates) -> int:
    """Lowest VLM cost; ties broken by lower empirical miss, then lower false-alert loss."""
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return -1
    miss = np.nan_to_num(est.miss[idx], nan=1.0)
    order = np.lexsort((est.fa[idx], miss, np.round(est.cost[idx], 9)))
    return int(idx[order[0]])


def ltt_bonferroni(est: Estimates, alpha: float, beta: float | None, delta: float,
                   allowed: np.ndarray, method: str = "hb", p: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """`p` lets callers pass p-values computed once for several δ (they do not depend on δ)."""
    allowed = np.asarray(allowed, bool)
    m = int(allowed.sum())
    if m == 0:
        return -1, allowed
    if p is None:
        p = pvalues(est, alpha, beta, method)
    valid = allowed & (p <= delta / m)
    return cheapest(valid, est), valid


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (minimisation in every column). Identical rows are all kept.

    Points are visited in lexicographic order, so a point can only be dominated by one visited earlier; it is
    compared with the front found so far, which is small compared with the number of points.
    """
    pts = np.asarray(points, float)
    n = len(pts)
    keep = np.zeros(n, bool)
    if n == 0:
        return keep
    front = np.empty_like(pts)
    k = 0
    for i in np.lexsort(pts.T[::-1]):
        p = pts[i]
        if k:
            f = front[:k]
            if ((f <= p).all(1) & (f < p).any(1)).any():
                continue
        front[k] = p
        k += 1
        keep[i] = True
    return keep


def _margin(est: Estimates, alpha: float, beta: float | None) -> np.ndarray:
    """Largest risk relative to its target; < 1 means both targets are met empirically."""
    m = est.fa / alpha
    if beta is not None:
        m = np.maximum(m, np.nan_to_num(est.miss, nan=1.0) / beta)
    return m


def pareto_order(est_order: Estimates, alpha: float, beta: float | None, allowed: np.ndarray,
                 order_by: str = "pvalue", method: str = "hb") -> np.ndarray:
    """Pareto front of the allowed settings on `est_order`, in the order the fixed-sequence test walks it."""
    idx = np.flatnonzero(np.asarray(allowed, bool))
    if len(idx) == 0:
        return idx
    pts = np.column_stack([est_order.fa[idx], np.nan_to_num(est_order.miss[idx], nan=1.0), est_order.cost[idx]])
    front = idx[pareto_front(pts)]
    margin = _margin(est_order, alpha, beta)[front]
    if order_by == "pvalue":
        return front[np.lexsort((margin, pvalues(est_order, alpha, beta, method)[front]))]
    return front[np.argsort(margin, kind="stable")]


def fixed_sequence(est_order: Estimates, est_test: Estimates, alpha: float, beta: float | None, delta: float,
                   allowed: np.ndarray, order_by: str = "pvalue", method: str = "hb") -> np.ndarray:
    """Order the Pareto front with `est_order`, then test it in that order on `est_test`.

    Valid when `est_order` is independent of the data behind `est_test`. Ordering by p-value follows
    Pareto testing; ordering by margin walks the front from the safest setting towards the cheapest.
    """
    valid = np.zeros(len(est_test.fa), bool)
    order = pareto_order(est_order, alpha, beta, allowed, order_by, method)
    if len(order) == 0:
        return valid
    p_test = pvalues(est_test, alpha, beta, method)
    for j in order:  # stop at the first non-rejection
        if p_test[j] <= delta:
            valid[j] = True
        else:
            break
    return valid


def fixed_sequence_wsr(t: LossTables, rows_test: np.ndarray, est_test: Estimates, order: np.ndarray, alpha: float,
                       beta: float | None, delta: float, chunk: int = 32) -> np.ndarray:
    """Fixed-sequence testing along `order` with betting p-values, computed lazily in chunks."""
    valid = np.zeros(len(t.grid), bool)
    for s in range(0, len(order), chunk):
        part = order[s:s + chunk]
        p = wsr_pvalues(t, rows_test, alpha, beta, est_test, part)[part]
        for j, pj in zip(part, p):
            if pj <= delta:
                valid[j] = True
            else:
                return valid
    return valid


def ltt_pareto(t: LossTables, rows: np.ndarray, alpha: float, beta: float | None, delta: float,
               allowed: np.ndarray, rng: np.random.Generator, opt_fraction: float = 0.3,
               method: str = "hb") -> tuple[int, np.ndarray]:
    """Pareto testing on one calibration set. The 30% ordering part and the 70% testing part hold whole groups;
    with fewer than two groups the split is over units."""
    from ..eval.design import partition_groups
    rows = np.asarray(rows)
    a, b, _ = partition_groups(t.groups[rows], opt_fraction, rng)
    est_opt = estimate(t, rows[a])
    est_test = estimate(t, rows[b])
    valid = fixed_sequence(est_opt, est_test, alpha, beta, delta, allowed, "pvalue", method)
    return cheapest(valid, estimate(t, rows)), valid


def transfer_candidates(est_source: Estimates, alpha: float, beta: float | None, allowed: np.ndarray,
                        m: int = 16) -> np.ndarray:
    """A short list of settings chosen on source-domain frames for recalibration on a new domain.

    Takes the source Pareto front, keeps settings that meet the targets on the source, and picks
    m of them spread along the false-alert / miss trade-off, since the direction of the shift is
    unknown. Falls back to the m lowest-margin front settings if none meets the targets.
    """
    idx = np.flatnonzero(np.asarray(allowed, bool))
    pts = np.column_stack([est_source.fa[idx], np.nan_to_num(est_source.miss[idx], nan=1.0), est_source.cost[idx]])
    front = idx[pareto_front(pts)]
    margin = _margin(est_source, alpha, beta)[front]
    ok = front[margin <= 1.0]
    if len(ok) == 0:
        return front[np.argsort(margin)[:m]]
    miss = np.nan_to_num(est_source.miss[ok], nan=1.0) / (beta if beta is not None else 1.0)
    trade = est_source.fa[ok] / alpha - miss
    pick = np.unique(np.linspace(0, len(ok) - 1, min(m, len(ok))).round().astype(int))
    return ok[np.argsort(trade, kind="stable")][pick]


def ltt_transfer(est_source: Estimates, est_target: Estimates, alpha: float, beta: float | None, delta: float,
                 allowed: np.ndarray, m: int = 16, method: str = "hb",
                 cand: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """Recalibration on a new domain: m candidate settings are chosen on source-domain frames,
    then tested on the labelled target frames with Bonferroni over m instead of the whole grid.
    Valid because the source frames are disjoint from the target calibration frames."""
    if cand is None:
        cand = transfer_candidates(est_source, alpha, beta, allowed, m)
    valid = np.zeros(len(est_target.fa), bool)
    if len(cand):
        p = pvalues(est_target, alpha, beta, method)
        valid[cand] = p[cand] <= delta / len(cand)
    return cheapest(valid, est_target), valid


def effective_hypotheses(t: LossTables, rows: np.ndarray) -> dict:
    """How many of the |Λ| settings are distinct on a calibration set.

    n_alert_sets: settings with different alert sets on the candidates of `rows` (32-bit checksums; the chance
                  that two different alert sets collide is about 2e-4 per pair of settings, so the count can be
                  slightly low). Settings with the same alert set have the same losses, p-values and cost.
    n_loss_vectors: settings with different (false-alert, miss) loss columns on `rows`.
    Reported only; the Bonferroni correction always uses the full |Λ| because the count depends on the data.
    """
    rows = np.asarray(rows)
    out = {"grid_size": len(t.grid)}
    if t.sig is not None:
        s = t.sig[rows].astype(np.uint64).sum(0) % np.uint64(1 << 32)
        out["n_alert_sets"] = int(len(np.unique(s)))
    r = np.random.default_rng(7)
    fa, miss = t.fa[rows].astype(np.float64), np.nan_to_num(t.miss[rows].astype(np.float64), nan=-1.0)
    h = fa.T @ r.random(len(rows)) + miss.T @ r.random(len(rows))
    out["n_loss_vectors"] = int(len(np.unique(np.round(h, 9))))
    return out
