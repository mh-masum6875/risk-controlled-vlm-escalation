"""Threshold-selection methods compared in the paper.

Legacy methods (the grid is the three-threshold grid of calib/grid.py):
    det_f1             B1  detector only, threshold with the best F1 on the calibration set
    det_empirical      B2  detector only, lowest threshold whose empirical risks meet the targets
    det_ltt            B3  detector only, Learn then Test (Bonferroni)
    verify_all         B4  every candidate goes to the VLM; τ_v by Learn then Test
    fixed_band         B5  hand-set band, e.g. 0.3 <= s < 0.6 verified at τ_v = 0.5; no calibration
    cascade_empirical  ablation: full grid, cheapest λ meeting the targets empirically (no correction)
    ours_bonf          full grid, Learn then Test with Bonferroni
    ours_pt            full grid, Learn then Test with Pareto testing
    ours_lo_only       ablation: τ_hi = inf (no direct alerts), Bonferroni
    ours_hi_only       ablation: τ_lo = min grid value (everything below τ_hi verified), Bonferroni
    ours_transfer      shift study only: 16 candidate settings picked on source-domain frames, tested on
                       the labelled target frames with Bonferroni over 16 (needs cfg["_order_est"])
Further methods (all CPU-only):
    fused_ltt          one threshold on s * p (99 settings), VLM on every candidate above s_min, Bonferroni
    gate_ltt           two thresholds (τ_lo on s, τ_v on p), VLM on every candidate above τ_lo, no τ_hi, Bonferroni
    best_f1_gate_all   verify every candidate above the best-F1 detector threshold; τ_v by LTT. The threshold is
                       chosen on a 30% part of the calibration set and τ_v is tested on the other 70%
    ours_bonf_wsr      ours_bonf with hedged-capital betting p-values instead of Hoeffding-Bentkus
    ours_pt_wsr        ours_pt with betting p-values on the testing part
    ctd_adapted        Calibrate-Then-Delegate style baseline (arXiv 2604.14251), see `_ctd`
    ours_pt_prec       ours_pt with the pooled-precision loss (secondary, stronger risk) instead of R_FA
    ours_per_class     one Bonferroni calibration per alert class, δ / C each (needs per-class tables)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..calib.ltt import (Estimates, cheapest, estimate, fixed_sequence_wsr, ltt_bonferroni, ltt_transfer,
                         pareto_order, pvalues, transfer_candidates, wsr_pvalues)
from ..calib.tables import LossTables
from ..utils import LOG
from .design import partition_groups

ALL_METHODS = ("det_f1", "det_empirical", "det_ltt", "verify_all", "fixed_band", "cascade_empirical",
               "ours_bonf", "ours_pt", "ours_lo_only", "ours_hi_only")
NEW_METHODS = ("fused_ltt", "gate_ltt", "best_f1_gate_all", "ours_bonf_wsr", "ours_pt_wsr", "ctd_adapted",
               "ours_pt_prec", "ours_per_class")
EVAL_METHODS = ALL_METHODS + NEW_METHODS
GUARANTEED = {"det_ltt", "verify_all", "ours_bonf", "ours_pt", "ours_lo_only", "ours_hi_only", "ours_transfer",
              "fused_ltt", "gate_ltt", "best_f1_gate_all", "ours_bonf_wsr", "ours_pt_wsr", "ctd_adapted",
              "ours_pt_prec", "ours_per_class"}
DELTA_FREE = {"det_f1", "det_empirical", "fixed_band", "cascade_empirical"}   # the choice does not depend on δ
POOLED = {"ours_pt_prec"}   # the false-alert risk of these methods is the pooled-precision risk


@dataclass
class Choice:
    parts: list = field(default_factory=list)   # [(table, setting index)]; several parts only for ours_per_class
    infeasible: bool = False
    pooled: bool = False


INFEASIBLE = Choice(infeasible=True)


def _one(tab: LossTables, idx: int, pooled: bool = False) -> Choice:
    return INFEASIBLE if idx < 0 else Choice([(tab, int(idx))], False, pooled)


class SplitContext:
    """One calibration set, with estimates and p-values cached across targets, δ values and methods.

    `cal` lists the calibration rows in the random order in which they were drawn (the betting p-values bet along
    this order). The 30/70 division used by every method that needs an independent ordering part is drawn once
    per calibration set and puts whole groups on each side (`partition_groups`; a calibration set from a single group,
    as in the per-video shift design, cannot be split by group and falls back to a split over units), so that Pareto testing, its betting variant, the pooled-precision variant,
    best_f1_gate_all and ctd_adapted use the same two parts.
    """

    def __init__(self, t: LossTables, cal: np.ndarray, cfg: dict, rng: np.random.Generator):
        self.t, self.cal, self.cfg, self.rng = t, np.asarray(cal), cfg, rng
        self.pmethod = cfg.get("pvalue", "hb")
        self.opt_fraction = float(cfg.get("pareto_testing", {}).get("opt_fraction", 0.3))
        self._c: dict = {}
        self.parts_group_level: bool | None = None

    def memo(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def parts(self):
        """(ordering part, testing part) of the calibration set, ~30% / 70%, whole groups on each side (R05)."""
        def f():
            a, b, grouped = partition_groups(self.t.groups[self.cal], self.opt_fraction, self.rng)
            if not grouped:
                LOG.debug("30/70 split over units: the calibration set has fewer than two groups.")
            self.parts_group_level = grouped
            return self.cal[a], self.cal[b]
        return self.memo("parts", f)

    def est(self, tab) -> Estimates:
        return self.memo(("est", id(tab)), lambda: estimate(tab, self.cal))

    def est_opt(self, tab, pooled_alpha=None) -> Estimates:
        return self.memo(("opt", id(tab), pooled_alpha), lambda: estimate(tab, self.parts()[0], pooled_alpha))

    def est_pt(self, tab, pooled_alpha=None) -> Estimates:
        return self.memo(("pt", id(tab), pooled_alpha), lambda: estimate(tab, self.parts()[1], pooled_alpha))

    def est_pooled(self, tab, alpha) -> Estimates:
        return self.memo(("pool", id(tab), alpha), lambda: estimate(tab, self.cal, alpha))

    def p_full(self, tab, alpha, beta) -> np.ndarray:
        return self.memo(("p", id(tab), alpha, beta), lambda: pvalues(self.est(tab), alpha, beta, self.pmethod))

    def p_pt(self, tab, alpha, beta, pooled=False) -> np.ndarray:
        pa = alpha if pooled else None
        return self.memo(("ppt", id(tab), alpha, beta, pooled),
                         lambda: pvalues(self.est_pt(tab, pa), alpha, beta, self.pmethod))

    def p_wsr(self, tab, alpha, beta) -> np.ndarray:
        return self.memo(("wsr", id(tab), alpha, beta),
                         lambda: wsr_pvalues(tab, self.cal, alpha, beta, self.est(tab)))

    def order(self, tab, alpha, beta, allowed, tag, pooled=False, order_by="pvalue") -> np.ndarray:
        pa = alpha if pooled else None
        return self.memo(("ord", id(tab), alpha, beta, tag, pooled, order_by),
                         lambda: pareto_order(self.est_opt(tab, pa), alpha, beta, allowed, order_by, self.pmethod))


def _empirical_ok(est: Estimates, alpha: float, beta: float | None) -> np.ndarray:
    ok = est.fa <= alpha
    if beta is not None:
        ok &= np.nan_to_num(est.miss, nan=1.0) <= beta
    return ok


def _best_f1(est: Estimates, g) -> int:
    idx = np.flatnonzero(g.is_detector_only)
    prec = np.divide(est.tp[idx], est.alerts[idx], out=np.zeros(len(idx)), where=est.alerts[idx] > 0)
    rec = est.tp[idx] / max(est.n_gt, 1.0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(idx)), where=(prec + rec) > 0)
    return int(idx[np.argmax(f1)])


def _sequence(order, p_test, delta) -> np.ndarray:
    valid = np.zeros(len(p_test), bool)
    for j in order:   # stop at the first non-rejection
        if p_test[j] <= delta:
            valid[j] = True
        else:
            break
    return valid


def _ctd_family(g, tau_det: float, widths, v: float = 0.5) -> np.ndarray:
    """Settings of the CTD-style family: a band of half-width w around the detector operating point tau_det.
    Candidates inside the band are delegated to the VLM (alert iff p >= v, the verifier's own Yes/No decision
    replaces the detector decision); outside, the detector decides (alert iff s >= tau_det + w). w = 0 is the
    detector alone. Band edges are clipped to the grid; an upper edge above the largest grid threshold becomes
    τ_hi = inf (every candidate above the lower edge is delegated)."""
    taus = np.unique(g.lo[g.is_detector_only])
    tmin, tmax = taus.min(), taus.max()
    vs = np.unique(g.v[~np.isnan(g.v)])
    v = vs[np.argmin(np.abs(vs - v))] if len(vs) else v
    mask = np.zeros(len(g), bool)
    for w in widths:
        lo = max(tau_det - w, tmin)
        hi = tau_det + w
        hi = hi if hi <= tmax + 1e-9 else np.inf
        if w == 0:
            hit = np.isclose(g.lo, tau_det) & np.isclose(g.hi, tau_det)
        else:
            hit = np.isclose(g.lo, lo) & (np.isclose(g.hi, hi) | ((g.hi == np.inf) & (hi == np.inf))) & np.isclose(g.v, v)
        mask |= hit
    return mask


def choose(method: str, ctx: SplitContext, alpha: float, beta: float | None, delta: float) -> Choice:
    t, g, cfg = ctx.t, ctx.t.grid, ctx.cfg
    det = g.is_detector_only
    ones = np.ones(len(g), bool)
    est = ctx.est(t)
    if method == "det_f1":
        return _one(t, _best_f1(est, g))
    if method == "det_empirical":
        idx = np.flatnonzero(det & _empirical_ok(est, alpha, beta))
        return _one(t, idx[np.argmin(g.lo[idx])] if len(idx) else -1)
    if method == "det_ltt":
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, det, p=ctx.p_full(t, alpha, beta))[0])
    if method == "verify_all":
        allowed = (g.lo == g.lo.min()) & (g.hi == np.inf) & ~det
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, allowed, p=ctx.p_full(t, alpha, beta))[0])
    if method == "fixed_band":
        fb = cfg.get("fixed_band", {"tau_lo": 0.3, "tau_hi": 0.6, "tau_v": 0.5})
        return _one(t, g.find(fb["tau_lo"], fb["tau_hi"], fb["tau_v"]))
    if method == "cascade_empirical":
        return _one(t, cheapest(_empirical_ok(est, alpha, beta), est))
    if method == "ours_bonf":
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, ones, p=ctx.p_full(t, alpha, beta))[0])
    if method == "ours_lo_only":
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, (g.hi == np.inf) | det, p=ctx.p_full(t, alpha, beta))[0])
    if method == "ours_hi_only":
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, (g.lo == g.lo.min()) | det, p=ctx.p_full(t, alpha, beta))[0])
    if method == "gate_ltt":
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, (g.hi == np.inf) & ~det, p=ctx.p_full(t, alpha, beta))[0])
    if method == "ours_pt":
        order = ctx.order(t, alpha, beta, ones, "all")
        valid = _sequence(order, ctx.p_pt(t, alpha, beta), delta)
        return _one(t, cheapest(valid, est))
    if method == "ours_pt_prec":
        order = ctx.order(t, alpha, beta, ones, "all", pooled=True)
        valid = _sequence(order, ctx.p_pt(t, alpha, beta, pooled=True), delta)
        return _one(t, cheapest(valid, ctx.est_pooled(t, alpha)), pooled=True)
    if method == "ours_bonf_wsr":
        return _one(t, ltt_bonferroni(est, alpha, beta, delta, ones, p=ctx.p_wsr(t, alpha, beta))[0])
    if method == "ours_pt_wsr":
        order = ctx.order(t, alpha, beta, ones, "all")
        valid = fixed_sequence_wsr(t, ctx.parts()[1], ctx.est_pt(t), order, alpha, beta, delta)
        return _one(t, cheapest(valid, est))
    if method == "fused_ltt":
        tf = t.extra["fused"]
        ef = ctx.est(tf)
        return _one(tf, ltt_bonferroni(ef, alpha, beta, delta, np.ones(len(tf.grid), bool), p=ctx.p_full(tf, alpha, beta))[0])
    if method == "best_f1_gate_all":
        tau = g.lo[_best_f1(ctx.est_opt(t), g)]   # threshold from the 30% part, tested on the 70% part
        allowed = np.isclose(g.lo, tau) & (g.hi == np.inf) & ~det
        return _one(t, _best_f1_gate(ctx, t, allowed, alpha, beta, delta, est))
    if method == "ctd_adapted":
        return _ctd(ctx, t, alpha, beta, delta)
    if method == "ours_per_class":
        if not t.by_class:
            raise ValueError("ours_per_class needs per-class tables (frames with n_gt_c<k> columns)")
        C = len(t.by_class)
        parts = []
        for k in sorted(t.by_class):
            tk = t.by_class[k]
            idx, _ = ltt_bonferroni(ctx.est(tk), alpha, beta, delta / C, np.ones(len(tk.grid), bool),
                                    p=ctx.p_full(tk, alpha, beta))
            if idx < 0:
                return INFEASIBLE
            parts.append((tk, idx))
        return Choice(parts)
    if method == "ours_transfer":
        if "_order_est" not in cfg:
            raise ValueError("ours_transfer needs source-domain estimates in cfg['_order_est'] (shift study only)")
        m = int(cfg.get("shift", {}).get("transfer_candidates", 16))
        cache = cfg.setdefault("_transfer_cache", {})  # the shortlist depends only on source data and targets
        key = (alpha, beta, m)
        if key not in cache:
            cache[key] = transfer_candidates(cfg["_order_est"], alpha, beta, ones, m)
        return _one(t, ltt_transfer(cfg["_order_est"], est, alpha, beta, delta, ones, m, ctx.pmethod, cache[key])[0])
    raise ValueError(f"Unknown method {method}")


def _best_f1_gate(ctx, t, allowed, alpha, beta, delta, est_full) -> int:
    m = int(allowed.sum())
    if m == 0:
        return -1
    p = ctx.p_pt(t, alpha, beta)
    valid = allowed & (p <= delta / m)
    return cheapest(valid, est_full)


def _ctd(ctx: SplitContext, t, alpha, beta, delta) -> Choice:
    """Calibrate-Then-Delegate (Pona et al., arXiv 2604.14251), adapted. NOT a reproduction.

    Kept from the paper: a single delegation threshold; the calibration set is divided 30% / 70%; the 30% part
    estimates risks and orders the candidate thresholds (Pareto filter, safest first); the 70% part runs
    Learn then Test by fixed-sequence testing at level δ (no multiplicity correction); of the certified thresholds
    the one with the lowest cost on the 30% part is deployed; "no policy" if none is certified; the verifier's
    decision overwrites the detector's for delegated inputs.
    Changed: (i) there is no learned delegation-value probe; the delegation signal is the detector score's
    closeness to the detector's operating point (the paper's uncertainty-based baseline, in raw score space),
    so the threshold is a half-width w, delegating s in [τ_det - w, τ_det + w); (ii) τ_det is the best-F1
    detector threshold on the 30% part; (iii) both risks (frame-averaged false alerts, misses) are controlled
    jointly through the intersection-union p-value max(p_FA, p_miss) instead of one risk at a time;
    (iv) the verifier alerts iff P(yes) >= 0.5.
    """
    g = t.grid
    e_opt = ctx.est_opt(t)
    tau_det = float(g.lo[_best_f1(e_opt, g)])
    widths = ctx.cfg.get("ctd", {}).get("widths", [round(0.05 * i, 2) for i in range(0, 10)])
    allowed = _ctd_family(g, tau_det, widths)
    order = ctx.order(t, alpha, beta, allowed, ("ctd", tau_det), order_by="margin")
    valid = _sequence(order, ctx.p_pt(t, alpha, beta), delta)
    return _one(t, cheapest(valid, e_opt))


def select(method: str, t: LossTables, est: Estimates, rows: np.ndarray, alpha: float, beta: float | None,
           delta: float, cfg: dict, rng: np.random.Generator) -> int:
    """Index of the chosen setting in t.grid (-1: none). Legacy entry point for the single-table methods."""
    ctx = SplitContext(t, rows, cfg, rng)
    ctx._c[("est", id(t))] = est
    ch = choose(method, ctx, alpha, beta, delta)
    return -1 if ch.infeasible else ch.parts[0][1]
