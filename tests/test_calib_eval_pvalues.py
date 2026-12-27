"""Betting p-values (hedged capital), required-n data, Pareto front, pooled-precision loss, effective hypotheses."""
import numpy as np
import pandas as pd
import pytest

from rccascade.calib.grid import build_grid
from rccascade.calib.ltt import effective_hypotheses, estimate, ltt_bonferroni, pareto_front, wsr_pvalues
from rccascade.calib.pvalues import hb_pvalue, required_n
from rccascade.calib.tables import CAND_CAP, build_tables
from rccascade.calib.wsr import wsr_pvalue
from rccascade.eval.synthetic import make_pool


# ------------------------------------------------------------------ betting p-values
@pytest.mark.parametrize("name", ["bernoulli", "beta", "mixture"])
def test_wsr_pvalue_is_valid_at_the_boundary(name):
    """Pr(p <= u) <= u when the mean equals alpha, for three loss distributions on [0, 1]."""
    rng = np.random.default_rng(1)
    alpha, n, trials = 0.1, 300, 3000
    gen = {"bernoulli": lambda: (rng.random((n, trials)) < alpha).astype(float),
           "beta": lambda: rng.beta(0.2, 1.8, (n, trials)),                     # mean 0.1
           "mixture": lambda: np.where(rng.random((n, trials)) < 0.2, 0.5, 0.0)}[name]   # mean 0.1
    p = wsr_pvalue(gen(), alpha)
    for u in (0.1, 0.05, 0.01):
        assert (p <= u).mean() <= u + 0.012, (name, u, (p <= u).mean())


def test_false_certification_probability_is_below_delta():
    """Single hypothesis at its boundary and a family of true nulls: the share of calibration draws in which the
    Bonferroni procedure with betting p-values certifies any setting whose true risk is above the target is at most delta."""
    rng = np.random.default_rng(2)
    alpha, delta, n, m, trials = 0.1, 0.1, 400, 20, 1500
    risks = np.linspace(0.1, 0.3, m)                      # every setting is a true null (risk >= alpha)
    bad = 0
    for _ in range(trials):
        X = (rng.random((n, m)) < risks).astype(float)
        p = wsr_pvalue(X, alpha)
        bad += bool((p <= delta / m).any())
    assert bad / trials <= delta + 0.025


def test_wsr_pvalue_is_monotone():
    """(i) For fixed data the p-value does not increase when the target alpha is raised (the bets do not depend on alpha).
    (ii) When the losses are increased pointwise (coupled draws X_i = 1[U_i < r]), the p-value does not decrease."""
    rng = np.random.default_rng(3)
    X = (rng.random((500, 20)) < 0.05).astype(float)
    ps = np.array([wsr_pvalue(X, a) for a in (0.05, 0.08, 0.1, 0.15, 0.2)])
    assert (np.diff(ps, axis=0) <= 1e-12).all()
    for _ in range(200):
        u = rng.random(400)
        prev = -1.0
        for r in (0.0, 0.02, 0.05, 0.08, 0.1, 0.15):
            p = float(wsr_pvalue((u < r).astype(float), 0.1))
            assert p >= prev - 1e-12
            prev = p


def test_wsr_pvalue_edge_cases():
    assert wsr_pvalue(np.zeros(0), 0.1) == 1.0
    assert wsr_pvalue(np.ones(50), 0.1) == 1.0
    assert 0 <= wsr_pvalue(np.zeros(200), 0.1) < 1e-6


def test_wsr_screening_keeps_validity_and_never_lowers_p():
    cands, frames, p = make_pool(3000, seed=4)
    t = build_tables(cands, frames, p, build_grid([0.2, 0.4, 0.6], [0.3, 0.6]))
    rows = np.arange(800)
    est = estimate(t, rows)
    pv = wsr_pvalues(t, rows, 0.15, 0.3, est)
    full = np.maximum(wsr_pvalue(t.fa[rows], 0.15), wsr_pvalue(t.miss[rows][~np.isnan(t.miss[rows][:, 0])], 0.3))
    assert (pv >= full - 1e-12).all()
    screened = (est.fa > 0.15) | (np.nan_to_num(est.miss, nan=1) > 0.3)
    assert (pv[screened] == 1.0).all()


# ------------------------------------------------------------------ required calibration sizes
def test_required_n_reproduces_reference_values():
    """Reference values from hb_pvalue with Bonferroni over 1,729 settings at delta = 0.1."""
    assert required_n(0.1, 0.025, 0.1, 1729) == 225
    assert required_n(0.1, 0.05, 0.1, 1729) == 537
    assert required_n(0.05, 0.0125, 0.1, 1729) == 459
    assert required_n(0.05, 0.025, 0.1, 1729) == 1115
    n = required_n(0.1, 0.05, 0.1, 1729)
    assert hb_pvalue(np.array([0.05]), n, 0.1)[0] <= 0.1 / 1729
    assert required_n(0.1, 0.05, 0.01, 1729) > n          # a smaller delta needs more data
    assert required_n(0.1, 0.12, 0.1, 1) is None           # empirical risk above the target never certifies


# ------------------------------------------------------------------ Pareto front
def test_pareto_front_matches_brute_force():
    rng = np.random.default_rng(5)
    pts = np.round(rng.random((300, 3)), 1)                # many ties and duplicates
    brute = np.array([not any((q <= p).all() and (q < p).any() for q in pts) for p in pts])
    assert (pareto_front(pts) == brute).all()
    assert pareto_front(np.zeros((0, 3))).shape == (0,)


# ------------------------------------------------------------------ pooled-precision loss
def test_pooled_loss_is_bounded_and_matches_the_precision_condition():
    cands, frames, p = make_pool(4000, seed=6)
    t = build_tables(cands, frames, p, build_grid([0.2, 0.4, 0.6], [0.3, 0.6]))
    rows = np.arange(2500)
    alpha = 0.1
    A, TP = t.alerts[rows].astype(float), t.tp[rows].astype(float)
    assert A.max() <= CAND_CAP
    loss = ((A - TP) - alpha * A + alpha * CAND_CAP) / CAND_CAP
    assert loss.min() >= 0 and loss.max() <= 1
    est = estimate(t, rows, pooled_alpha=alpha)
    assert np.allclose(est.fa, loss.mean(0))
    # E[l] <= alpha  iff  sum F <= alpha * sum A (expected pooled false-alert share <= alpha)
    cond = (A - TP).sum(0) <= alpha * A.sum(0) + 1e-9
    assert ((est.fa <= alpha + 1e-12) == cond).all()


# ------------------------------------------------------------------ effective hypotheses
def test_effective_hypotheses_match_brute_force_alert_sets():
    cands, frames, p = make_pool(1200, seed=8)
    grid = build_grid([0.2, 0.4, 0.6, 0.8], [0.3, 0.6, 0.9])
    t = build_tables(cands, frames, p, grid)
    rows = np.arange(0, 700)
    res = effective_hypotheses(t, rows)
    sel = cands[cands.frame_idx.isin(rows)]
    pp = p[sel.index.values]
    s = sel.score.values
    sets = set()
    for j in range(len(grid)):
        direct = s >= grid.hi[j]
        if np.isnan(grid.v[j]):
            a = direct
        else:
            a = direct | ((s >= grid.lo[j]) & (s < grid.hi[j]) & (pp >= grid.v[j]))
        sets.add(tuple(np.flatnonzero(a)))
    assert res["n_alert_sets"] == len(sets) and res["grid_size"] == len(grid)
    assert res["n_loss_vectors"] <= res["n_alert_sets"]
    # thresholds above every score give the same (empty) alert set: redundant settings are counted once
    g2 = build_grid([0.2, 1.5, 2.0], [0.5])
    t2 = build_tables(cands, frames, p, g2)
    assert effective_hypotheses(t2, rows)["n_alert_sets"] < len(g2)
