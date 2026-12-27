"""Unit tests for boxes, p-values, loss tables and threshold selection (no GPU, no datasets)."""
import numpy as np
import pandas as pd
import pytest

from rccascade.boxes import greedy_match, iou_matrix, nms, overlap_coefficient
from rccascade.calib.grid import build_grid
from rccascade.calib.ltt import estimate, ltt_bonferroni, pareto_front, pvalues
from rccascade.calib.pvalues import bentkus_pvalue, hb_pvalue, hoeffding_pvalue
from rccascade.calib.tables import aggregate_by_group, build_tables
from rccascade.eval.methods import ALL_METHODS, select
from rccascade.eval.run import evaluate_tables, group_split, summarize
from rccascade.eval.synthetic import make_pool
from rccascade.vlm.score import yes_probability


# ------------------------------------------------------------------ boxes
def test_iou_and_overlap():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [20, 20, 30, 30]])
    assert np.allclose(iou_matrix(a, b), [[50 / 150, 1.0, 0.0]])
    inner = np.array([[2, 2, 4, 4]])
    assert overlap_coefficient(a, inner)[0, 0] == pytest.approx(1.0)


def test_greedy_match_one_to_one():
    gt = np.array([[0, 0, 10, 10]])
    pred = np.array([[0, 0, 10, 10], [0, 0, 9, 10]])
    m = greedy_match(pred, np.array([0.6, 0.9]), gt, 0.5)
    assert m.tolist() == [-1, 0]  # the higher-scoring duplicate wins, the other is a false alert


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 10, 10], [50, 50, 60, 60]])
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]


# ------------------------------------------------------------------ p-values
def test_pvalue_basics():
    assert hoeffding_pvalue(np.array([0.2]), 100, 0.1)[0] == pytest.approx(1.0)
    p_small = hb_pvalue(np.array([0.0]), 1000, 0.1)[0]
    assert p_small < 1e-10
    p = hb_pvalue(np.linspace(0, 0.2, 21), 500, 0.1)
    assert np.all(np.diff(p) >= -1e-12) and np.all((p >= 0) & (p <= 1))
    assert hb_pvalue(np.array([np.nan]), 10, 0.1)[0] == 1.0


@pytest.mark.parametrize("fn", [hoeffding_pvalue, lambda r, n, a: np.minimum(1, bentkus_pvalue(r, n, a)), hb_pvalue])
def test_pvalue_is_valid_under_the_null(fn):
    """At the boundary R = α, P(p <= δ) must not exceed δ (super-uniformity)."""
    rng = np.random.default_rng(0)
    alpha, n, delta = 0.1, 400, 0.1
    rhat = rng.binomial(n, alpha, size=20000) / n
    assert (fn(rhat, n, alpha) <= delta).mean() <= delta + 0.01


def test_yes_probability():
    p, ly, ln = yes_probability([("Yes", np.log(0.6)), (" yes", np.log(0.1)), ("No", np.log(0.3))])
    assert p == pytest.approx(0.7)
    assert np.isnan(yes_probability([("Maybe", -0.1)])[0])
    assert yes_probability([("No", -0.01)])[0] == 0.0


# ------------------------------------------------------------------ loss tables
def tiny_pool():
    frames = pd.DataFrame({"frame_idx": [0, 1, 2], "frame_id": ["a", "b", "c"], "group": ["a", "b", "c"],
                           "domain": "source", "n_gt": [1, 0, 2]})
    cands = pd.DataFrame({"cand_id": range(5), "frame_idx": [0, 0, 1, 2, 2],
                          "score": [0.9, 0.4, 0.5, 0.2, 0.7], "is_true": [True, False, False, True, True]})
    p = np.array([0.9, 0.1, 0.8, 0.95, 0.2])
    return cands, frames, p


def test_tables_match_hand_computation():
    cands, frames, p = tiny_pool()
    grid = build_grid([0.3, 0.6], [0.5])
    t = build_tables(cands, frames, p, grid)
    # λ = (0.3, 0.6, 0.5): frame0 alerts {0.9 direct} (0.4 verified p=0.1 -> no); frame1 {0.5 verified p=0.8 -> alert, false};
    # frame2 {0.7 direct (true); 0.2 below τ_lo}
    j = grid.find(0.3, 0.6, 0.5)
    assert t.alerts[:, j].tolist() == [1, 1, 1]
    assert t.tp[:, j].tolist() == [1, 0, 1]
    assert t.esc[:, j].tolist() == [1, 1, 0]
    assert np.allclose(t.fa[:, j], [0, 1, 0])
    assert np.allclose(t.miss[:, j], [0, np.nan, 0.5], equal_nan=True)
    # detector only at 0.6
    k = grid.find(0.6, 0.6, None)
    assert t.alerts[:, k].tolist() == [1, 0, 1] and t.esc[:, k].sum() == 0
    # τ_hi = inf, τ_lo = 0.3: everything >= 0.3 goes to the VLM
    m = grid.find(0.3, np.inf, 0.5)
    assert t.esc[:, m].tolist() == [2, 1, 1]
    assert t.alerts[:, m].tolist() == [1, 1, 0]


def test_group_aggregation_keeps_bounds():
    cands, frames, p = make_pool(300, seed=1, group_size=5)
    t = build_tables(cands, frames, p, build_grid([0.3, 0.6], [0.5]))
    g = aggregate_by_group(t)
    assert g.n_frames == 60
    assert np.nanmax(g.fa) <= 1 and np.nanmin(g.fa) >= 0


def test_group_split_keeps_groups_whole():
    groups = np.repeat(np.arange(50), 4).astype(str)
    cal, test = group_split(groups, 37, np.random.default_rng(0))
    assert set(groups[cal]).isdisjoint(set(groups[test]))
    assert len(cal) >= 37 and len(cal) + len(test) == 200


def test_pareto_front():
    pts = np.array([[1, 1], [2, 2], [0, 3], [3, 0], [1, 1]])
    keep = pareto_front(pts)
    assert keep[0] and not keep[1] and keep[2] and keep[3]


# ------------------------------------------------------------------ methods
@pytest.fixture(scope="module")
def synthetic_tables():
    cands, frames, p = make_pool(6000, seed=3)
    grid = build_grid([round(0.05 * i, 2) for i in range(1, 20)], [0.1 * i for i in range(1, 10)])
    return build_tables(cands, frames, p, grid)


def test_every_method_returns_a_setting(synthetic_tables):
    t = synthetic_tables
    rng = np.random.default_rng(0)
    rows = np.arange(1000)
    est = estimate(t, rows)
    exp = {"fixed_band": {"tau_lo": 0.3, "tau_hi": 0.6, "tau_v": 0.5}}
    for m in ALL_METHODS:
        idx = select(m, t, est, rows, 0.2, 0.3, 0.1, exp, rng)
        assert -1 <= idx < len(t.grid), m


def test_cascade_is_never_costlier_than_verify_all(synthetic_tables):
    t = synthetic_tables
    est = estimate(t, np.arange(1500))
    full, _ = ltt_bonferroni(est, 0.1, 0.2, 0.1, np.ones(len(t.grid), bool))
    va_mask = (t.grid.lo == t.grid.lo.min()) & (t.grid.hi == np.inf)
    va, _ = ltt_bonferroni(est, 0.1, 0.2, 0.1, va_mask)
    assert full >= 0
    if va >= 0:  # full grid contains the verify-all settings but uses Bonferroni over more hypotheses
        assert est.cost[full] <= est.cost[va] + 1e-9 or pvalues(est, 0.1, 0.2)[va] > 0.1 / len(t.grid)


def test_ltt_guarantee_holds_on_synthetic_pool():
    """The share of splits where the realised test risk exceeds a target must stay near or below δ."""
    cands, frames, p = make_pool(20000, seed=7)
    grid = build_grid([0.1 * i for i in range(1, 10)], [0.2, 0.4, 0.6, 0.8])
    t = build_tables(cands, frames, p, grid)
    exp = {"targets": {"alpha": [0.1], "beta": [0.15, 0.25], "delta": 0.1}, "calibration_sizes": [800],
           "n_splits": 60, "min_test_units": 300, "seed": 0, "methods": ["ours_bonf", "ours_pt", "det_ltt"]}
    df = evaluate_tables(t, exp)
    s = summarize(df)
    for _, r in s.iterrows():
        assert r.violation_rate <= 0.1 + 0.08, r.to_dict()
    easy = s[(s.method == "ours_bonf") & (s.beta == 0.25)]
    assert easy.infeasible_rate.iloc[0] < 0.2


def test_transfer_recalibration_is_valid_on_the_target_domain():
    from rccascade.eval.shift import target_recalibration
    from rccascade.eval.synthetic import make_shift_pool
    cs, fs, ps = make_shift_pool(n_source=3000, n_target=4000, seed=2)
    grid = build_grid([round(0.05 * i, 2) for i in range(1, 20)], [0.2, 0.4, 0.6, 0.8])
    t = build_tables(cs, fs, ps, grid)
    src, tgt = np.flatnonzero(t.domains == "source"), np.flatnonzero(t.domains == "target")
    exp = {"targets": {"alpha": [0.15], "beta": [0.25], "delta": 0.1}, "n_splits": 40, "seed": 0,
           "shift": {"target_calibration_sizes": [1000], "min_test_units": 100, "transfer_candidates": 16}}
    df = pd.concat(target_recalibration(t, exp, src, tgt, ["ours_transfer", "ours_bonf"], {}))
    s = summarize(df).set_index("method")
    assert s.loc["ours_transfer", "violation_rate"] <= 0.1 + 0.08
    assert s.loc["ours_transfer", "infeasible_rate"] <= s.loc["ours_bonf", "infeasible_rate"] + 0.1
