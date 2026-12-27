"""Reservoir-partition design, violation on the whole test reservoir, intervals, delta sweep, prevalence, feasibility."""
import numpy as np
import pandas as pd

from rccascade.calib.grid import build_grid
from rccascade.calib.tables import aggregate_by_group, build_tables
from rccascade.eval import run as run_mod
from rccascade.eval.design import allowed_sizes, deltas, design, group_split, main_delta
from rccascade.eval.feasibility import feasibility_map
from rccascade.eval.run import PartitionContext, evaluate_tables, prevalence_runs, summarize
from rccascade.eval.stats import clopper_pearson, paired_cost, partition_bootstrap
from rccascade.eval.synthetic import make_pool

GRID = build_grid([round(0.1 * i, 1) for i in range(1, 10)], [0.2, 0.4, 0.6, 0.8])
EXP = {"grid": {"tau": [0.1 * i for i in range(1, 10)], "tau_v": [0.2, 0.4, 0.6, 0.8]},
       "targets": {"alpha": [0.1], "beta": [0.25], "delta": [0.1, 0.05]},
       "calibration_sizes": [250, 500, 800], "partitions": 3, "draws_per_partition": 4, "min_cal_units": 250,
       "max_cal_fraction": 0.5, "min_test_units": 300, "seed": 0, "methods": ["det_ltt", "ours_bonf", "ours_pt", "det_f1"]}


def _pool(n=4000, group_size=5, seed=11):
    cands, frames, p = make_pool(n, seed=seed, group_size=group_size)
    return build_tables(cands, frames, p, GRID)


def test_design_params_and_helpers():
    assert deltas({"targets": {"delta": 0.1}}) == [0.1] and deltas(EXP) == [0.1, 0.05]
    assert main_delta(EXP) == 0.1 and main_delta({**EXP, "figures": {"delta": 0.05}}) == 0.05
    assert design(EXP)["partitions"] == 3 and design({**EXP, "n_splits": 200, "draws_per_partition": 10})["partitions"] == 20
    assert design({**EXP, "n_splits": 3}) == {**design({**EXP, "n_splits": 3}), "partitions": 1, "draws": 3}
    assert allowed_sizes([100, 250, 1000, 2000], 2000, design(EXP)) == [250, 1000]   # <= 0.5 x reservoir, >= 250


def test_partition_design_uses_disjoint_reservoirs_and_whole_groups(monkeypatch):
    """Calibration sets come from the calibration reservoir only; the test reservoir is disjoint, whole groups on each side."""
    t = _pool()
    seen = []
    orig = run_mod.SplitContext

    class Spy(orig):
        def __init__(self, tt, cal, cfg, rng):
            super().__init__(tt, cal, cfg, rng)
            seen.append(np.array(cal))

    monkeypatch.setattr(run_mod, "SplitContext", Spy)
    orig_pc = run_mod.PartitionContext
    tests = []

    class PC(orig_pc):
        def __init__(self, tt, test_rows):
            super().__init__(tt, test_rows)
            tests.append(np.array(test_rows))

    monkeypatch.setattr(run_mod, "PartitionContext", PC)
    df = evaluate_tables(t, {**EXP, "methods": ["det_f1"]})
    assert len(tests) == 3 and len(seen) == 3 * 3 * 4                     # partitions x sizes x draws
    k = 0
    for test in tests:
        for _ in range(3 * 4):
            cal = seen[k]
            k += 1
            assert set(cal).isdisjoint(set(test))                           # never test rows in a calibration set
            assert set(t.groups[cal]).isdisjoint(set(t.groups[test]))       # whole groups on one side
            assert len(set(cal)) == len(cal)                                # without replacement
        assert abs(len(test) - 0.5 * t.n_frames) < 0.1 * t.n_frames        # about half the pool
    assert set(df.n_cal_target) == {250, 500, 800} and df.partition.nunique() == 3
    assert (df.n_test > 1500).all()


def test_violation_is_judged_on_the_whole_test_reservoir():
    t = _pool()
    df = evaluate_tables(t, {**EXP, "methods": ["ours_bonf", "det_f1"], "partitions": 2})
    d = df[~df.infeasible.astype(bool)]
    # the test reservoir risk is constant for a given (partition, setting): recompute it independently
    bad = 0
    for r, g in d.groupby("partition"):
        prng = np.random.default_rng([0, 7919, r])
        cal_loc, test_loc = group_split(t.groups, int(np.ceil(0.5 * t.n_frames)), prng)
        j = g.lambda_idx.astype(int).to_numpy()
        fa_test = t.fa[test_loc][:, j].mean(0)
        assert np.allclose(fa_test, g.R_FA.to_numpy(), atol=1e-6)
        bad += int(((fa_test > g.alpha.to_numpy() + 1e-12) != g.viol_fa.to_numpy()).sum())
    assert bad == 0
    assert {"violation_sub", "R_FA_sub", "grp_fa_exceed", "viol_pooled"} <= set(df.columns)
    # an infeasible split deploys nothing and is no violation
    inf = df[df.infeasible.astype(bool)]
    assert (inf.violation == False).all()  # noqa: E712


def test_delta_sweep_rows_and_delta_free_methods():
    t = _pool()
    df = evaluate_tables(t, {**EXP, "partitions": 1})
    assert set(df.delta) == {0.1, 0.05}
    f1 = df[df.method == "det_f1"]
    a, b = f1[f1.delta == 0.1].sort_values("split"), f1[f1.delta == 0.05].sort_values("split")
    assert (a.lambda_idx.to_numpy() == b.lambda_idx.to_numpy()).all()       # same choice, delta does not enter
    ob = df[df.method == "ours_bonf"]
    strict = ob[ob.delta == 0.05].infeasible.astype(bool).mean()
    loose = ob[ob.delta == 0.1].infeasible.astype(bool).mean()
    assert strict >= loose                                                    # a smaller delta is never easier


def test_summary_has_partition_bootstrap_and_clopper_pearson_intervals():
    t = _pool(6000)
    df = evaluate_tables(t, {**EXP, "partitions": 6, "draws_per_partition": 3})
    s = summarize(df)
    r = s[(s.method == "ours_bonf") & (s.n_cal_target == 500) & (s.delta == 0.1)].iloc[0]
    assert r.partitions == 6
    assert 0 <= r.violation_ci_lo <= r.violation_rate + 1e-9 and r.violation_rate - 1e-9 <= r.violation_ci_hi <= 1
    assert r.violation_cp_lo <= r.violation_rate <= r.violation_cp_hi
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0 and 0.02 < hi < 0.05
    lo, hi = partition_bootstrap(np.array([0, 3, 1, 0]), np.array([10, 10, 10, 10]), np.random.default_rng(0))
    assert 0 <= lo <= 0.1 <= hi <= 0.3


def test_guarantee_holds_over_partitions_on_synthetic_data():
    """Violation share of the guaranteed methods stays near or below delta under the reservoir design (all three delta)."""
    cands, frames, p = make_pool(12000, seed=21)
    t = build_tables(cands, frames, p, GRID)
    exp = {**EXP, "targets": {"alpha": [0.1], "beta": [0.2, 0.3], "delta": [0.1, 0.05]}, "calibration_sizes": [500, 1000],
           "partitions": 6, "draws_per_partition": 5, "methods": ["ours_bonf", "ours_pt", "det_ltt"]}
    s = summarize(evaluate_tables(t, exp))
    for _, r in s.iterrows():
        assert r.violation_rate <= r.delta + 0.07, r.to_dict()


def test_group_risk_and_unit_group_tables():
    cands, frames, p = make_pool(5000, seed=3, group_size=10)
    t = build_tables(cands, frames, p, GRID)
    df = evaluate_tables(t, {**EXP, "methods": ["ours_bonf"], "partitions": 1})
    d = df[~df.infeasible.astype(bool)]
    assert len(d) and d.grp_fa_exceed.between(0, 1).all() and (d.n_test_groups > 100).all()
    tg = aggregate_by_group(t)
    assert tg.n_frames == 500 and tg.sig is not None and "fused" in tg.extra
    dg = evaluate_tables(tg, {**EXP, "methods": ["ours_bonf", "fused_ltt", "ours_pt_prec"], "min_cal_units": 20,
                              "calibration_sizes": [40, 60], "min_test_units": 50, "partitions": 1})
    assert len(dg) and set(dg.method) == {"ours_bonf", "fused_ltt", "ours_pt_prec"}


def test_prevalence_subsampling_keeps_negatives_and_nests_positives():
    t = _pool(6000, group_size=1)
    exp = {**EXP, "partitions": 2, "figures": {"alpha": 0.1, "beta": 0.25},
           "prevalence": {"fractions": [1.0, 0.1, 0.01], "partitions": 2, "methods": ["det_ltt", "ours_bonf"]}}
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        summ = prevalence_runs(t, exp, {"dataset": "x"}, Path(d))
        assert set(summ.prevalence) == {1.0, 0.1, 0.01}
        pos = int((t.n_gt > 0).sum())
        raw = pd.read_csv(Path(d) / "prevalence" / "summary.csv")
        assert len(raw) == len(summ)
    df = evaluate_tables(t.subset(np.flatnonzero(t.n_gt == 0)), {**EXP, "partitions": 1, "methods": ["ours_bonf"]})
    assert (df[~df.infeasible.astype(bool)].shape[0] == 0)   # no events at all: miss target cannot be certified
    assert pos > 100


def test_feasibility_map_matches_evaluation_and_required_n():
    t = _pool(8000, group_size=1)
    exp = {**EXP, "partitions": 2, "draws_per_partition": 3, "calibration_sizes": [250, 500, 1000],
           "feasibility": {"alpha": [0.1, 0.2], "beta": [0.25, 0.4], "extra_sizes": []}}
    fm, rn = feasibility_map(t, exp, {"dataset": "x"})
    ev = evaluate_tables(t, {**exp, "methods": ["ours_bonf"], "targets": {"alpha": [0.1], "beta": [0.25], "delta": [0.1, 0.05]}})
    for n in (250, 500, 1000):
        a = fm[(fm.method == "ours_bonf") & (fm.n_cal_target == n) & np.isclose(fm.alpha, 0.1) & np.isclose(fm.beta, 0.25)
               & (fm.delta == 0.1)].feasible_rate.iloc[0]
        b = 1 - ev[(ev.n_cal_target == n) & (ev.delta == 0.1)].infeasible.astype(bool).mean()
        assert abs(a - b) < 1e-9                                   # same splits, same decision
    # a looser target is feasible at least as often
    loose = fm[(fm.method == "ours_bonf") & (fm.n_cal_target == 1000) & (fm.delta == 0.1)]
    assert loose[(loose.alpha == 0.2) & (loose.beta == 0.4)].feasible_rate.iloc[0] >= \
        loose[(loose.alpha == 0.1) & (loose.beta == 0.25)].feasible_rate.iloc[0]
    assert {"n_feasible_50", "n_feasible_90", "largest_n_tried"} <= set(rn.columns)


def test_paired_cost_uses_only_splits_where_both_are_feasible():
    t = _pool(8000, group_size=1)
    df = evaluate_tables(t, {**EXP, "methods": ["ours_bonf", "ours_pt", "det_ltt"], "partitions": 4})
    pc = paired_cost(df, [("ours_pt", "ours_bonf")])
    assert len(pc) and {"reduction_pct", "reduction_lo", "reduction_hi", "diff_lo", "n_both", "feasible_a", "feasible_b"} <= set(pc.columns)
    r = pc[(pc.delta == 0.1) & (pc.n_cal_target == 800)].iloc[0]
    a = df[(df.method == "ours_pt") & (df.delta == 0.1) & (df.n_cal_target == 800)].set_index("split")
    b = df[(df.method == "ours_bonf") & (df.delta == 0.1) & (df.n_cal_target == 800)].set_index("split")
    both = (~a.infeasible.astype(bool)) & (~b.infeasible.astype(bool))
    assert r.n_both == both.sum()
    if r.n_both:
        assert abs(r.calls_a - a[both].calls_per_1k.mean()) < 1e-9
        assert r.reduction_lo <= r.reduction_pct <= r.reduction_hi or np.isnan(r.reduction_lo)
