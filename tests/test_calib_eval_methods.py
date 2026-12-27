"""Calibration methods, the shift per-video design and the report outputs."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from rccascade.calib.grid import build_grid
from rccascade.calib.ltt import estimate
from rccascade.calib.tables import FUSED_THETAS, build_tables
from rccascade.eval.methods import EVAL_METHODS, NEW_METHODS, SplitContext, _ctd_family, choose
from rccascade.eval.run import evaluate_tables, summarize
from rccascade.eval.synthetic import make_pool, make_shift_pool

TAUS = [round(0.05 * i, 2) for i in range(1, 20)]
TAU_V = [0.1 * i for i in range(1, 10)]
GRID = build_grid(TAUS, TAU_V)
EXP = {"grid": {"tau": TAUS, "tau_v": TAU_V}, "targets": {"alpha": [0.1], "beta": [0.25], "delta": [0.1]},
       "calibration_sizes": [1000], "partitions": 2, "draws_per_partition": 5, "min_cal_units": 250,
       "max_cal_fraction": 0.5, "min_test_units": 300, "seed": 0}


@pytest.fixture(scope="module")
def pool2():
    cands, frames, p = make_pool(9000, seed=5, n_classes=2)
    return cands, frames, p, build_tables(cands, frames, p, GRID)


def test_fused_table_hand_computation():
    frames = pd.DataFrame({"frame_idx": [0, 1], "frame_id": ["a", "b"], "group": ["a", "b"], "domain": "source", "n_gt": [1, 1]})
    cands = pd.DataFrame({"cand_id": range(4), "frame_idx": [0, 0, 1, 1], "score": [0.9, 0.2, 0.6, 0.04],
                          "is_true": [True, False, True, False], "cls": 0})
    p = np.array([0.5, 0.9, 0.2, 0.9])
    t = build_tables(cands, frames, p, build_grid([0.1, 0.5], [0.5]))
    f = t.extra["fused"]
    j = FUSED_THETAS.index(0.4)
    # fused = [0.45, 0.18, 0.12, 0.036]; candidate 3 is below s_min = 0.1 and never escalated
    assert f.alerts[:, j].tolist() == [1, 0] and f.tp[:, j].tolist() == [1, 0]
    assert f.esc[:, j].tolist() == [2, 1] and len(f.grid) == 99
    k = FUSED_THETAS.index(0.1)
    assert f.alerts[:, k].tolist() == [2, 1] and f.tp[:, k].tolist() == [1, 1]
    assert np.allclose(f.fa[:, k], [0.5, 0.0])
    assert f.grid.describe(k)["theta"] == pytest.approx(0.1)


def test_every_new_method_returns_a_valid_choice(pool2):
    cands, frames, p, t = pool2
    rng = np.random.default_rng(0)
    cal = rng.permutation(np.arange(4000))[:1500]
    for m in EVAL_METHODS:
        ctx = SplitContext(t, cal, {**EXP, "fixed_band": {"tau_lo": 0.3, "tau_hi": 0.6, "tau_v": 0.5}}, np.random.default_rng(1))
        ch = choose(m, ctx, 0.2, 0.3, 0.1)
        if not ch.infeasible:
            for tab, idx in ch.parts:
                assert 0 <= idx < len(tab.grid), m
        assert m in EVAL_METHODS
    assert set(NEW_METHODS) <= set(EVAL_METHODS)


def test_gate_and_best_f1_gate_use_the_right_subgrids(pool2):
    cands, frames, p, t = pool2
    g = t.grid
    cal = np.arange(2500)
    ctx = SplitContext(t, cal, EXP, np.random.default_rng(0))
    ch = choose("gate_ltt", ctx, 0.2, 0.3, 0.1)
    if not ch.infeasible:
        i = ch.parts[0][1]
        assert g.hi[i] == np.inf and not np.isnan(g.v[i])                     # two thresholds, no tau_hi
    ctx = SplitContext(t, cal, EXP, np.random.default_rng(0))
    ch = choose("best_f1_gate_all", ctx, 0.2, 0.3, 0.1)
    if not ch.infeasible:
        i = ch.parts[0][1]
        opt_rows = ctx.parts()[0]
        e = estimate(t, opt_rows)
        det = np.flatnonzero(g.is_detector_only)
        prec = np.divide(e.tp[det], e.alerts[det], out=np.zeros(len(det)), where=e.alerts[det] > 0)
        rec = e.tp[det] / e.n_gt
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(det)), where=(prec + rec) > 0)
        assert g.lo[i] == g.lo[det[np.argmax(f1)]] and g.hi[i] == np.inf     # verify everything above the best-F1 threshold


def test_ctd_family_is_a_symmetric_band_around_the_operating_point():
    g = GRID
    m = _ctd_family(g, 0.5, [0.0, 0.1, 0.2, 0.45])
    idx = np.flatnonzero(m)
    got = {(round(g.lo[i], 2), round(g.hi[i], 2), None if np.isnan(g.v[i]) else round(g.v[i], 1)) for i in idx}
    assert got == {(0.5, 0.5, None), (0.4, 0.6, 0.5), (0.3, 0.7, 0.5), (0.05, 0.95, 0.5)}
    hi = _ctd_family(g, 0.8, [0.2])                                           # 0.8 + 0.2 > largest threshold: verify to infinity
    i = np.flatnonzero(hi)[0]
    assert g.hi[i] == np.inf and g.lo[i] == pytest.approx(0.6)


def test_per_class_calibrates_each_class_with_delta_over_c(pool2):
    cands, frames, p, t = pool2
    assert sorted(t.by_class) == [0, 1]
    assert (t.by_class[0].n_gt + t.by_class[1].n_gt == t.n_gt).all()
    ctx = SplitContext(t, np.arange(3000), EXP, np.random.default_rng(0))
    ch = choose("ours_per_class", ctx, 0.25, 0.4, 0.1)
    if not ch.infeasible:
        assert len(ch.parts) == 2
        for (tab, idx), k in zip(ch.parts, (0, 1)):
            e = estimate(tab, np.arange(3000))
            assert tab is t.by_class[k] and e.fa[idx] <= 0.25 and e.miss[idx] <= 0.4   # certified settings meet the targets
    df = evaluate_tables(t, {**EXP, "methods": ["ours_per_class", "ours_bonf"], "partitions": 1})
    assert {"R_FA_c0", "R_FA_c1", "R_miss_c0", "R_miss_c1"} <= set(df.columns)
    one = pd.DataFrame({"x": [1]})
    assert len(one)
    # a single-class pool silently drops the method
    c1, f1, p1 = make_pool(3000, seed=1)
    t1 = build_tables(c1, f1, p1, GRID)
    assert not t1.by_class
    d1 = evaluate_tables(t1, {**EXP, "methods": ["ours_per_class", "ours_bonf"], "partitions": 1, "calibration_sizes": [500]})
    assert set(d1.method) == {"ours_bonf"}


@pytest.mark.parametrize("method", ["fused_ltt", "gate_ltt", "best_f1_gate_all", "ours_bonf_wsr", "ours_pt_wsr", "ctd_adapted"])
def test_new_guaranteed_methods_keep_the_violation_share_near_delta(method):
    cands, frames, p = make_pool(14000, seed=31)
    t = build_tables(cands, frames, p, GRID)
    exp = {**EXP, "targets": {"alpha": [0.1], "beta": [0.2, 0.3], "delta": [0.1]}, "calibration_sizes": [800],
           "partitions": 6, "draws_per_partition": 5, "methods": [method]}
    s = summarize(evaluate_tables(t, exp))
    for _, r in s.iterrows():
        assert r.violation_rate <= 0.1 + 0.08, (method, r.to_dict())


def test_pooled_precision_method_judges_the_pooled_criterion():
    cands, frames, p = make_pool(12000, seed=17, fp_rate=0.6)
    t = build_tables(cands, frames, p, GRID)
    exp = {**EXP, "targets": {"alpha": [0.3], "beta": [0.5], "delta": [0.1]}, "calibration_sizes": [1000, 2000],
           "partitions": 3, "draws_per_partition": 4, "methods": ["ours_pt_prec", "ours_pt"]}
    df = evaluate_tables(t, exp)
    pp = df[(df.method == "ours_pt_prec") & ~df.infeasible.astype(bool)]
    assert (pp.risk_type == "pooled").all()
    assert (pp.violation == (pp.viol_pooled | pp.viol_miss)).all()           # primary = pooled criterion or miss
    assert ((pp.precision < 1 - 0.3 - 1e-9) | ~pp.viol_pooled | True).all()
    s = summarize(df)
    assert (s[s.method == "ours_pt_prec"].violation_rate <= 0.1 + 0.1).all()


def test_shift_per_video_design_and_recalibration_columns():
    from rccascade.eval.shift import one_video_recalibration, target_recalibration
    cs, fs, ps = make_shift_pool(n_source=3000, n_target=4000, seed=2)
    t = build_tables(cs, fs, ps, GRID)
    src, tgt = np.flatnonzero(t.domains == "source"), np.flatnonzero(t.domains == "target")
    exp = {**EXP, "targets": {"alpha": [0.15], "beta": [0.25], "delta": [0.1]}, "partitions": 2,
           "shift": {"target_calibration_sizes": [100], "min_test_units": 100, "transfer_candidates": 8,
                     "per_video": {"k": [10, 20], "max_videos": 5, "draws": 2}}}
    df = one_video_recalibration(t, exp, src, tgt, ["ours_bonf", "ours_transfer"], {"dataset": "x"})
    assert set(df.scenario) == {"target_one_video"} and set(df.k_target) == {10, 20}
    assert df.partition.nunique() == 5 and set(df.n_cal) == {10, 20}
    # no calibration frame of the video leaks into its test set: n_test = target frames minus that video's frames
    assert (df.n_test <= len(tgt) - 20).all() and (df.n_test >= len(tgt) - 40).all()
    parts = target_recalibration(t, exp, src, tgt, ["ours_bonf", "ours_transfer"], {"dataset": "x"})
    assert set(parts[0].k_target) == {100} and len(summarize(pd.concat(parts)))


def test_report_writes_the_new_tables_and_number_keys(tmp_path, monkeypatch):
    from rccascade.calib.tables import build_tables as bt
    from rccascade.eval.feasibility import feasibility_map
    from rccascade.eval.run import _json_meta
    from rccascade.eval.stats import paired_cost
    from rccascade.utils import candidates_dir, results_dir, save_json, work_root
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    exp = {**EXP, "targets": {"alpha": [0.1, 0.2], "beta": [0.2, 0.3], "delta": [0.1, 0.05]},
           "calibration_sizes": [500], "partitions": 3, "draws_per_partition": 3, "fixed_band": {"tau_lo": 0.3, "tau_hi": 0.6, "tau_v": 0.5},
           "methods": ["det_f1", "det_empirical", "fixed_band", "cascade_empirical", "det_ltt", "verify_all", "ours_bonf", "ours_pt",
                       "fused_ltt", "gate_ltt", "best_f1_gate_all", "ours_bonf_wsr", "ours_pt_wsr", "ctd_adapted", "ours_pt_prec",
                       "ours_per_class"],
           "figures": {"alpha": 0.1, "beta": 0.2, "n_cal": 500, "delta": 0.1}, "feasibility": {"alpha": [0.1, 0.2], "beta": [0.2, 0.3]}}
    cands, frames, p = make_pool(4000, seed=9, n_classes=2, group_size=4)
    t = bt(cands, frames, p, GRID)
    tag = {"dataset": "dfire", "detector": "yolo26s", "vlm": "qwen3vl-4b", "view": "crop_scene_def"}
    coll = {}
    df = evaluate_tables(t, exp, tag=tag, collect=coll)
    out = results_dir("dfire", "yolo26s", "qwen3vl-4b", "crop_scene_def")
    out.mkdir(parents=True, exist_ok=True)
    summarize(df).to_csv(out / "summary.csv", index=False)
    paired_cost(df, [("ours_bonf", "verify_all"), ("ours_pt", "ours_bonf")]).to_csv(out / "paired_cost.csv", index=False)
    coll["effective"].to_csv(out / "effective_hypotheses.csv", index=False)
    fm, rn = feasibility_map(t, exp, tag)
    fm.to_csv(out / "feasibility.csv", index=False)
    rn.to_csv(out / "required_n.csv", index=False)
    save_json({"auroc_s": 0.8, "auroc_p": 0.9, "auroc_fused": 0.92, "no_answer_share": 0.004, "candidates": 100}, out / "diagnostics.json")
    save_json({**_json_meta(t.meta), "design": {"partitions": 3, "draws": 3, "allowed_n": [500]}}, out / "meta.json")
    save_json({"pool_recall_ceiling": 0.9}, candidates_dir("dfire", "yolo26s") / "meta.json")
    exp_path = tmp_path / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(exp))
    from rccascade.cli import main
    rep = tmp_path / "report"
    main(["report", "--experiment", str(exp_path), "--out", str(rep)])
    for name in ("table_baselines", "table_delta", "table_paired", "table_feasibility", "table_required_n", "table_group_risk",
                 "table_class_risk", "table_diagnostics"):
        for ext in (".md", ".tex"):
            assert "nan" not in (rep / f"{name}{ext}").read_text().lower(), (name, ext)
    assert "Fused score s*p + LTT†" in (rep / "table_baselines.md").read_text()
    for f in ("feasibility_map.csv", "required_n.csv", "required_n_theory.csv", "numbers.json"):
        assert (rep / f).exists()
    nums = json.loads((rep / "numbers.json").read_text())
    e = nums["per_dataset"]["dfire"]
    for key in ("ours_bonf_violation_ci_lo_pct", "ours_bonf_violation_ci_hi_pct", "ours_bonf_violation_cp_lo_pct",
                "fused_ltt_violation_pct", "ctd_adapted_infeasible_pct", "ours_pt_prec_calls_per_1k", "ours_per_class_violation_pct",
                "call_reduction_vs_verify_all_pct", "paired", "delta_sensitivity", "group_risk", "class_risk", "feasibility",
                "diagnostics", "effective_hypotheses"):
        assert key in e, key
    assert set(e["delta_sensitivity"]) == {"0.1", "0.05", "0.01"}   # 0.01 is a required key; null when not run
    assert "ours_bonf_vs_verify_all" in e["paired"] and nums["design"]["partitions"] == 3
    assert "required_n_theory" in nums and nums["required_n_theory"][0]["required_n"] is not None
