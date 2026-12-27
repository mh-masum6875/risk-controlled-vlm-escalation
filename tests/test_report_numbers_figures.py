"""Fig. 6 per rotation, Fig. 7 failure files (hand-sorted groups), shift numbers without a minimal-k statistic."""
import json

import numpy as np
import pandas as pd

from rccascade.calib.grid import build_grid
from rccascade.calib.tables import build_tables
from rccascade.eval import qualitative as ql
from rccascade.eval import report_numbers as v1
from rccascade.eval.plots import fig_shift
from rccascade.eval.report import _shift_stats, shift_numbers
from rccascade.eval.run import evaluate_tables
from rccascade.eval.shift import SHIFT_METHODS, target_recalibration
from rccascade.eval.synthetic import make_shift_pool
from test_report import EXP, TAUS


def _shift_df(name, seed):
    cs, fs, ps = make_shift_pool(n_source=1200, n_target=1200, seed=seed)
    t = build_tables(cs, fs, ps, build_grid(TAUS, [0.3, 0.5, 0.7]))
    src, tgt = np.flatnonzero(t.domains == "source"), np.flatnonzero(t.domains == "target")
    exp = {**EXP, "n_splits": 2}
    tag = {"dataset": name, "detector": "d", "vlm": "v", "view": "w"}
    parts = [evaluate_tables(t, {**exp, "min_test_units": 100}, SHIFT_METHODS, {**tag, "scenario": "source_to_target"}, cal_rows_pool=src, test_rows_fixed=tgt)]
    parts += target_recalibration(t, exp, src, tgt, list(SHIFT_METHODS) + ["ours_transfer"], tag)
    return pd.concat(parts, ignore_index=True)


def test_fig_shift_has_one_row_of_panels_per_rotation(tmp_path):
    df = pd.concat([_shift_df("cctv_gun_shift_loso_mgd", 1), _shift_df("cctv_gun_shift_loso_ucf", 2)], ignore_index=True)
    paths = fig_shift(df, tmp_path, 0.1, 0.2, 0.1)
    assert {p.suffix for p in paths} == {".pdf", ".png"} and all(p.exists() for p in paths)
    import matplotlib.image as mi
    two = mi.imread(tmp_path / "fig_shift.png").shape[0]
    fig_shift(df[df.dataset == "cctv_gun_shift_loso_mgd"], tmp_path / "one", 0.1, 0.2, 0.1)
    one = mi.imread(tmp_path / "one" / "fig_shift.png").shape[0]
    assert two > 1.6 * one            # two stacked rows against one


def test_shift_numbers_report_valid_and_violation_share_at_each_k_without_minimal_k():
    raw = {"scenario": "target_recal", "method": "ours_bonf", "k_target": 50, "violation_rate": 0.02, "violation_ci_lo": 0.0,
           "violation_ci_hi": 0.05, "infeasible_rate": 0.25, "calls_per_1k_mean": 300.0, "R_FA_mean": 0.07, "R_miss_mean": 0.15, "n_cal_target": 50}
    rows = [{"_raw": raw}, {"_raw": {**raw, "k_target": 100, "infeasible_rate": 0.1}},
            {"_raw": {**raw, "scenario": "source_to_target", "k_target": np.nan, "n_cal_target": 500}}]
    sh = shift_numbers(rows)
    assert sh["recalibration"]["ours_bonf"]["50"]["valid_pct"] == 75.0 and sh["recalibration"]["ours_bonf"]["100"]["valid_pct"] == 90.0
    assert sh["recalibration"]["ours_bonf"]["50"]["violation_pct"] == 2.0 and sh["source_to_target"]["ours_bonf"]["n"] == 500
    assert "smallest_k_feasible_in_half_of_splits" not in sh
    assert _shift_stats({"infeasible_rate": None})["valid_pct"] is None


def test_shift_by_rotation_keys_and_max_violation():
    blk = {"cctv_gun_shift_loso_ucf": {"recalibration": {"ours_bonf": {"50": {"violation_pct": 3.0}, "100": {"violation_pct": 7.5}},
                                                         "ours_pt": {"50": {"violation_pct": None}}}},
           "cctv_gun_shift": {"recalibration": {}}}
    r = v1.shift_by_rotation(blk)
    assert set(r) == {"usrt", "ucf"} and r["ucf"]["recalibration_max_violation_pct"] == 7.5
    assert r["usrt"]["recalibration_max_violation_pct"] is None and r["ucf"]["dataset"] == "cctv_gun_shift_loso_ucf"


def test_qualitative_failure_files_keep_hand_labels(tmp_path):
    shown = [{"row": "False alert that got through", "cand_id": i, "frame_idx": i, "score": 0.5, "p_yes": 0.6, "group": ""} for i in range(4)]
    sizes = {"VLM rejected a false alarm": 10, "VLM confirmed a true alert": 8, "False alert that got through": 4, "True object dropped": 3}
    ql.write_failure_files(tmp_path, "sh17", (0.15, float("inf"), 0.5), sizes, shown)
    info = json.loads((tmp_path / "fig_qualitative.json").read_text())
    assert info["failure_groups"] is None and info["n_false_alerts"] == 4 and info["tau_v"] == 0.5
    f = tmp_path / "fig_qualitative_failures.csv"
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    df["group"] = ["blur", "blur", "occlusion", ""]
    df.to_csv(f, index=False)
    ql.write_failure_files(tmp_path, "sh17", (0.15, 0.6, 0.5), sizes, shown)        # a rerun must not wipe the labels
    assert pd.read_csv(f, dtype=str)["group"].dropna().tolist() == ["blur", "blur", "occlusion"]
    info = json.loads((tmp_path / "fig_qualitative.json").read_text())
    assert info["failure_groups"] == 2


def test_qualitative_numbers_read_the_json(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))
    d = tmp_path / "results" / "dfire" / "d" / "v" / "w" / "figures"
    d.mkdir(parents=True)
    (d / "fig_qualitative.json").write_text(json.dumps({"dataset": "dfire", "tau_lo": 0.1, "tau_hi": None, "tau_v": 0.4, "n_rejected": 5,
                                                         "n_confirmed": 6, "n_false_alerts": 2, "n_dropped": 1, "failure_groups": 2}))
    q, ok = v1.qualitative_numbers(tmp_path, "results", "d", "v", "w")
    assert ok and q["dataset"] == "dfire" and q["failure_groups"] == 2 and q["dfire"]["tau_hi"] is None
