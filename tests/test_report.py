"""`rcc report` on fake results built from synthetic pools (no GPU, no datasets)."""
import json

import numpy as np
import pandas as pd
import yaml

from rccascade.calib.grid import build_grid
from rccascade.calib.tables import build_tables
from rccascade.eval.run import evaluate_tables, summarize
from rccascade.eval.shift import SHIFT_METHODS, target_recalibration
from rccascade.eval.synthetic import make_pool, make_shift_pool
from rccascade.utils import candidates_dir, results_dir, save_json, work_root

TAUS = [round(0.1 * i, 1) for i in range(1, 10)]
TAU_V = [0.3, 0.5, 0.7]
EXP = {"grid": {"tau": TAUS, "tau_v": TAU_V}, "targets": {"alpha": [0.1, 0.2], "beta": [0.2], "delta": 0.1},
       "calibration_sizes": [500], "n_splits": 3, "min_test_units": 300, "seed": 0,
       "methods": ["det_f1", "det_empirical", "fixed_band", "cascade_empirical", "det_ltt", "verify_all",
                   "ours_bonf", "ours_pt", "ours_lo_only", "ours_hi_only"],
       "fixed_band": {"tau_lo": 0.3, "tau_hi": 0.6, "tau_v": 0.5},
       "shift": {"target_calibration_sizes": [100, 500], "min_test_units": 100, "transfer_candidates": 8},
       "figures": {"alpha": 0.1, "beta": 0.2, "n_cal": 500}}


def _write_run(ds, det, vlm, view, seed):
    cands, frames, p = make_pool(2500, seed=seed)
    t = build_tables(cands, frames, p, build_grid(TAUS, TAU_V))
    df = evaluate_tables(t, EXP, tag={"dataset": ds, "detector": det, "vlm": vlm, "view": view})
    out = results_dir(ds, det, vlm, view)
    out.mkdir(parents=True, exist_ok=True)
    summarize(df).to_csv(out / "summary.csv", index=False)


def _fake_results():
    for i, ds in enumerate(("sh17", "dfire")):
        for j, det in enumerate(("yolo26s", "rfdetr-s")):
            _write_run(ds, det, "qwen3vl-4b", "crop_scene_def", seed=10 * i + j)
        save_json({"pool_recall_ceiling": 0.9 + 0.01 * i}, candidates_dir(ds, "yolo26s") / "meta.json")
    _write_run("sh17", "yolo26s", "qwen3vl-2b", "crop_scene_def", seed=7)  # partial VLM-size ablation
    # shift study
    cs, fs, ps = make_shift_pool(n_source=1500, n_target=1500, seed=3)
    t = build_tables(cs, fs, ps, build_grid(TAUS, TAU_V))
    src, tgt = np.flatnonzero(t.domains == "source"), np.flatnonzero(t.domains == "target")
    exp = {**EXP, "n_splits": 2}
    tag = {"dataset": "cctv_gun_shift", "detector": "yolo26s", "vlm": "qwen3vl-4b", "view": "crop_scene_def"}
    parts = [evaluate_tables(t, {**exp, "min_test_units": 100}, SHIFT_METHODS, {**tag, "scenario": "source_to_target"},
                             cal_rows_pool=src, test_rows_fixed=tgt)]
    parts += target_recalibration(t, exp, src, tgt, list(SHIFT_METHODS) + ["ours_transfer"], tag)
    out = results_dir("cctv_gun_shift", "yolo26s", "qwen3vl-4b", "crop_scene_def") / "shift"
    out.mkdir(parents=True, exist_ok=True)
    summarize(pd.concat(parts, ignore_index=True)).to_csv(out / "summary.csv", index=False)
    # latency
    save_json({"detector": {"n": 200, "mean_ms": 2.5, "p50_ms": 2.4, "p95_ms": 3.1, "backend": "tensorrt-fp16"},
               "vlm": {"n": 200, "mean_ms": 80.0, "p50_ms": 78.0, "p95_ms": 95.0, "throughput_per_s": 40.0,
                       "batch_size": 64, "hf_id": "x", "view": "crop_scene_def"}, "gpu": "NVIDIA A100"},
              work_root() / "bench" / "sh17" / "yolo26s__qwen3vl-4b__crop_scene_def.json")
    save_json({"detector": {"n": 200, "mean_ms": 6.0, "p50_ms": 5.8, "p95_ms": 7.0, "backend": "pytorch-optimized"}},
              work_root() / "bench" / "sh17" / "rfdetr-s__none__crop_scene_def.json")


def test_report_tables_and_numbers(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    _fake_results()
    exp_path = tmp_path / "experiment.yaml"  # the default name: reads results/, not results_<tag>/
    exp_path.write_text(yaml.safe_dump(EXP))
    from rccascade.cli import main
    out = tmp_path / "report"
    main(["report", "--experiment", str(exp_path), "--out", str(out)])

    for name in ("table3_main", "table4_ablations", "table5_latency", "table_shift"):
        for ext in (".md", ".tex"):
            text = (out / f"{name}{ext}").read_text()
            assert "nan" not in text.lower(), (name, ext)
        tex = (out / f"{name}.tex").read_text()
        assert "\\toprule" in tex and "\\bottomrule" in tex and "τ" not in tex and "†" not in tex

    main_md = (out / "table3_main.md").read_text()
    for label in ("SH17", "D-Fire", "B1 Detector, best F1", "Cascade + LTT (ours)†", "B4 Verify all + LTT†"):
        assert label in main_md
    rows = [ln for ln in main_md.splitlines() if ln.startswith("| SH17") or ln.startswith("| D-Fire")]
    assert len(rows) == 2 * 8
    sh17_ours = [ln for ln in rows if ln.startswith("| SH17") and "Cascade + LTT (ours)" in ln][0]
    gpu_cell = sh17_ours.strip("|").split("|")[-1].strip()
    assert gpu_cell != "–" or "100.0 |" in sh17_ours  # GPU ms present unless no feasible split

    abl = (out / "table4_ablations.md").read_text()
    assert "qwen3vl-2b" in abl and "rfdetr-s" in abl and "Bonferroni vs Pareto" in abl
    missing = (out / "missing.txt").read_text()
    assert "qwen3vl-8b" in missing and "yolo26m" in missing and "cctv_gun" in missing

    lat = (out / "table5_latency.md").read_text()
    assert "yolo26s" in lat and "rfdetr-s" in lat and "qwen3vl-4b" in lat and "NVIDIA A100" in lat

    shift_md = (out / "table_shift.md").read_text()
    assert "Old-domain shortlist (ours)†" in shift_md and "recalibrated on new domain" in shift_md

    nums = json.loads((out / "numbers.json").read_text())
    assert nums["settings"]["alpha"] == 0.1 and nums["settings"]["n_cal"] == 500
    for ds in ("sh17", "dfire"):
        e = nums["per_dataset"][ds]
        for key in ("ours_bonf_violation_pct", "det_f1_violation_pct", "ours_bonf_infeasible_pct",
                    "call_reduction_vs_verify_all_pct", "recall_ceiling"):
            assert key in e
        assert 0 <= e["ours_bonf_violation_pct"] <= 100
    assert nums["per_dataset"]["sh17"]["recall_ceiling"] == 0.9
    assert nums["overall"]["datasets"] == ["sh17", "dfire"]
    assert "recalibration" in nums["shift"] and "ours_transfer" in nums["shift"]["recalibration"]
    assert nums["latency"]["detector"]["yolo26s"]["mean_ms"] == 2.5
