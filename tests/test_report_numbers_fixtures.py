"""Fake result trees for the v1 report tests: synthetic pools plus hand-written GPU-step outputs (no GPU, no datasets)."""
import csv
import json

import numpy as np
import pandas as pd

from rccascade.bench.e2e import simulate_alert_latency
from rccascade.data.audit import audit_heads_score
from rccascade.eval.shift import SHIFT_METHODS, target_recalibration
from rccascade.eval.synthetic import make_shift_pool
from rccascade.calib.grid import build_grid
from rccascade.calib.tables import build_tables
from rccascade.eval.run import evaluate_tables, summarize
from rccascade.utils import results_dir, save_json, work_root
from rccascade.vlm.diagnostics import batch_equivalence_metrics, paraphrase_metrics
from test_report import EXP, TAUS, _fake_results, _write_run

DET, VLM, VIEW = "yolo26s", "qwen3vl-4b", "crop_scene_def"


def write_summary_json(ds, seed=0):
    r = np.random.default_rng(seed)
    pm = int(r.integers(900, 1200))
    removed, leak = int(0.1 * pm), int(0.05 * pm)
    after = pm - leak
    group = {"frames": 800, "video_keys": 5, "frames_with_video_key": 700, "scene_keys": 9, "frames_with_scene_key": 600,
             "fine_groups": 321, "dup_clusters": 330, "coarse_groups": 120}
    save_json({"groups_in_pool": 321, "groups": {"pool": group, "pool_unfiltered": {**group, "frames": 850}},
               "dedup": {"pool_mapped": pm, "removed": removed, "fraction_removed": removed / after, "removed_unfiltered": removed + 3,
                         "fraction_removed_unfiltered": (removed + 3) / pm, "pool_final": after - removed, "pool_final_unfiltered": pm - removed - 3},
               "leakage": {"hamming": 4, "filter_applied": True, "reference_split": "train", "pool_mapped": pm, "n_leaking": leak,
                           "fraction_leaking": leak / pm, "removed": leak, "pool_final": after - removed,
                           "pool_final_unfiltered": pm - removed - 3}}, work_root() / "datasets" / ds / "summary.json")


def write_audit():
    d = work_root() / "datasets" / "sh17" / "audit_heads"
    d.mkdir(parents=True, exist_ok=True)
    items = [(f"h{i:04d}", "no_helmet" if i < 6 else "helmet") for i in range(12)]
    with open(d / "key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "rule"])
        w.writerows(items)
    for name, flip in (("A", {1}), ("B", {2, 7})):
        with open(d / f"annotator_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "judgement"])
            for i, (it, rule) in enumerate(items):
                j = rule if i not in flip else ("helmet" if rule == "no_helmet" else "no_helmet")
                w.writerow([it, j])
    return audit_heads_score(d / "key.csv", d / "annotator_A.csv", d / "annotator_B.csv", out_json=d / "audit_score.json")


def write_bench():
    for ds, off in (("sh17", 0.0), ("dfire", 0.5), ("cctv_gun", 1.0)):
        det = {"backend": "tensorrt-fp16", "n": 280, "mean_ms": 2.5 + off, "p50_ms": 2.4, "p95_ms": 3.1, "batch_size": 16,
               "batch_ms_per_frame": 1.2 + off}
        per = {"n": 400, "mean_ms": 80.0 + off, "p50_ms": 78.0, "p95_ms": 95.0, "prep_mean_ms": 12.0, "model_mean_ms": 68.0,
               "serving": {"16": {"batch_size": 16, "ms_per_candidate": 30.0 + off, "model_ms_per_candidate": 25.0, "throughput_per_s": 33.3},
                           "64": {"batch_size": 64, "ms_per_candidate": 20.0 + off, "model_ms_per_candidate": 15.0, "throughput_per_s": 50.0}}}
        vlm = {"protocol": {"serving_batch": 16, "scoring_batch": 64}, "n": 1200, "mean_ms": 82.0, "p50_ms": 79.0, "p95_ms": 96.0,
               "prep_mean_ms": 12.5, "model_mean_ms": 69.0, "serving": {"16": {"ms_per_candidate": 31.0, "model_ms_per_candidate": 26.0, "throughput_per_s": 32.0},
                                                                         "64": {"ms_per_candidate": 21.0, "model_ms_per_candidate": 16.0, "throughput_per_s": 47.6}},
               "throughput_per_s": 47.6, "batch_size": 64, "by_dataset": {ds: per}, "hf_id": "x", "view": VIEW}
        data = {"detector": det, "gpu": "NVIDIA A100"}
        if ds == "sh17":
            data["vlm"] = vlm
        save_json(data, work_root() / "bench" / ds / f"{DET}__{VLM}__{VIEW}.json")
        rng = np.random.default_rng(1)
        det_ms, vlm_ms = rng.uniform(2, 4, 200), rng.uniform(40, 120, 200)
        nb, nd = rng.integers(0, 3, 200), rng.integers(0, 2, 200)
        q = [simulate_alert_latency(det_ms, vlm_ms, nb, nd, r, 400, 0) for r in (1, 2, 5)]
        save_json({"dataset": ds, "detector": DET, "vlm": VLM, "view": VIEW, "frames_measured": 200, "queue": q},
                  work_root() / "bench" / ds / f"e2e__{DET}__{VLM}__{VIEW}.json")


def write_diagnostics_files():
    d = work_root() / "diagnostics"
    cmp = {"n_frames": 500, "max_abs_score_diff": 0.004, "mean_abs_score_diff": 0.0003, "p99_abs_score_diff": 0.002,
           "candidate_jaccard": 0.99, "frames_identical_set": 0.97}
    for det in (DET, "rfdetr-s", "rfdetr-m"):
        save_json({"dataset": "sh17", "detector": det, "n_frames": 500, "reference_backend": "pytorch-fp16",
                   "alternative_backend": "tensorrt-fp16", "reference_vs_alternative": cmp,
                   "reference_vs_reference_rerun": {**cmp, "max_abs_score_diff": 0.0, "frames_identical_set": 1.0}},
                  d / f"equiv_sh17_{det}.json")
    rows = [{"is_true": i % 3 == 0, "score": 0.2 + 0.6 * ((i * 7) % 10) / 10} for i in range(60)]
    p0 = np.array([0.8 if r["is_true"] else 0.3 for r in rows]) + np.linspace(0, 0.1, 60)
    var = {"p1": (np.clip(p0 - 0.05, 0, 1), np.zeros(60, bool)), "p2": (np.clip(p0 + 0.02, 0, 1), np.zeros(60, bool))}
    save_json({"dataset": "sh17", "detector": DET, "vlm": VLM, "view": VIEW, **paraphrase_metrics(rows, p0, var)},
              d / f"paraphrase_sh17_{DET}_{VLM}_{VIEW}.json")
    for ds in ("sh17", "dfire", "cctv_gun"):
        p1 = np.linspace(0, 1, 50)
        save_json({"dataset": ds, "batch_size_compared": 64, **batch_equivalence_metrics(p1, p1 + 0.001, p1 + 0.002)},
                  d / f"batch_check_{ds}_{DET}_{VLM}_{VIEW}.json")


def write_run_files(ds, unit="frame"):
    out = results_dir(ds, DET, VLM, VIEW)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"frames": 2500, "candidates": 4000, "groups": 400, "unit": unit, "grid_size": 1729, "recall_ceiling": 0.91,
               "design": {"partitions": 20, "draws": 10, "allowed_n": [250, 500]}}, out / "meta.json")
    save_json({"candidates": 4000, "true_candidates": 900, "auroc_s": 0.8, "auroc_p": 0.9, "auroc_fused": 0.92,
               "no_answer_share": 0.01, "auroc_p_within_s_ge_0.3": 0.88}, out / "diagnostics.json")
    save_json({"dataset": ds, "load_tables_seconds": 1.5, "evaluation_seconds": 120.0, "evaluation_minutes": 2.0, "total_seconds": 125.0,
               "n_splits_per_n": 200, "calibration": {"n_units": 1000, "reps": 20, "ours_bonf": {"seconds_mean": 0.8},
                                                      "ours_pt": {"seconds_mean": 1.1}}, "cpu_model": "x", "cpu_count": 8}, out / "timing.json")


def write_shift(ds):
    cs, fs, ps = make_shift_pool(n_source=1500, n_target=1500, seed=3)
    t = build_tables(cs, fs, ps, build_grid(TAUS, [0.3, 0.5, 0.7]))
    src, tgt = np.flatnonzero(t.domains == "source"), np.flatnonzero(t.domains == "target")
    exp = {**EXP, "n_splits": 2}
    tag = {"dataset": ds, "detector": DET, "vlm": VLM, "view": VIEW}
    parts = [evaluate_tables(t, {**exp, "min_test_units": 100}, SHIFT_METHODS, {**tag, "scenario": "source_to_source"}, cal_rows_pool=src),
             evaluate_tables(t, {**exp, "min_test_units": 100}, SHIFT_METHODS, {**tag, "scenario": "source_to_target"}, cal_rows_pool=src, test_rows_fixed=tgt)]
    parts += target_recalibration(t, exp, src, tgt, list(SHIFT_METHODS) + ["ours_transfer"], tag)
    out = results_dir(ds, DET, VLM, VIEW) / "shift"
    out.mkdir(parents=True, exist_ok=True)
    summarize(pd.concat(parts, ignore_index=True)).to_csv(out / "summary.csv", index=False)
    save_json({**tag, "total_seconds": 42.0}, out / "timing.json")


def build_world(full=True):
    """The synthetic demo results of tests/test_report.py; with full=True also every GPU-step output and extra folders."""
    _fake_results()
    if not full:
        return
    _write_run("cctv_gun", DET, VLM, VIEW, seed=5)
    for ds in ("sh17", "dfire", "cctv_gun"):
        write_summary_json(ds)
        write_run_files(ds, "group" if ds == "cctv_gun" else "frame")
    write_audit()
    write_bench()
    write_diagnostics_files()
    write_shift("cctv_gun_shift_loso_ucf")
    write_shift("cctv_gun_shift_loso_mgd")
    # frame-level analysis and design effect of the clip-level dataset
    alt = results_dir("cctv_gun", DET, VLM, VIEW) / "alt_unit_frame"
    alt.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(results_dir("cctv_gun", DET, VLM, VIEW) / "summary.csv")
    s[s.method.isin(["det_ltt", "verify_all", "ours_bonf", "ours_pt"])].to_csv(alt / "summary.csv", index=False)
    save_json({"method": "ours_bonf", "design_effect_fa": 3.2, "design_effect_miss": 2.1, "frames_per_group_mean": 40.0,
               "groups": 50, "frames": 2000}, results_dir("cctv_gun", DET, VLM, VIEW) / "design_effect.json")
    # one sensitivity folder only
    for ds, seed in (("sh17", 1), ("dfire", 11)):
        _write_run_tag(ds, "group", seed=seed)


def _write_run_tag(ds, tag, seed):
    from rccascade.calib.grid import build_grid as bg
    from rccascade.eval.synthetic import make_pool
    cands, frames, p = make_pool(2500, seed=seed)
    t = build_tables(cands, frames, p, bg(TAUS, [0.3, 0.5, 0.7]))
    df = evaluate_tables(t, EXP, tag={"dataset": ds, "detector": DET, "vlm": VLM, "view": VIEW})
    out = results_dir(ds, DET, VLM, VIEW, tag)
    out.mkdir(parents=True, exist_ok=True)
    summarize(df).to_csv(out / "summary.csv", index=False)
    save_json({"frames": 2500, "groups": 300, "recall_ceiling": 0.9}, out / "meta.json")
