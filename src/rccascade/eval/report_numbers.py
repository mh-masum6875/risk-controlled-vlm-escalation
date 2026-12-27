"""Producers for the reported numbers that are not plain evaluation summaries (docs/NUMBERS_KEYS.md).

This module holds (1) the registry of numbers.json keys (`REGISTRY`: pattern, meaning, unit, producer, required),
(2) readers for the files written by the GPU and data steps (bench, e2e, equivalence, diagnostics, audit, timing,
datasets/<ds>/summary.json, sensitivity result folders) and (3) the functions that turn them into numbers.json
blocks. `eval/report.py` calls `build_numbers`. Key paths are written with "/" in the registry and in the
machine-readable block of docs/NUMBERS_KEYS.md, because some key names contain dots (delta 0.05, auroc_p_within_s_ge_0.3).

Every key is ASCII. A block without data keeps its keys with the value null; it is never silently absent
(`skeleton`). Model ids become key ids by replacing "-" with "_" (`kid`): rfdetr-s -> rfdetr_s, qwen3vl-4b -> qwen3vl_4b.
"""
from __future__ import annotations

import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import LOG, load_json

DATASETS = ("sh17", "dfire", "cctv_gun")
FRAME_UNIT_DATASETS = ("sh17", "dfire")
M16 = ("det_f1", "det_empirical", "fixed_band", "cascade_empirical", "det_ltt", "verify_all", "ours_bonf", "ours_pt",
       "best_f1_gate_all", "gate_ltt", "fused_ltt", "ctd_adapted", "ours_bonf_wsr", "ours_pt_wsr", "ours_pt_prec",
       "ours_per_class")
DET_ONLY = ("det_f1", "det_empirical", "det_ltt")      # no VLM call
M4 = ("det_ltt", "verify_all", "ours_bonf", "ours_pt")
MSHIFT = ("det_ltt", "verify_all", "ours_bonf", "ours_pt", "ours_transfer")
MCLASS = ("ours_bonf", "ours_pt", "ours_per_class")
MABL = ("ours_bonf", "ours_pt", "ours_lo_only", "ours_hi_only")
DETECTORS = ("yolo26s", "yolo26m", "rfdetr-s", "rfdetr-m")
VLM_IDS = ("qwen3vl-2b", "qwen3vl-4b", "qwen3vl-8b", "qwen3vl-30b-a3b", "qwen35-4b", "gemma4-e4b")
ROTATIONS = ("usrt", "ucf")
SENS_TAGS = ("unit", "group", "unfiltered", "iou03", "hoeffding")
SHIFT_K = (50, 100, 250, 500, 1000)
VIDEO_K = (50, 100, 250)
RATES = (1, 2, 5)
DELTAS = (0.1, 0.05, 0.01)
PREV_FRACTIONS = ("1", "0.1", "0.01")
ALERT_DS, ALERT_RATE = "sh17", 2          # dataset and arrival rate behind latency.alert_latency_ms
MAIN_TARGET = "alpha_0.1_beta_0.2"
STATUS_BLOCKS = ("datasets_summary", "bench_detector", "bench_vlm", "bench_e2e", "bench_equiv", "paraphrase", "batch_check",
                 "audit", "timing", "alt_unit", "design_effect", "shift", "sensitivity_unit", "sensitivity_group",
                 "sensitivity_unfiltered", "sensitivity_iou03", "sensitivity_hoeffding", "qualitative")

METHOD_SUFFIXES = ("violation_pct", "violation_ci_lo_pct", "violation_ci_hi_pct", "violation_cp_lo_pct",
                   "violation_cp_hi_pct", "violation_sub_pct", "violation_pool_pct", "violation_given_feasible_pct",
                   "infeasible_pct", "calls_per_1k", "precision", "recall", "R_FA", "R_miss", "n_cal_mean")
SHIFT_STATS = ("n", "violation_pct", "violation_ci_lo_pct", "violation_ci_hi_pct", "infeasible_pct", "valid_pct",
               "calls_per_1k", "R_FA", "R_miss")
DIAG_STATS = ("candidates", "true_candidates", "auroc_s", "auroc_p", "auroc_fused", "auroc_p_within_s_ge_0.3",
              "auroc_p_within_s_ge_0p3", "no_answer_share")
VERIFIER_STATS = ("candidates", "auroc_s", "auroc_p", "auroc_fused", "auroc_p_within_s_ge_0p3", "no_answer_share")
BATCH_STATS = ("n", "batch_size_compared", "max_abs_diff_p", "mean_abs_diff_p", "p99_abs_diff_p",
               "batch_composition_max_abs_diff_p", "max_abs_diff_logit_margin")
LAT_DET = ("backend", "n", "mean_ms", "p50_ms", "p95_ms", "batch_size", "batch_ms_per_frame", "gpu")
LAT_VLM = ("n", "mean_ms", "p50_ms", "p95_ms", "prep_mean_ms", "model_mean_ms", "scoring_batch_size",
           "scoring_batch_ms_per_candidate", "scoring_throughput_per_s", "serving_batch_size",
           "serving_batch_ms_per_candidate", "serving_throughput_per_s", "gpu")
E2E_STATS = ("verified_mean_ms", "verified_p50_ms", "verified_p95_ms", "direct_p50_ms", "direct_p95_ms",
             "detector_wait_mean_ms", "vlm_wait_mean_ms", "vlm_utilisation", "stable", "share_frames_with_band",
             "frames_measured")
TIMING_STATS = ("load_tables_seconds", "evaluation_seconds", "evaluation_minutes", "total_seconds", "n_splits_per_n",
                "calibration_n_units", "calibration_reps", "calibration_seconds_ours_bonf", "calibration_seconds_ours_pt",
                "cpu_model", "cpu_count")
EQUIV_STATS = ("n_frames", "max_abs_score_diff", "mean_abs_score_diff", "p99_abs_score_diff", "candidate_jaccard",
               "set_agreement_pct", "reference_backend", "alternative_backend", "noise_max_abs_score_diff",
               "noise_set_agreement_pct")
SUMMARY_GROUP = ("frames", "video_keys", "frames_with_video_key", "scene_keys", "frames_with_scene_key", "fine_groups",
                 "dup_clusters", "coarse_groups")
SUMMARY_DEDUP = ("pool_mapped", "removed", "removed_unfiltered", "fraction_removed_filtered_pool",
                 "fraction_removed_unfiltered_pool", "pool_final", "pool_final_unfiltered")
SUMMARY_LEAK = ("hamming", "filter_applied", "pool_mapped", "n_leaking", "fraction_leaking", "removed", "pool_final",
                "pool_final_unfiltered")

DOMAINS: dict[str, tuple] = {
    "ds": DATASETS, "m": M16, "m4": M4, "mshift": MSHIFT, "mclass": MCLASS, "mabl": MABL, "msfx": METHOD_SUFFIXES,
    "delta": tuple(f"{d:g}" for d in DELTAS), "det": tuple(kid for kid in (d.replace("-", "_") for d in DETECTORS)),
    "vlm": tuple(v.replace("-", "_") for v in VLM_IDS), "rot": ROTATIONS, "tag": SENS_TAGS,
    "scen": ("source_to_source", "source_to_target"), "k": tuple(str(k) for k in SHIFT_K),
    "kv": tuple(str(k) for k in VIDEO_K), "fr": PREV_FRACTIONS, "rate": tuple(str(r) for r in RATES),
    "ss": SHIFT_STATS, "dg": DIAG_STATS, "vs": VERIFIER_STATS, "bs": BATCH_STATS, "ld": LAT_DET, "lv": LAT_VLM,
    "es": E2E_STATS, "ts": TIMING_STATS, "eq": EQUIV_STATS, "sg": SUMMARY_GROUP, "sd": SUMMARY_DEDUP, "sl": SUMMARY_LEAK,
    "pk": ("pool", "pool_unfiltered"), "status": STATUS_BLOCKS,
    "td": tuple(f"{d:g}" for d in DELTAS), "ta": ("0.05", "0.1", "0.2"), "tr": ("0.25", "0.5"),
    "tm": ("1729", "171", "99", "1"),
}
PATTERN_ONLY = ("pf", "gr", "ds_sfx", "pp", "rq", "fe", "sv", "mo", "m2")   # small fixed lists written out below
DOMAINS.update({
    "pf": ("frames", "candidates", "groups", "unit", "grid_size"),
    "gr": ("test_groups_mean", "share_groups_fa_over_alpha_pct", "share_groups_miss_over_beta_pct", "group_fa_q90", "group_miss_q90"),
    "ds_sfx": ("violation_pct", "violation_ci_lo_pct", "violation_ci_hi_pct", "infeasible_pct", "calls_per_1k"),
    "pp": ("reduction_pct", "reduction_ci_lo_pct", "reduction_ci_hi_pct", "diff_calls_per_1k", "diff_ci_lo", "diff_ci_hi",
           "n_both_feasible", "feasible_a_pct", "feasible_b_pct", "n"),
    "rq": ("n_feasible_50", "n_feasible_90", "largest_n_tried"),
    "fe": ("ours_bonf_feasible_pct", "det_ltt_feasible_pct"),
    "sv": ("violation_pct", "infeasible_pct", "calls_per_1k"),
    "mo": ("ours_bonf", "ours_pt"),
})


def kid(model_id: str) -> str:
    """Key id of a model id: '-' becomes '_'."""
    return str(model_id).replace("-", "_")


# ---------------------------------------------------------------- registry
# (pattern, meaning, unit, producer, required). Tokens <x> with a domain in DOMAINS are expanded for the required check
# and the skeleton; a pattern with any other token depends on the data and is never required.
R = []


def _r(pattern, meaning, unit, producer, required=True):
    R.append((pattern, meaning, unit, producer, required))


_r("settings/<sf>", "figure setting of the run: alpha, beta, delta, n_cal, detector, vlm, view", "as named", "report()")
DOMAINS["sf"] = ("alpha", "beta", "delta", "n_cal", "detector", "vlm", "view")
_r("design/deltas", "all delta levels evaluated", "list", "report()")
_r("design/main_delta", "delta of the main tables and figures", "probability", "report()")
_r("design/partitions", "number of reservoir partitions P", "count", "report() from meta.json design")
_r("design/draws_per_partition", "calibration draws per partition and n", "count", "report() from meta.json design")
_r("design/splits_per_n", "partitions x draws: splits per calibration size", "count", "report()")
_r("design/allowed_n/<ds>", "calibration sizes n allowed for the dataset", "units of the dataset", "report() from meta.json design")
_r("status/<status>", "'ok' when the files behind a block were found, else 'missing'", "text", "build_numbers()")
_r("datasets/<ds>/groups/<pk>/<sg>", "group and key counts over the pool (filtered / unfiltered)", "count",
   "datasets_numbers() from datasets/<ds>/summary.json groups.*")
_r("datasets/<ds>/dedup/<sd>", "near-duplicate removal counts and fractions; fraction_removed_filtered_pool = removed / pool after "
   "the leakage filter (summary dedup.fraction_removed), fraction_removed_unfiltered_pool = removed / pool_mapped in the "
   "de-duplication-only pipeline (summary dedup.fraction_removed_unfiltered)", "count or fraction in [0,1]",
   "datasets_numbers() from summary.json dedup.*")
_r("datasets/<ds>/leakage/<sl>", "detector-training leakage counts; fraction_leaking = n_leaking / pool_mapped", "count or fraction in [0,1]",
   "datasets_numbers() from summary.json leakage.*")
_r("datasets/<ds>/groups_in_pool", "groups in the final pool", "count", "datasets_numbers() from summary.json")
_r("per_dataset/<ds>/unit", "calibration unit of the dataset: frame (SH17, D-Fire) or group = clip (CCTV-Gun)", "text", "report() from meta.json")
_r("per_dataset/<ds>/unit_label", "plural noun for the 'per 1,000 units' keys of this dataset: frames or clips", "text", "report()")
_r("per_dataset/<ds>/<m>_<msfx>", "evaluation summary of method <m> at the figure setting (alpha, beta, delta, n); *_pct are percent "
   "of all splits (violation) or of splits without a setting (infeasible); violation_pool_pct = violation judged on the whole pool; "
   "violation_given_feasible_pct = violations among splits that returned a setting; calls_per_1k is per 1,000 units of the "
   "dataset (frames, or clips for CCTV-Gun); precision/recall/R_FA/R_miss are means over feasible splits; n_cal_mean = realised "
   "calibration size", "percent / calls per 1,000 units / proportion / units", "headline_numbers(), augment_numbers() from summary.csv")
_r("per_dataset/<ds>/recall_ceiling", "share of ground-truth objects matched by any pool candidate", "proportion", "recall_ceiling() from candidates meta.json")
_r("per_dataset/<ds>/call_reduction_vs_verify_all_pct", "1 - calls(ours_bonf)/calls(verify_all) over splits where both are feasible", "percent",
   "augment_numbers() from paired_cost.csv")
_r("per_dataset/<ds>/call_reduction_vs_verify_all_ci_lo_pct", "partition-bootstrap interval, lower", "percent", "augment_numbers()")
_r("per_dataset/<ds>/call_reduction_vs_verify_all_ci_hi_pct", "partition-bootstrap interval, upper", "percent", "augment_numbers()")
_r("per_dataset/<ds>/pool/<pf>", "pool size: frames, candidates, groups, unit, grid size", "count / text", "report() from meta.json")
_r("per_dataset/<ds>/paired/ours_bonf_vs_verify_all/<pp>", "paired cost comparison of Cascade + LTT against Verify all + LTT", "percent / calls per 1,000 units / count",
   "augment_numbers() from paired_cost.csv")
_r("per_dataset/<ds>/paired/<pair>/<pp>", "other paired comparisons (pair = <A>_vs_<B>)", "as above", "augment_numbers()", False)
_r("per_dataset/<ds>/delta_sensitivity/<delta>/<m4>/<ds_sfx>", "summary at delta 0.1 / 0.05 / 0.01", "percent / calls per 1,000 units",
   "augment_numbers() from summary.csv")
_r("per_dataset/<ds>/group_risk/<m4>/<gr>", "per-group realised risk: share of test groups over alpha / beta, 90th percentile", "percent / proportion",
   "augment_numbers() from summary.csv grp_*")
_r("per_dataset/<ds>/class_risk/<mclass>/class_<c>/<cr>", "class-wise realised risk (multi-class pools)", "proportion", "augment_numbers()", False)
DOMAINS["cr"] = ("R_FA", "R_miss")
_r("per_dataset/<ds>/feasibility/alpha_0.1_beta_0.2/<fe>", "share of splits with a valid setting at the main targets, largest allowed n", "percent",
   "augment_numbers() from feasibility.csv")
_r("per_dataset/<ds>/feasibility/<target>/<fe>", "same for the other targets of experiment.yaml; <target> = alpha_<a>_beta_<b>", "percent", "augment_numbers()", False)
_r("per_dataset/<ds>/feasible_pct/<target>_n<n>/<m2>", "feasible share per target and calibration size n (delta = main delta); m2 = ours_bonf, det_ltt", "percent",
   "feasible_pct_numbers() from feasibility.csv", False)
_r("per_dataset/<ds>/required_n/alpha_0.1_beta_0.2/<rq>", "smallest allowed n with a valid setting in 50% / 90% of splits at the main targets", "units",
   "augment_numbers() from required_n.csv")
_r("per_dataset/<ds>/required_n/<target>/<rq>", "same for the other targets", "units", "augment_numbers()", False)
_r("per_dataset/<ds>/diagnostics/<dg>", "verifier diagnostics of the main run: AUROC of s_j, p_j, s_j*p_j, p_j among s_j >= 0.3 (both spellings), no-answer share", "AUROC / proportion / count",
   "augment_numbers() from diagnostics.json")
_r("per_dataset/<ds>/effective_hypotheses/<n>/<eh>", "distinct alert sets / loss vectors per calibration size n", "count", "augment_numbers()", False)
DOMAINS["pair"] = ()
_r("overall/<ov>/<mm>", "range over datasets of the percent-valued keys (min, max); null when no dataset has a value", "percent", "headline_numbers()")
DOMAINS["ov"] = ("ours_bonf_violation_pct", "ours_pt_violation_pct", "det_f1_violation_pct", "det_empirical_violation_pct",
                 "cascade_empirical_violation_pct", "call_reduction_vs_verify_all_pct", "ours_bonf_infeasible_pct")
DOMAINS["mm"] = ("min", "max")
_r("overall/datasets", "datasets found", "list", "headline_numbers()")
_r("overall/call_reduction_min_pct", "alias of overall/call_reduction_vs_verify_all_pct/min", "percent", "headline_numbers()")
_r("overall/call_reduction_max_pct", "alias of overall/call_reduction_vs_verify_all_pct/max", "percent", "headline_numbers()")
_r("overall/<mo>_calls_per_1k/frame_units/<mm>", "range of calls per 1,000 FRAMES over the frame-unit datasets (SH17, D-Fire)", "calls per 1,000 frames",
   "overall_units()")
_r("overall/<mo>_calls_per_1k/clip_units/<mm>", "range of calls per 1,000 CLIPS over the clip-unit datasets (CCTV-Gun)", "calls per 1,000 clips", "overall_units()")
_r("prevalence/<ds>/<fr>/<m4>/<sv>", "rare-event sensitivity: share of event frames kept (1, 0.1, 0.01)", "percent / calls per 1,000 units", "augment_numbers() from prevalence/summary.csv")
_r("required_n_theory", "list of {alpha, empirical_risk, delta, hypotheses, required_n}", "list", "required_n_theory()")
_r("required_n_theory_map/alpha_<ta>_ratio_<tr>_delta_<td>_m_<tm>", "calibration size at which the Hoeffding-Bentkus p-value reaches delta/m for an empirical risk of ratio x alpha",
   "units", "required_n_theory_map()")
_r("ablation_max_violation_pct", "largest violation share in any row of the ablation table (table4_ablations)", "percent", "ablation_numbers()")
_r("ablation/dataset", "dataset of the ablation values below", "text", "ablation_numbers()")
_r("ablation/detector/<ab>", "change of ours_bonf calls per 1,000 frames against YOLO26-S over the other detectors (signed, min and max)", "calls per 1,000 frames", "ablation_numbers()")
DOMAINS["ab"] = ("min_diff", "max_diff")
_r("ablation/recall_ceiling/<det>", "recall ceiling of each detector on the ablation dataset", "proportion", "ablation_numbers()")
_r("ablation/seed/<sd2>", "ours_bonf over the training seeds of YOLO26-S: calls min, max, range; infeasible min, max", "calls per 1,000 frames / percent", "ablation_numbers()")
DOMAINS["sd2"] = ("calls_min", "calls_max", "calls_range", "infeasible_min", "infeasible_max")
_r("ablation/vlm/<av>", "ours_bonf calls per 1,000 frames for the four Qwen3-VL sizes; signed difference of Qwen3.5-4B and Gemma 4 E4B against Qwen3-VL-4B; largest absolute difference",
   "calls per 1,000 frames", "ablation_numbers()")
DOMAINS["av"] = ("2b_calls", "4b_calls", "8b_calls", "30b_calls", "qwen35_diff", "gemma4_diff", "max_diff")
_r("ablation/view/<aw>", "relative change of ours_bonf calls: crop -> crop+scene (frame_pct), crop+scene -> crop+scene+definition (definition_pct)", "percent", "ablation_numbers()")
DOMAINS["aw"] = ("frame_pct", "definition_pct")
_r("ablation/thresholds/<at>", "calls of ours_lo_only (tau_hi = infinity) and ours_hi_only (tau_lo = 0.05)", "calls per 1,000 frames", "ablation_numbers()")
DOMAINS["at"] = ("hi_inf_calls", "lo_005_calls")
_r("ablation/testing/<ae>", "share of splits with a valid setting: Pareto (ours_pt) and Bonferroni (ours_bonf)", "percent", "ablation_numbers()")
DOMAINS["ae"] = ("pareto_feasible_pct", "bonf_feasible_pct")
_r("ablation/by_setting/<setting>/<ds>/<m>/<sv>", "every ablation-table cell: <setting> = <block>__<setting id>", "percent / calls per 1,000 units", "ablation_numbers()", False)
_r("sensitivity/<tag>/status", "'ok' when results_<tag>/ was found, else 'missing' (values stay null, never zero)", "text", "sensitivity_numbers()")
_r("sensitivity/<tag>/folder", "folder read", "text", "sensitivity_numbers()")
_r("sensitivity/<tag>/max_violation_pct", "largest violation share of ours_bonf and ours_pt over the datasets of the folder", "percent", "sensitivity_numbers()")
_r("sensitivity/<tag>/max_infeasible_pct", "largest no-valid-setting share of ours_bonf over the datasets", "percent", "sensitivity_numbers()")
_r("sensitivity/<tag>/max_abs_calls_diff_vs_main", "largest |calls(ours_bonf, tag) - calls(ours_bonf, main)| over datasets", "calls per 1,000 units of each dataset", "sensitivity_numbers()")
_r("sensitivity/<tag>/<ds>/<m4>_<sv>", "summary of the sensitivity run at the figure setting", "percent / calls per 1,000 units", "sensitivity_numbers()")
_r("sensitivity/<tag>/<ds>/recall_ceiling", "recall ceiling recorded in the run's meta.json (matters for iou03)", "proportion", "sensitivity_numbers()")
_r("sensitivity/<tag>/<ds>/ours_bonf_calls_diff_vs_main", "calls(ours_bonf, tag) - calls(ours_bonf, main)", "calls per 1,000 units", "sensitivity_numbers()")
_r("sensitivity/<tag>/<ds>/ours_bonf_violation_diff_vs_main", "violation share (tag) - (main)", "percentage points", "sensitivity_numbers()")
_r("sensitivity/<tag>/<ds>/<sp>", "pool_frames, pool_units, frames_per_unit_mean, ours_bonf_n_cal_mean of the run", "count", "sensitivity_numbers()")
DOMAINS["sp"] = ("pool_frames", "pool_units", "frames_per_unit_mean", "ours_bonf_n_cal_mean")
_r("alt_unit/cctv_gun/frame/<m4>/<sv>", "frame-level analysis of the clip-level dataset (alt_unit_frame/summary.csv)", "percent / calls per 1,000 frames", "alt_unit_numbers()")
_r("design_effect/cctv_gun/<de>", "variance ratio clip level / frame level at equal frames (design_effect.json)", "ratio / count", "alt_unit_numbers()")
DOMAINS["de"] = ("design_effect_fa", "design_effect_miss", "frames_per_group_mean", "groups", "frames")
_r("shift/<scen>/<mshift>/<ss>", "legacy pooled shift block: dataset named exactly cctv_gun_shift only; empty if absent", "percent", "shift_numbers()", False)
_r("shift_by_dataset/<dataset>/<scen2>/<mshift>/<ss>", "every cctv_gun_shift* dataset; scen2 = source_to_source, source_to_target", "percent", "shift_numbers()", False)
_r("shift_by_dataset/<dataset>/<rc>/<mshift>/<k>/<ss>", "recalibration / one_video at k labelled target frames", "percent", "shift_numbers()", False)
_r("shift_by_rotation/<rot>/dataset", "dataset name of the rotation (cctv_gun_shift_loso_<rot>)", "text", "shift_by_rotation()")
_r("shift_by_rotation/<rot>/<scen>/<mshift>/<ss>", "held-out source <rot>: in-source and source-to-target scenarios; valid_pct = 100 - infeasible_pct", "percent", "shift_by_rotation()")
_r("shift_by_rotation/<rot>/recalibration/<mshift>/<k>/<ss>", "recalibration on k labelled frames of the held-out source: violation share and valid share at each k", "percent", "shift_by_rotation()")
_r("shift_by_rotation/<rot>/one_video/<mshift>/<kv>/<ss>", "per-video design (needs a video key: UCF only)", "percent", "shift_by_rotation()")
_r("latency/detector/<det>/<ld>", "detector benchmark: deployed backend, batch-1 latency, serving-batch ms per frame, GPU name", "ms", "latency_numbers() from bench/*/<det>__*.json")
_r("latency/vlm/<vlm>/<lv>", "VLM benchmark: batch-1 latency (CPU preparation included), ms per candidate at the serving batch (16) and at the scoring batch", "ms / calls per second", "latency_numbers() from bench/*/<det>__<vlm>__*.json")
_r("latency/gpu_ms/<ds>/<m>", "compute ms per frame at batch 1 = detector mean + calls per frame x VLM mean ms (CPU image preparation included); detector-only methods = detector mean; null if the method was never feasible",
   "ms per frame", "latency_numbers()")
_r("latency/gpu_ms_batched/<ds>/<m>", "same with the detector serving-batch ms per frame and the VLM ms per candidate at the serving batch (16)", "ms per frame", "latency_numbers()")
_r("latency/gpu_ms_scoring_batch/<ds>/<m>", "same with the VLM ms per candidate at the scoring batch size (64; 32 for 8B and 30B-A3B)", "ms per frame", "latency_numbers()")
_r("latency/e2e/<ds>/fps_<rate>/<es>", "end-to-end alert latency from the queue simulation (single server FIFO, Poisson arrivals at 1, 2, 5 frames per second, fixed band; not the calibrated band)", "ms", "latency_numbers() from bench/<ds>/e2e__*.json")
_r("latency/alert_latency_ms", "median alert latency of alerts that reach the VLM, SH17, 2 frames per second", "ms", "latency_numbers()")
_r("latency/alert_latency_p95_ms", "95th percentile of the same", "ms", "latency_numbers()")
_r("latency/alert_latency_rate_fps", "arrival rate behind the two keys above", "frames per second", "latency_numbers()")
_r("latency/alert_latency_dataset", "dataset behind the two keys above", "text", "latency_numbers()")
_r("bench_equiv/max_abs_score_diff", "largest |score difference| of matched candidates, PyTorch FP16 vs TensorRT, YOLO26-S on SH17", "score", "equiv_numbers() from diagnostics/equiv_sh17_yolo26s.json")
_r("bench_equiv/set_agreement_pct", "share of frames with an identical candidate set, same pair", "percent", "equiv_numbers()")
_r("bench_equiv/rfdetr_max_abs_score_diff", "largest |score difference| for RF-DETR (unoptimised vs optimised), max over rfdetr-s and rfdetr-m on SH17", "score", "equiv_numbers()")
_r("bench_equiv/rfdetr_set_agreement_pct", "smallest identical-set share over rfdetr-s and rfdetr-m on SH17", "percent", "equiv_numbers()")
_r("bench_equiv/by_run/<run>/<eq>", "all fields per equivalence run; <run> = <ds>__<det id>; noise_* = rerun of the reference backend", "score / percent", "equiv_numbers()", False)
_r("diagnostics/verifier/<ds>/<vlm>/<vs>", "AUROC of s_j, p_j, s_j*p_j and no-answer share per verifier, detector YOLO26-S, default view", "AUROC / proportion", "diagnostics_numbers()")
_r("diagnostics/paraphrase_candidates", "candidates scored per paraphrase (SH17)", "count", "diagnostics_numbers()")
_r("diagnostics/paraphrase_default_auroc", "AUROC of p_j with the frozen prompt on the paraphrase sample", "AUROC", "diagnostics_numbers()")
_r("diagnostics/paraphrase_max_abs_auroc_change", "largest |AUROC(paraphrase) - AUROC(default)| over the paraphrases", "AUROC", "diagnostics_numbers()")
_r("diagnostics/paraphrase_auroc_range/<mm>", "min and max AUROC over default and paraphrases", "AUROC", "diagnostics_numbers()")
_r("diagnostics/paraphrase/<pname>/<pq>", "per paraphrase: AUROC, change, agreement at 0.5, no-answer share, p differences", "AUROC / proportion", "diagnostics_numbers()", False)
_r("diagnostics/batch_candidates", "candidates scored in the batch check (per dataset, largest)", "count", "diagnostics_numbers()")
_r("diagnostics/batch_max_abs_diff", "largest |p_j(batch 1) - p_j(scoring batch)| over datasets", "probability", "diagnostics_numbers()")
_r("diagnostics/batch/<ds>/<bs>", "batch-consistency check per dataset", "probability / count", "diagnostics_numbers()")
_r("audit/<au>", "head-level audit counts and kappa statistics, exactly the keys rcc audit-score writes", "count / kappa", "audit_numbers() from datasets/sh17/audit_heads/audit_score.json")
DOMAINS["au"] = ("n_items", "n_judged_a", "n_judged_b", "n_judged_both", "kappa_a_vs_b", "kappa_vs_rule", "kappa_vs_rule_a", "kappa_vs_rule_b", "raw_agreement_a_vs_b")
_r("audit/<cls>/<ar>", "consensus agreement of the two annotators with the rule label (no_helmet, helmet): n, agree, rate, wilson95 = [lo, hi]", "count / proportion", "audit_numbers()")
DOMAINS["cls"] = ("no_helmet", "helmet")
DOMAINS["ar"] = ("n", "agree", "rate", "wilson95", "n_annotators_disagree")
_r("audit/<an>/<cls>/<aq>", "per annotator (annotator_a, annotator_b): agreement with the rule label", "count / proportion", "audit_numbers()")
DOMAINS["an"] = ("annotator_a", "annotator_b")
DOMAINS["aq"] = ("n", "agree", "rate", "wilson95", "n_unsure")
_r("audit/<an>/kappa_vs_rule", "per annotator: Cohen kappa against the rule label", "kappa", "audit_numbers()")
_r("timing/calibration_seconds", "largest mean wall-clock seconds to calibrate one set (ours_bonf, ours_pt) over datasets, one CPU core", "seconds", "timing_numbers() from results/<ds>/.../timing.json")
_r("timing/evaluation_minutes", "largest wall-clock minutes of one full rcc evaluate over datasets", "minutes", "timing_numbers()")
_r("timing/by_dataset/<ds>/<ts>", "timing.json fields per dataset: load, evaluation, total, calibration seconds per method, CPU", "seconds / minutes / text", "timing_numbers()")
_r("timing/shift_total_seconds/<dataset>", "wall-clock seconds of rcc shift per shift dataset", "seconds", "timing_numbers()", False)
_r("units/<ds>", "calibration unit of the dataset (frame or group); 'per 1,000 units' is per frame for frame and per clip for group", "text", "build_numbers()")

_r("design/allowed_n/largest_used", "largest calibration size allowed on any dataset", "units", "report()")
_r("per_dataset/<ds>/<ck>", "cost against the calibration size and against the uncalibrated cascade at the figure targets (delta = main delta): cost_vs_empirical_diff = calls(ours_bonf) - calls(cascade_empirical) at the figure n; ncal_calls_smallest / _largest = ours_bonf calls at the smallest / largest allowed n with a valid setting (ncal_n_* gives that n); pareto_vs_bonf_n250_pct, _n2000_pct, _nmax_pct = 100 x (1 - calls(ours_pt) / calls(ours_bonf)) at n = 250, 2000, largest (positive = Pareto needs fewer calls, negative = more)",
   "calls per 1,000 units / units / percent", "cost_numbers() from summary.csv")
DOMAINS["ck"] = ("cost_vs_empirical_diff", "ncal_calls_smallest", "ncal_calls_largest", "ncal_n_smallest", "ncal_n_largest",
                 "pareto_vs_bonf_n250_pct", "pareto_vs_bonf_n2000_pct", "pareto_vs_bonf_nmax_pct")
_r("shift_by_rotation/<rot>/recalibration_max_violation_pct", "largest violation share over the methods and k of the recalibration scenario", "percent", "shift_by_rotation()")
_r("qualitative/dataset", "dataset of the qualitative figure (the first of sh17, dfire, cctv_gun with a fig_qualitative.json)", "text", "qualitative_numbers()")
_r("qualitative/failure_groups", "number of groups the author sorted the failure rows into (distinct non-empty labels in fig_qualitative_failures.csv, column group); null until the file is labelled", "count", "qualitative_numbers()")
_r("qualitative/<ds>/<qq>", "selected setting and row sizes of the figure: tau_lo, tau_hi, tau_v, candidates per row, failure_groups", "score / count", "qualitative_numbers() from results/<ds>/.../figures/fig_qualitative.json")
DOMAINS["qq"] = ("tau_lo", "tau_hi", "tau_v", "n_rejected", "n_confirmed", "n_false_alerts", "n_dropped", "failure_groups")

_TOKEN = re.compile(r"<([a-z0-9_]+)>")
DOMAINS["pname"] = ()
DOMAINS["status"] = STATUS_BLOCKS


def pattern_tokens(pattern: str) -> list[str]:
    return _TOKEN.findall(pattern)


def is_expandable(pattern: str) -> bool:
    return all(t in DOMAINS and DOMAINS[t] for t in pattern_tokens(pattern))


def expand(pattern: str, domains: dict | None = None) -> list[str]:
    """All concrete '/' paths of a pattern (the cross product of its token domains)."""
    domains = DOMAINS if domains is None else domains
    paths = [pattern]
    for t in dict.fromkeys(pattern_tokens(pattern)):
        vals = domains[t]
        paths = [p.replace(f"<{t}>", str(v)) for p in paths for v in vals]
    return paths


# ---------------------------------------------------------------- generic helpers
_ABSENT = object()


def num(v):
    if v is None or isinstance(v, bool):
        return v
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def pct(v):
    v = num(v)
    return None if v is None else round(100.0 * v, 2)


def clean(o):
    """JSON-safe copy: NaN/inf -> None, numpy scalars/arrays -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(o) or math.isinf(o) else float(o)
    return o


def set_path(d: dict, parts: list[str], value, overwrite: bool = True) -> None:
    for p in parts[:-1]:
        nxt = d.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            d[p] = nxt
        d = nxt
    if overwrite or parts[-1] not in d:
        d[parts[-1]] = value


def get_path(d, parts: list[str]):
    for p in parts:
        if not isinstance(d, dict) or p not in d:
            return _ABSENT
        d = d[p]
    return d


def deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def skeleton() -> dict:
    """Every required key with the value null: a block without data stays visible."""
    out: dict = {}
    for pattern, _m, _u, _p, required in R:
        if required and is_expandable(pattern):
            for path in expand(pattern):
                set_path(out, path.split("/"), None, overwrite=False)
    return out


def resolve_dotted(d, key: str):
    """Resolve a key written with dots, where a key name may itself contain dots (0.05, auroc_p_within_s_ge_0.3)."""
    parts = key.split(".")

    def go(node, i):
        if i == len(parts):
            return node
        if not isinstance(node, dict):
            return _ABSENT
        for j in range(len(parts), i, -1):
            cand = ".".join(parts[i:j])
            if cand in node:
                r = go(node[cand], j)
                if r is not _ABSENT:
                    return r
        return _ABSENT
    return go(d, 0)


# ---------------------------------------------------------------- required-key block of docs/NUMBERS_KEYS.md
BLOCK_BEGIN, BLOCK_END = "<!-- REQUIRED-KEYS-BEGIN -->", "<!-- REQUIRED-KEYS-END -->"


def required_block() -> str:
    """The machine-readable block: domains used by the required patterns, then one 'required:' line per pattern."""
    pats = [p for p, _m, _u, _pr, req in R if req and is_expandable(p)]
    used = sorted({t for p in pats for t in pattern_tokens(p)})
    lines = [BLOCK_BEGIN, "# Paths use '/'. Tokens <x> expand over the @domain lists. A key is present when the path exists in", "# numbers.json, whether its value is a number or null.  rcc report exits 1 listing every absent path."]
    lines += [f"@domain {t} = " + ", ".join(str(v) for v in DOMAINS[t]) for t in used]
    lines += [f"required: {p}" for p in pats]
    lines.append(BLOCK_END)
    return "\n".join(lines)


def parse_required_block(text: str) -> list[str]:
    """Concrete required paths from the block of a NUMBERS_KEYS.md text."""
    if BLOCK_BEGIN not in text or BLOCK_END not in text:
        raise ValueError("no REQUIRED-KEYS block")
    body = text.split(BLOCK_BEGIN, 1)[1].split(BLOCK_END, 1)[0]
    domains: dict[str, list[str]] = {}
    pats: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("@domain "):
            name, vals = line[len("@domain "):].split("=", 1)
            domains[name.strip()] = [v.strip() for v in vals.split(",") if v.strip()]
        elif line.startswith("required:"):
            pats.append(line[len("required:"):].strip())
    out = []
    for p in pats:
        out += expand(p, domains)
    return out


def keys_doc_path() -> Path:
    return Path(__file__).resolve().parents[3] / "docs" / "NUMBERS_KEYS.md"


def missing_required(numbers: dict, doc: Path | None = None) -> list[str]:
    """Required paths (from the block of docs/NUMBERS_KEYS.md, else from the in-code registry) absent from numbers."""
    doc = Path(doc) if doc else keys_doc_path()
    if doc.exists():
        paths = parse_required_block(doc.read_text(encoding="utf-8"))
    else:
        LOG.warning("%s not found; checking the in-code registry instead.", doc)
        paths = parse_required_block(required_block())
    return [p for p in paths if get_path(numbers, p.split("/")) is _ABSENT]


# ---------------------------------------------------------------- small readers
def _read_json(p: Path):
    try:
        return load_json(p)
    except (OSError, json.JSONDecodeError):
        LOG.warning("Unreadable file %s", p)
        return None


def _cell(summ: pd.DataFrame, ds: str, det: str, vlm: str, view: str, method: str, alpha, beta, n_cal, delta=None):
    """One summary.csv row at the figure target and the requested (else largest) calibration size, or None."""
    if summ is None or summ.empty:
        return None
    d = summ[(summ.dataset == ds) & (summ.detector == det) & (summ.vlm == vlm) & (summ.view == view) & (summ.method == method)]
    d = d[np.isclose(d.alpha.astype(float), alpha)]
    d = d[d.beta.isna()] if beta is None else d[np.isclose(d.beta.astype(float).fillna(-1), beta)]
    if delta is not None and "delta" in d.columns:
        d = d[np.isclose(d.delta.astype(float), delta)]
    if d.empty:
        return None
    ns = sorted(int(n) for n in d.n_cal_target.dropna().unique())
    n = n_cal if n_cal in ns else ns[-1]
    d = d[d.n_cal_target == n]
    return d.iloc[0] if len(d) else None


# ---------------------------------------------------------------- datasets/<ds>/summary.json
def datasets_numbers(root: Path) -> tuple[dict, bool]:
    out: dict = {}
    found = False
    for ds in DATASETS:
        s = _read_json(root / "datasets" / ds / "summary.json")
        if not isinstance(s, dict):
            continue
        found = True
        e: dict = {"groups_in_pool": s.get("groups_in_pool"), "groups": {}, "dedup": {}, "leakage": {}}
        for pk in ("pool", "pool_unfiltered"):
            g = (s.get("groups") or {}).get(pk) or {}
            e["groups"][pk] = {k: g.get(k) for k in SUMMARY_GROUP}
        dd = s.get("dedup") or {}
        e["dedup"] = {k: dd.get(k) for k in ("pool_mapped", "removed", "removed_unfiltered", "pool_final", "pool_final_unfiltered")}
        e["dedup"]["fraction_removed_filtered_pool"] = dd.get("fraction_removed")
        e["dedup"]["fraction_removed_unfiltered_pool"] = dd.get("fraction_removed_unfiltered")
        lk = s.get("leakage") or {}
        e["leakage"] = {k: lk.get(k) for k in SUMMARY_LEAK}
        out[ds] = e
    return out, found


# ---------------------------------------------------------------- bench: detector and VLM latency
def _det_entry(b: dict, gpu=None) -> dict:
    return {"backend": b.get("backend"), "n": b.get("n"), "mean_ms": num(b.get("mean_ms")), "p50_ms": num(b.get("p50_ms")),
            "p95_ms": num(b.get("p95_ms")), "batch_size": b.get("batch_size"), "batch_ms_per_frame": num(b.get("batch_ms_per_frame")),
            "gpu": gpu or b.get("gpu")}


def _vlm_entry(b: dict, gpu=None) -> dict:
    """Normalised VLM latency. ms per candidate at a batch = 1000 / throughput when only the throughput was stored."""
    serving = b.get("serving") or {}
    proto = b.get("protocol") or {}
    sbs = proto.get("serving_batch")
    scb = b.get("batch_size") or proto.get("scoring_batch")
    s_serv = serving.get(str(sbs), {}) if sbs is not None else {}
    s_sc = serving.get(str(scb), {}) if scb is not None else {}
    thr_sc = num(s_sc.get("throughput_per_s", b.get("throughput_per_s")))
    sc_ms = num(s_sc.get("ms_per_candidate"))
    if sc_ms is None and thr_sc:
        sc_ms = 1000.0 / thr_sc
    return {"n": b.get("n"), "mean_ms": num(b.get("mean_ms")), "p50_ms": num(b.get("p50_ms")), "p95_ms": num(b.get("p95_ms")),
            "prep_mean_ms": num(b.get("prep_mean_ms")), "model_mean_ms": num(b.get("model_mean_ms")),
            "scoring_batch_size": scb, "scoring_batch_ms_per_candidate": sc_ms, "scoring_throughput_per_s": thr_sc,
            "serving_batch_size": sbs, "serving_batch_ms_per_candidate": num(s_serv.get("ms_per_candidate")),
            "serving_throughput_per_s": num(s_serv.get("throughput_per_s")), "gpu": gpu or b.get("gpu")}


def collect_bench(root: Path) -> dict:
    """{'det_by_ds': {ds: {det: entry}}, 'vlm_by_ds': {ds: {vlm: entry}}, 'det': {det: entry}, 'vlm': {vlm: entry}}.
    Pooled entries come from the first file in dataset order (SH17, D-Fire, CCTV-Gun); per-dataset VLM entries from by_dataset of any file that has them."""
    out = {"det_by_ds": {}, "vlm_by_ds": {}, "det": {}, "vlm": {}}
    files = sorted(glob.glob(str(root / "bench" / "*" / "*.json")),
                   key=lambda f: ((DATASETS.index(Path(f).parent.name) if Path(f).parent.name in DATASETS else len(DATASETS)), f))
    for f in files:    # pooled entries: SH17 first, then D-Fire, CCTV-Gun, others
        p = Path(f)
        name = p.stem.split("__")
        if len(name) != 3:
            continue
        det, vlm, _view = name
        b = _read_json(p)
        if not isinstance(b, dict):
            continue
        ds, gpu = p.parent.name, b.get("gpu")
        if isinstance(b.get("detector"), dict):
            e = _det_entry(b["detector"], gpu)
            out["det_by_ds"].setdefault(ds, {}).setdefault(det, e)
            out["det"].setdefault(det, e)
        if isinstance(b.get("vlm"), dict) and vlm != "none":
            out["vlm"].setdefault(vlm, _vlm_entry(b["vlm"], gpu))
            for ds2, per in (b["vlm"].get("by_dataset") or {}).items():
                proto = {"protocol": b["vlm"].get("protocol")}
                e = _vlm_entry({**per, **proto, "batch_size": b["vlm"].get("batch_size")}, gpu)
                out["vlm_by_ds"].setdefault(ds2, {}).setdefault(vlm, e)
    return out


def collect_e2e(root: Path, det: str, vlm: str, view: str) -> dict:
    out = {}
    for ds in DATASETS:
        b = _read_json(root / "bench" / ds / f"e2e__{det}__{vlm}__{view}.json")
        if not isinstance(b, dict):
            continue
        per_rate = {}
        for q in b.get("queue", []):
            v, dd = q.get("verified_alert", {}), q.get("direct_alert", {})
            per_rate[str(int(q["rate_fps"])) if float(q["rate_fps"]).is_integer() else str(q["rate_fps"])] = {
                "verified_mean_ms": num(v.get("mean_ms")), "verified_p50_ms": num(v.get("p50_ms")), "verified_p95_ms": num(v.get("p95_ms")),
                "direct_p50_ms": num(dd.get("p50_ms")), "direct_p95_ms": num(dd.get("p95_ms")),
                "detector_wait_mean_ms": num((q.get("detector_wait") or {}).get("mean_ms")),
                "vlm_wait_mean_ms": num((q.get("vlm_wait") or {}).get("mean_ms")),
                "vlm_utilisation": num(q.get("vlm_utilisation")), "stable": q.get("stable"),
                "share_frames_with_band": num(q.get("share_frames_with_band")), "frames_measured": b.get("frames_measured")}
        out[ds] = per_rate
    return out


def latency_numbers(root: Path, per_dataset: dict, det: str, vlm: str, view: str) -> tuple[dict, dict]:
    """latency block and the status flags (bench_detector, bench_vlm, bench_e2e)."""
    bench = collect_bench(root)
    e2e = collect_e2e(root, det, vlm, view)
    lat: dict = {"detector": {kid(d): e for d, e in bench["det"].items()},
                 "vlm": {kid(v): e for v, e in bench["vlm"].items()},
                 "gpu_ms": {}, "gpu_ms_batched": {}, "gpu_ms_scoring_batch": {}, "e2e": {}}
    for ds in DATASETS:
        d = (bench["det_by_ds"].get(ds) or {}).get(det) or bench["det"].get(det)
        v = (bench["vlm_by_ds"].get(ds) or {}).get(vlm) or bench["vlm"].get(vlm)
        for key in ("gpu_ms", "gpu_ms_batched", "gpu_ms_scoring_batch"):
            lat[key][ds] = {}
        for m in M16:
            pe = per_dataset.get(ds, {})
            calls, infeas = num(pe.get(f"{m}_calls_per_1k")), num(pe.get(f"{m}_infeasible_pct"))
            if infeas is not None and infeas >= 100.0:
                continue
            if d is None:
                continue
            if m in DET_ONLY:
                lat["gpu_ms"][ds][m] = d.get("mean_ms")
                lat["gpu_ms_batched"][ds][m] = d.get("batch_ms_per_frame")
                lat["gpu_ms_scoring_batch"][ds][m] = d.get("batch_ms_per_frame")
                continue
            if calls is None or v is None:
                continue
            c = calls / 1000.0
            add = lambda a, b: None if a is None or b is None else round(a + c * b, 4)  # noqa: E731
            lat["gpu_ms"][ds][m] = add(d.get("mean_ms"), v.get("mean_ms"))
            lat["gpu_ms_batched"][ds][m] = add(d.get("batch_ms_per_frame"), v.get("serving_batch_ms_per_candidate"))
            lat["gpu_ms_scoring_batch"][ds][m] = add(d.get("batch_ms_per_frame"), v.get("scoring_batch_ms_per_candidate"))
    lat["e2e"] = {ds: {f"fps_{r}": st for r, st in per.items()} for ds, per in e2e.items()}
    main = ((e2e.get(ALERT_DS) or {}).get(str(ALERT_RATE)) or {})
    lat["alert_latency_ms"] = main.get("verified_p50_ms")
    lat["alert_latency_p95_ms"] = main.get("verified_p95_ms")
    lat["alert_latency_rate_fps"] = ALERT_RATE
    lat["alert_latency_dataset"] = ALERT_DS
    status = {"bench_detector": "ok" if bench["det"] else "missing", "bench_vlm": "ok" if bench["vlm"] else "missing",
              "bench_e2e": "ok" if e2e else "missing"}
    return lat, status


# ---------------------------------------------------------------- backend equivalence, diagnostics, audit, timing
def equiv_numbers(root: Path) -> tuple[dict, bool]:
    runs: dict = {}
    for f in sorted(glob.glob(str(root / "diagnostics" / "equiv_*.json"))):
        r = _read_json(Path(f))
        if not isinstance(r, dict) or "reference_vs_alternative" not in r:
            continue
        a, n = r["reference_vs_alternative"], r.get("reference_vs_reference_rerun") or {}
        idn = num(a.get("frames_identical_set"))
        nid = num(n.get("frames_identical_set"))
        runs[f"{r['dataset']}__{kid(r['detector'])}"] = {
            "n_frames": r.get("n_frames"), "max_abs_score_diff": num(a.get("max_abs_score_diff")),
            "mean_abs_score_diff": num(a.get("mean_abs_score_diff")), "p99_abs_score_diff": num(a.get("p99_abs_score_diff")),
            "candidate_jaccard": num(a.get("candidate_jaccard")), "set_agreement_pct": None if idn is None else round(100 * idn, 2),
            "reference_backend": r.get("reference_backend"), "alternative_backend": r.get("alternative_backend"),
            "noise_max_abs_score_diff": num(n.get("max_abs_score_diff")),
            "noise_set_agreement_pct": None if nid is None else round(100 * nid, 2),
            "_det": r["detector"], "_ds": r["dataset"]}
    out: dict = {"by_run": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in runs.items()}}
    y = runs.get("sh17__yolo26s")
    out["max_abs_score_diff"] = y["max_abs_score_diff"] if y else None
    out["set_agreement_pct"] = y["set_agreement_pct"] if y else None
    rf = [v for v in runs.values() if v["_ds"] == "sh17" and str(v["_det"]).startswith("rfdetr")]
    md = [v["max_abs_score_diff"] for v in rf if v["max_abs_score_diff"] is not None]
    ag = [v["set_agreement_pct"] for v in rf if v["set_agreement_pct"] is not None]
    out["rfdetr_max_abs_score_diff"] = max(md) if md else None
    out["rfdetr_set_agreement_pct"] = min(ag) if ag else None
    return out, bool(runs)


def diagnostics_numbers(root: Path, diag: dict, det: str, vlm: str, view: str) -> tuple[dict, dict]:
    out: dict = {"verifier": {}, "paraphrase": {}, "batch": {}}
    for (ds, d, v, w), dg in sorted(diag.items()):
        if d != det or w != view or ds not in DATASETS:
            continue
        e = {k: num(dg.get(k)) for k in ("candidates", "auroc_s", "auroc_p", "auroc_fused", "no_answer_share")}
        e["auroc_p_within_s_ge_0p3"] = num(dg.get("auroc_p_within_s_ge_0.3"))
        out["verifier"].setdefault(ds, {})[kid(v)] = e
    ddir = root / "diagnostics"
    pf = ddir / f"paraphrase_sh17_{det}_{vlm}_{view}.json"
    if not pf.exists():
        alt = sorted(glob.glob(str(ddir / "paraphrase_sh17_*.json")))
        pf = Path(alt[0]) if alt else pf
    pr = _read_json(pf) if pf.exists() else None
    if isinstance(pr, dict) and "default" in pr:
        base = num(pr["default"].get("auroc_vlm_p"))
        out["paraphrase_candidates"] = pr.get("n")
        out["paraphrase_default_auroc"] = base
        ch = [abs(num(v.get("auroc_change_vs_default"))) for v in pr.get("paraphrases", {}).values()
              if num(v.get("auroc_change_vs_default")) is not None]
        aus = [x for x in [base] + [num(v.get("auroc_vlm_p")) for v in pr.get("paraphrases", {}).values()] if x is not None]
        out["paraphrase_max_abs_auroc_change"] = max(ch) if ch else None
        out["paraphrase_auroc_range"] = {"min": min(aus) if aus else None, "max": max(aus) if aus else None}
        for name, v in pr.get("paraphrases", {}).items():
            out["paraphrase"][kid(name)] = {k: num(x) for k, x in v.items()}
    else:
        out.update({"paraphrase_candidates": None, "paraphrase_default_auroc": None, "paraphrase_max_abs_auroc_change": None,
                    "paraphrase_auroc_range": {"min": None, "max": None}})
    diffs, ns = [], []
    for ds in DATASETS:
        bf = ddir / f"batch_check_{ds}_{det}_{vlm}_{view}.json"
        b = _read_json(bf) if bf.exists() else None
        if not isinstance(b, dict):
            continue
        out["batch"][ds] = {k: num(b.get(k)) for k in BATCH_STATS}
        for k, store in (("max_abs_diff_p", diffs), ("n", ns)):
            if num(b.get(k)) is not None:
                store.append(num(b.get(k)))
    out["batch_max_abs_diff"] = max(diffs) if diffs else None
    out["batch_candidates"] = max(ns) if ns else None
    return out, {"paraphrase": "ok" if out["paraphrase_candidates"] is not None else "missing",
                 "batch_check": "ok" if out["batch"] else "missing"}


def audit_numbers(root: Path) -> tuple[dict, bool]:
    """audit block = the contents of audit_score.json (the keys rcc audit-score writes), NaN as null."""
    p = root / "datasets" / "sh17" / "audit_heads" / "audit_score.json"
    a = _read_json(p) if p.exists() else None
    if not isinstance(a, dict):
        return {}, False
    return clean(a), True


def timing_numbers(root: Path, results: str, det: str, vlm: str, view: str) -> tuple[dict, bool]:
    by: dict = {}
    secs, mins = [], []
    for ds in DATASETS:
        t = _read_json(root / results / ds / det / vlm / view / "timing.json") if (root / results / ds / det / vlm / view / "timing.json").exists() else None
        if not isinstance(t, dict):
            continue
        cal = t.get("calibration") or {}
        e = {k: t.get(k) for k in ("load_tables_seconds", "evaluation_seconds", "evaluation_minutes", "total_seconds",
                                     "n_splits_per_n", "cpu_model", "cpu_count")}
        e["calibration_n_units"], e["calibration_reps"] = cal.get("n_units"), cal.get("reps")
        for m in ("ours_bonf", "ours_pt"):
            e[f"calibration_seconds_{m}"] = num((cal.get(m) or {}).get("seconds_mean"))
            if e[f"calibration_seconds_{m}"] is not None:
                secs.append(e[f"calibration_seconds_{m}"])
        if num(t.get("evaluation_minutes")) is not None:
            mins.append(num(t["evaluation_minutes"]))
        by[ds] = e
    shift = {}
    for f in sorted(glob.glob(str(root / results / "*" / det / vlm / view / "shift" / "timing.json"))):
        t = _read_json(Path(f))
        if isinstance(t, dict) and num(t.get("total_seconds")) is not None:
            shift[t.get("dataset") or Path(f).parents[3].name] = num(t["total_seconds"])
    return {"calibration_seconds": max(secs) if secs else None, "evaluation_minutes": max(mins) if mins else None,
            "by_dataset": by, "shift_total_seconds": shift}, bool(by)


# ---------------------------------------------------------------- sensitivity folders, alt unit, design effect
def sensitivity_numbers(root: Path, summ_by_tag: dict, main_per_dataset: dict, det, vlm, view, alpha, beta, n_cal, delta) -> tuple[dict, dict]:
    out: dict = {}
    status: dict = {}
    for tag in SENS_TAGS:
        folder = root / f"results_{tag}"
        s = summ_by_tag.get(tag)
        e: dict = {"status": "ok" if folder.exists() and s is not None and not s.empty else "missing", "folder": f"results_{tag}"}
        status[f"sensitivity_{tag}"] = e["status"]
        viol, inf, cd = [], [], []
        if e["status"] == "ok":
            for ds in DATASETS:
                row = {}
                for m in M4:
                    c = _cell(s, ds, det, vlm, view, m, alpha, beta, n_cal, delta)
                    row[f"{m}_violation_pct"] = None if c is None else pct(c.violation_rate)
                    row[f"{m}_infeasible_pct"] = None if c is None else pct(c.infeasible_rate)
                    row[f"{m}_calls_per_1k"] = None if c is None else num(c.calls_per_1k_mean)
                    if m in ("ours_bonf", "ours_pt") and row[f"{m}_violation_pct"] is not None:
                        viol.append(row[f"{m}_violation_pct"])
                    if m == "ours_bonf" and row[f"{m}_infeasible_pct"] is not None:
                        inf.append(row[f"{m}_infeasible_pct"])
                cb = _cell(s, ds, det, vlm, view, "ours_bonf", alpha, beta, n_cal, delta)
                row["ours_bonf_n_cal_mean"] = None if cb is None or "n_cal_mean" not in cb else num(cb.n_cal_mean)
                meta = root / f"results_{tag}" / ds / det / vlm / view / "meta.json"
                mj = _read_json(meta) if meta.exists() else None
                mj = mj if isinstance(mj, dict) else {}
                row["recall_ceiling"] = num(mj.get("recall_ceiling"))
                row["pool_frames"], row["pool_units"] = mj.get("frames"), mj.get("groups")
                row["frames_per_unit_mean"] = (num(mj["frames"]) / num(mj["groups"])) if num(mj.get("frames")) and num(mj.get("groups")) else None
                mc = main_per_dataset.get(ds, {})
                mb, mv = num(mc.get("ours_bonf_calls_per_1k")), num(mc.get("ours_bonf_violation_pct"))
                row["ours_bonf_calls_diff_vs_main"] = None if mb is None or row["ours_bonf_calls_per_1k"] is None else round(row["ours_bonf_calls_per_1k"] - mb, 4)
                row["ours_bonf_violation_diff_vs_main"] = None if mv is None or row["ours_bonf_violation_pct"] is None else round(row["ours_bonf_violation_pct"] - mv, 4)
                if row["ours_bonf_calls_diff_vs_main"] is not None:
                    cd.append(abs(row["ours_bonf_calls_diff_vs_main"]))
                e[ds] = row
        e["max_violation_pct"] = max(viol) if viol else None
        e["max_infeasible_pct"] = max(inf) if inf else None
        e["max_abs_calls_diff_vs_main"] = max(cd) if cd else None
        out[tag] = e
    return out, status


def alt_unit_numbers(root: Path, results: str, det, vlm, view, alpha, beta, n_cal, delta) -> tuple[dict, dict, dict]:
    base = root / results / "cctv_gun" / det / vlm / view
    alt, de = {}, {}
    sp = base / "alt_unit_frame" / "summary.csv"
    if sp.exists():
        try:
            s = pd.read_csv(sp)
            s["dataset"], s["detector"], s["vlm"], s["view"] = "cctv_gun", det, vlm, view
            alt = {"frame": {}}
            for m in M4:
                c = _cell(s, "cctv_gun", det, vlm, view, m, alpha, beta, n_cal, delta)
                if c is not None:
                    alt["frame"][m] = {"violation_pct": pct(c.violation_rate), "infeasible_pct": pct(c.infeasible_rate),
                                       "calls_per_1k": num(c.calls_per_1k_mean)}
        except (OSError, pd.errors.EmptyDataError):
            pass
    dj = base / "design_effect.json"
    if dj.exists():
        d = _read_json(dj)
        if isinstance(d, dict):
            de = {k: num(d.get(k)) for k in ("design_effect_fa", "design_effect_miss", "frames_per_group_mean", "groups", "frames")}
    return alt, de, {"alt_unit": "ok" if alt else "missing", "design_effect": "ok" if de else "missing"}


def overall_units(per_dataset: dict) -> dict:
    """Ranges of calls per 1,000 units, never mixing units: frame-unit datasets and clip-unit datasets apart."""
    out = {}
    for m in ("ours_bonf", "ours_pt"):
        e = {}
        for label, dss in (("frame_units", [d for d in per_dataset if (per_dataset[d].get("unit") or "frame") == "frame"]),
                           ("clip_units", [d for d in per_dataset if per_dataset[d].get("unit") == "group"])):
            v = [num(per_dataset[d].get(f"{m}_calls_per_1k")) for d in dss]
            v = [x for x in v if x is not None]
            e[label] = {"min": min(v) if v else None, "max": max(v) if v else None}
        out[f"{m}_calls_per_1k"] = e
    return out


def required_n_theory_map(theory: pd.DataFrame) -> dict:
    out = {}
    for r in theory.to_dict("records"):
        ratio = r["empirical_risk"] / r["alpha"]
        key = f"alpha_{r['alpha']:g}_ratio_{ratio:g}_delta_{r['delta']:g}_m_{int(r['hypotheses'])}"
        v = r["required_n"]
        out[key] = None if v is None or (isinstance(v, float) and math.isnan(v)) else (int(v) if float(v).is_integer() else float(v))
    return out


def target_key(a: float, b: float) -> str:
    return f"alpha_{a:g}_beta_{b:g}"


def feasible_pct_numbers(feas: pd.DataFrame, det, vlm, view, delta) -> dict:
    """per dataset: feasible share per (alpha, beta, n) from feasibility.csv, for ours_bonf and det_ltt."""
    out: dict = {}
    if feas is None or feas.empty:
        return out
    f = feas[(feas.detector == det) & (feas.vlm == vlm) & (feas.view == view)]
    if "delta" in f.columns:
        f = f[np.isclose(f.delta.astype(float), delta)]
    for r in f.itertuples():
        if r.method not in ("ours_bonf", "det_ltt") or pd.isna(r.beta):
            continue
        out.setdefault(r.dataset, {}).setdefault(f"{target_key(float(r.alpha), float(r.beta))}_n{int(r.n_cal_target)}", {})[r.method] = pct(r.feasible_rate)
    return out



def cost_numbers(summ: pd.DataFrame, det, vlm, view, alpha, beta, n_cal, allowed_n_largest=None) -> dict:
    """Cost against calibration size and against the uncalibrated cascade, per dataset (summ already at the main delta)."""
    out = {}
    for ds in DATASETS:
        sub = summ[(summ.dataset == ds) & (summ.detector == det) & (summ.vlm == vlm) & (summ.view == view)] if summ is not None and not summ.empty else None
        e = {k: None for k in DOMAINS["ck"]}
        if sub is not None and not sub.empty:
            sub = sub[np.isclose(sub.alpha.astype(float), alpha)]
            sub = sub[sub.beta.isna()] if beta is None else sub[np.isclose(sub.beta.astype(float).fillna(-1), beta)]

            def by_n(m):
                d = sub[sub.method == m]
                return {int(r.n_cal_target): num(r.calls_per_1k_mean) for r in d.itertuples()}
            bonf, pt, emp = by_n("ours_bonf"), by_n("ours_pt"), by_n("cascade_empirical")
            ns = sorted(n for n, c in bonf.items() if c is not None)
            if ns:
                e["ncal_n_smallest"], e["ncal_n_largest"] = ns[0], ns[-1]
                e["ncal_calls_smallest"], e["ncal_calls_largest"] = bonf[ns[0]], bonf[ns[-1]]
            nf = n_cal if n_cal in bonf else (max(bonf) if bonf else None)
            if nf is not None and bonf.get(nf) is not None and emp.get(nf) is not None:
                e["cost_vs_empirical_diff"] = round(bonf[nf] - emp[nf], 4)

            def red(n):
                a, b = pt.get(n), bonf.get(n)
                return None if a is None or b in (None, 0) else round(100.0 * (1.0 - a / b), 2)
            e["pareto_vs_bonf_n250_pct"], e["pareto_vs_bonf_n2000_pct"] = red(250), red(2000)
            both = sorted(n for n in bonf if bonf.get(n) is not None and pt.get(n) is not None)
            e["pareto_vs_bonf_nmax_pct"] = red(both[-1]) if both else None
        out[ds] = e
    return out


def qualitative_numbers(root: Path, results: str, det, vlm, view) -> tuple[dict, bool]:
    out: dict = {}
    first = None
    for ds in DATASETS:
        f = root / results / ds / det / vlm / view / "figures" / "fig_qualitative.json"
        q = _read_json(f) if f.exists() else None
        if not isinstance(q, dict):
            continue
        out[ds] = {k: q.get(k) for k in DOMAINS["qq"]}
        first = first or ds
    out["dataset"] = first
    out["failure_groups"] = out[first]["failure_groups"] if first else None
    return out, first is not None


# ---------------------------------------------------------------- ablation values (Table XIII and the text)
ABLATION_DS = "sh17"
SEEDS = ("yolo26s", "yolo26s-seed1", "yolo26s-seed2")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def ablation_numbers(rows: list[dict], recall_fn, det: str, vlm: str, view: str) -> dict:
    """Values of the ablation table. `rows` are the table4_ablations rows with their raw summary row (_raw) and the
    identifiers _block, _setting, _ds, _det, _vlm, _view, _method."""
    def raw(block, d, v, w, m, ds=ABLATION_DS):
        for r in rows:
            if (r["_block"], r["_ds"], r["_det"], r["_vlm"], r["_view"], r["_method"]) == (block, ds, d, v, w, m):
                return r["_raw"]
        return None

    def calls(*a, **k):
        r = raw(*a, **k)
        return None if r is None else num(r.get("calls_per_1k_mean"))

    def infeas(*a, **k):
        r = raw(*a, **k)
        return None if r is None else pct(r.get("infeasible_rate"))

    out: dict = {"dataset": ABLATION_DS, "by_setting": {}}
    viol = [pct(r["_raw"].get("violation_rate")) for r in rows]
    viol = [x for x in viol if x is not None]
    for r in rows:
        e = out["by_setting"].setdefault(f"{slug(r['_block'])}__{slug(r['_setting'])}", {}).setdefault(r["_ds"], {})
        e[r["_method"]] = {"violation_pct": pct(r["_raw"].get("violation_rate")), "infeasible_pct": pct(r["_raw"].get("infeasible_rate")),
                           "calls_per_1k": num(r["_raw"].get("calls_per_1k_mean"))}
    base = calls("Detector", det, vlm, view, "ours_bonf")
    diffs = [calls("Detector", d, vlm, view, "ours_bonf") for d in DETECTORS if d != det]
    diffs = [None if x is None or base is None else round(x - base, 4) for x in diffs]
    diffs = [x for x in diffs if x is not None]
    out["detector"] = {"min_diff": min(diffs) if diffs else None, "max_diff": max(diffs) if diffs else None}
    out["recall_ceiling"] = {kid(d): recall_fn(ABLATION_DS, d) for d in DETECTORS}
    sc = [calls("Detector training seed", d, vlm, view, "ours_bonf") for d in SEEDS]
    si = [infeas("Detector training seed", d, vlm, view, "ours_bonf") for d in SEEDS]
    sc, si = [x for x in sc if x is not None], [x for x in si if x is not None]
    out["seed"] = {"calls_min": min(sc) if sc else None, "calls_max": max(sc) if sc else None,
                   "calls_range": round(max(sc) - min(sc), 4) if sc else None,
                   "infeasible_min": min(si) if si else None, "infeasible_max": max(si) if si else None}
    v = {s: calls("VLM size", det, s, view, "ours_bonf") for s in ("qwen3vl-2b", "qwen3vl-4b", "qwen3vl-8b", "qwen3vl-30b-a3b")}
    ref = v["qwen3vl-4b"]
    fam = {s: calls("VLM family", det, s, view, "ours_bonf") for s in ("qwen35-4b", "gemma4-e4b")}
    others = [x for x in list(v.values()) + list(fam.values()) if x is not None]
    dif = lambda x: None if x is None or ref is None else round(x - ref, 4)  # noqa: E731
    out["vlm"] = {"2b_calls": v["qwen3vl-2b"], "4b_calls": ref, "8b_calls": v["qwen3vl-8b"], "30b_calls": v["qwen3vl-30b-a3b"],
                  "qwen35_diff": dif(fam["qwen35-4b"]), "gemma4_diff": dif(fam["gemma4-e4b"]),
                  "max_diff": max(abs(x - ref) for x in others) if ref is not None and others else None}
    vc = {w: calls("VLM input", det, vlm, w, "ours_bonf") for w in ("crop", "crop_scene", "crop_scene_def")}
    rel = lambda a, b: None if a is None or b is None or b == 0 else round(100.0 * (a / b - 1.0), 2)  # noqa: E731
    out["view"] = {"frame_pct": rel(vc["crop_scene"], vc["crop"]), "definition_pct": rel(vc["crop_scene_def"], vc["crop_scene"])}
    out["thresholds"] = {"hi_inf_calls": calls("Thresholds", det, vlm, view, "ours_lo_only"),
                         "lo_005_calls": calls("Thresholds", det, vlm, view, "ours_hi_only")}
    ip, ib = infeas("Testing procedure", det, vlm, view, "ours_pt"), infeas("Testing procedure", det, vlm, view, "ours_bonf")
    out["testing"] = {"pareto_feasible_pct": None if ip is None else round(100 - ip, 2),
                      "bonf_feasible_pct": None if ib is None else round(100 - ib, 2)}
    return {"ablation_max_violation_pct": max(viol) if viol else None, "ablation": out}


# ---------------------------------------------------------------- shift by rotation
def shift_by_rotation(shift_by_dataset: dict) -> dict:
    """Re-key shift_by_dataset.cctv_gun_shift_loso_<rot> as shift_by_rotation.<rot> (usrt, ucf)."""
    out = {}
    for ds, blk in shift_by_dataset.items():
        m = re.match(r"cctv_gun_shift_loso_(.+)$", ds)
        if m:
            out[m.group(1)] = {"dataset": ds, **blk}
    for rot in ROTATIONS:
        out.setdefault(rot, {"dataset": f"cctv_gun_shift_loso_{rot}"})
        v = [k["violation_pct"] for m in (out[rot].get("recalibration") or {}).values() for k in m.values()
             if k.get("violation_pct") is not None]
        out[rot]["recalibration_max_violation_pct"] = max(v) if v else None
    return out


# ---------------------------------------------------------------- assembly
def build_numbers(numbers: dict, *, root: Path, results: str, exp: dict, det: str, vlm: str, view: str, alpha, beta, n_cal,
                     delta, diag: dict, summ_by_tag: dict, abl_rows: list[dict], feas: pd.DataFrame, theory: pd.DataFrame,
                     recall_fn, shift_by_dataset: dict, shift_exact: dict, summ: pd.DataFrame | None = None) -> dict:
    """Add every v1 block to `numbers` and return the merged result (skeleton + data). Missing inputs leave null."""
    per = numbers.setdefault("per_dataset", {})
    status: dict = {}
    unit_by = exp.get("unit_by_dataset", {})
    for ds in DATASETS:
        e = per.setdefault(ds, {})
        u = (e.get("pool") or {}).get("unit") or unit_by.get(ds, exp.get("unit", "frame"))
        e["unit"], e["unit_label"] = u, ("clips" if u == "group" else "frames")
        numbers.setdefault("units", {})[ds] = u
    for ds, blk in feasible_pct_numbers(feas, det, vlm, view, delta).items():
        per.setdefault(ds, {})["feasible_pct"] = blk
    for ds, e in cost_numbers(summ, det, vlm, view, alpha, beta, n_cal).items():
        per.setdefault(ds, {}).update(e)
    an = [max(v) for v in (numbers.get("design", {}).get("allowed_n") or {}).values() if v]
    if isinstance(numbers.get("design"), dict):
        numbers["design"].setdefault("allowed_n", {})["largest_used"] = max(an) if an else None
    ql, ok = qualitative_numbers(root, results, det, vlm, view)
    numbers["qualitative"] = ql
    status["qualitative"] = "ok" if ok else "missing"
    ds_num, found = datasets_numbers(root)
    numbers["datasets"] = ds_num
    status["datasets_summary"] = "ok" if found else "missing"
    lat, st = latency_numbers(root, per, det, vlm, view)
    numbers["latency"] = lat
    status.update(st)
    eq, ok = equiv_numbers(root)
    numbers["bench_equiv"] = eq
    status["bench_equiv"] = "ok" if ok else "missing"
    dg, st = diagnostics_numbers(root, diag, det, vlm, view)
    numbers["diagnostics"] = dg
    status.update(st)
    au, ok = audit_numbers(root)
    numbers["audit"] = au
    status["audit"] = "ok" if ok else "missing"
    tm, ok = timing_numbers(root, results, det, vlm, view)
    numbers["timing"] = tm
    status["timing"] = "ok" if ok else "missing"
    sens, st = sensitivity_numbers(root, summ_by_tag, per, det, vlm, view, alpha, beta, n_cal, delta)
    numbers["sensitivity"] = sens
    status.update(st)
    alt, de, st = alt_unit_numbers(root, results, det, vlm, view, alpha, beta, n_cal, delta)
    numbers["alt_unit"] = {"cctv_gun": alt}
    numbers["design_effect"] = {"cctv_gun": de}
    status.update(st)
    numbers.update(ablation_numbers(abl_rows, recall_fn, det, vlm, view))
    numbers.setdefault("overall", {}).update(overall_units(per))
    ov = numbers["overall"]
    cr = ov.get("call_reduction_vs_verify_all_pct") or {}
    ov["call_reduction_min_pct"], ov["call_reduction_max_pct"] = cr.get("min"), cr.get("max")
    numbers["required_n_theory_map"] = required_n_theory_map(theory)
    numbers["shift"] = shift_exact
    numbers["shift_by_dataset"] = shift_by_dataset
    numbers["shift_by_rotation"] = shift_by_rotation(shift_by_dataset)
    status["shift"] = "ok" if shift_by_dataset else "missing"
    numbers["status"] = status
    return deep_update(skeleton(), clean(numbers))


# ---------------------------------------------------------------- docs/NUMBERS_KEYS.md
def _md(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_keys_doc() -> str:
    L = ["# numbers.json keys", "",
         "Generated by `python3 -m rccascade.eval.report_numbers --write-docs` from the registry in `src/rccascade/eval/report_numbers.py`; "
         "edit the registry, not this file. `rcc report` writes `numbers.json` next to the tables and "
         "exits with status 1, printing the missing paths, when a key marked required below is absent.", "",
         "## Conventions", "",
         "1. Every key is ASCII. Greek letters are spelled out (alpha, beta, delta). A model id becomes a key id by replacing `-` with `_` "
         "(`rfdetr-s` is `rfdetr_s`, `qwen3vl-4b` is `qwen3vl_4b`, `gemma4-e4b` is `gemma4_e4b`).",
         "2. Keys are written with dots below. Some key names contain dots themselves (delta `0.05`, fraction `0.1`, "
         "`auroc_p_within_s_ge_0.3`); the machine-readable block at the end therefore uses `/`.",
         "3. A required key is always present. When its input files do not exist, or the method never returned a setting, the value is `null`; "
         "it is never silently absent and never 0 for missing data. `status.<block>` says `ok` or `missing` for each input block.",
         "4. Percentages are 0 to 100 (`*_pct`); proportions are 0 to 1. `calls_per_1k` is VLM calls per 1,000 units of the dataset, "
         "and the unit differs: a frame for SH17 and D-Fire, a clip for CCTV-Gun (`per_dataset.<ds>.unit`, `unit_label`, `units.<ds>`). "
         "Ranges over datasets of calls therefore exist only per unit type (`overall.<m>_calls_per_1k.frame_units` and `.clip_units`).",
         "5. `violation_pct` is the share of all splits whose selected setting breaks a target on the whole test reservoir; "
         "`violation_given_feasible_pct` is the share among splits that returned a setting; `violation_pool_pct` is the violation judged on the pool.",
         "6. Shift results exist per held-out source (`shift_by_rotation.usrt|ucf`), never pooled. Every recalibration and per-video entry "
         "gives `violation_pct` and `valid_pct` (= 100 - `infeasible_pct`) at each k; there is no minimal-k statistic.",
         "7. Compute time (`latency.gpu_ms.*`) is the measured detector time plus VLM calls per frame times the measured VLM time; the VLM time includes "
         "the CPU image preparation (crop, outline, JPEG, base64). The end-to-end alert latency is a queue simulation from measured per-frame times, "
         "with a fixed illustrative band; it is not the band of a calibrated setting.", "",
         "## Token domains", "", "| Token | Values |", "| --- | --- |"]
    for t, vals in DOMAINS.items():
        if vals and any(f"<{t}>" in p for p, *_ in R):
            L.append(f"| `<{t}>` | " + _md(", ".join(str(v) for v in vals)) + " |")
    L += ["", "Tokens not listed (`<n>`, `<k>` in a free position, `<target>`, `<setting>`, `<pair>`, `<dataset>`, `<run>`, `<pname>`, `<pq>`, `<scen2>`, `<rc>`, `<c>`) "
          "depend on the data (calibration sizes, targets, dataset names); keys with such a token are never required. "
          "`<target>` is `alpha_<a>_beta_<b>`; `<n>` is a calibration size.", "",
          "## Keys", "", "| Key | Meaning | Unit | Producer | Required |", "| --- | --- | --- | --- | --- |"]
    for pat, meaning, unit, prod, req in R:
        L.append(f"| `{pat.replace('/', '.')}` | {_md(meaning)} | {_md(unit)} | `{_md(prod)}` | "
                 f"{'yes' if (req and is_expandable(pat)) else 'no'} |")
    L += ["", f"{len(R)} key patterns; {sum(1 for p, _m, _u, _pr, rq in R if rq and is_expandable(p))} required patterns expanding to "
          f"{len(parse_required_block(required_block()))} required paths.", "",
          "## Machine-readable list of required keys", "",
          "Parsed by `rcc report` (`report_numbers.missing_required`). Do not edit by hand; regenerate with the command at the top.", "",
          required_block(), ""]
    return "\n".join(L)


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Regenerate docs/NUMBERS_KEYS.md")
    ap.add_argument("--write-docs", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[3]
    doc = render_keys_doc()
    if a.write_docs:
        (repo / "docs" / "NUMBERS_KEYS.md").write_text(doc, encoding="utf-8")
        print("wrote", repo / "docs" / "NUMBERS_KEYS.md")
    else:
        print(doc)


if __name__ == "__main__":
    main()
