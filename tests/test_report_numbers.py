"""`rcc report` v1: every numbers.json key, the required-key check, the latency and GPU-time tables (docs/NUMBERS_KEYS.md)."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from rccascade.cli import main
from rccascade.eval import report_numbers as v1
from test_report import EXP
from test_report_numbers_fixtures import DET, VLM, VIEW, build_world, write_audit

REPO = Path(__file__).resolve().parents[1]


def _run(tmp_path, monkeypatch, full=True):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    build_world(full)
    exp_path = tmp_path / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(EXP))
    out = tmp_path / "report"
    main(["report", "--experiment", str(exp_path), "--out", str(out)])
    return out, json.loads((out / "numbers.json").read_text(), parse_constant=lambda c: pytest.fail(f"non-finite {c} in numbers.json"))


def _walk(d, prefix=""):
    for k, v in d.items():
        yield prefix + k, v
        if isinstance(v, dict):
            yield from _walk(v, prefix + k + "/")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("v1")
    try:
        yield _run(tmp, mp, True)
    finally:
        mp.undo()


def test_demo_report_has_every_required_key_and_ascii_keys(tmp_path, monkeypatch):
    """The synthetic demo (no GPU outputs at all): exit 0, every required key present (null where there is no input), ASCII keys."""
    out, nums = _run(tmp_path, monkeypatch, full=False)
    assert v1.missing_required(nums) == []
    assert all(k.isascii() for k, _ in _walk(nums))
    assert nums["status"]["bench_e2e"] == "missing" and nums["status"]["audit"] == "missing"
    # empty blocks keep their keys with null values
    assert nums["audit"]["no_helmet"]["rate"] is None and nums["audit"]["kappa_a_vs_b"] is None
    assert nums["latency"]["gpu_ms"]["cctv_gun"]["ours_bonf"] is None     # no CCTV-Gun results in the demo
    assert nums["latency"]["detector"]["yolo26s"]["mean_ms"] == 2.5          # present in test_report's fake bench
    assert nums["per_dataset"]["cctv_gun"]["ours_bonf_violation_pct"] is None  # no CCTV-Gun results in the demo
    for tag in v1.SENS_TAGS:
        assert nums["sensitivity"][tag]["status"] == "missing"
        assert nums["sensitivity"][tag]["max_violation_pct"] is None
    md = (out / "table_sensitivity.md").read_text()
    assert "missing" in md and "| 0.0 " not in md
    for name in ("table17_gpu_time", "table5_latency", "table_diagnostics_checks", "table_sensitivity"):
        assert (out / f"{name}.md").exists() and (out / f"{name}.tex").exists()


def test_report_exits_nonzero_listing_absent_required_keys(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    build_world(False)
    doc = tmp_path / "NUMBERS_KEYS.md"
    doc.write_text((REPO / "docs" / "NUMBERS_KEYS.md").read_text().replace(
        v1.BLOCK_END, "required: made_up_block/not_written_anywhere\n" + v1.BLOCK_END))
    monkeypatch.setattr(v1, "keys_doc_path", lambda: doc)
    exp_path = tmp_path / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(EXP))
    with pytest.raises(SystemExit) as e:
        main(["report", "--experiment", str(exp_path), "--out", str(tmp_path / "r")])
    assert e.value.code == 1
    assert "made_up_block/not_written_anywhere" in capsys.readouterr().out


def test_keys_doc_block_matches_registry_and_is_current():
    text = (REPO / "docs" / "NUMBERS_KEYS.md").read_text()
    assert v1.required_block() in text
    assert len(v1.parse_required_block(text)) > 1000
    # every key pattern of the registry has a row
    for pattern, *_ in v1.R:
        assert f"`{pattern.replace('/', '.')}`" in text


def test_latency_gpu_time_and_alert_latency(world):
    out, nums = world
    lat, per = nums["latency"], nums["per_dataset"]
    d, vm = lat["detector"]["yolo26s"], lat["vlm"]["qwen3vl_4b"]
    assert d["mean_ms"] == 2.5 and d["batch_ms_per_frame"] == 1.2 and d["backend"] == "tensorrt-fp16" and d["gpu"] == "NVIDIA A100"
    assert vm["serving_batch_size"] == 16 and vm["scoring_batch_size"] == 64
    assert vm["serving_batch_ms_per_candidate"] == 31.0 and vm["scoring_batch_ms_per_candidate"] == 21.0
    assert vm["scoring_throughput_per_s"] == 47.6
    c = per["sh17"]["ours_bonf_calls_per_1k"]
    # per-dataset VLM entry of the SH17 file: mean 80.0, serving 30.0, scoring 20.0
    assert lat["gpu_ms"]["sh17"]["ours_bonf"] == pytest.approx(2.5 + c / 1000 * 80.0, abs=1e-3)
    assert lat["gpu_ms_batched"]["sh17"]["ours_bonf"] == pytest.approx(1.2 + c / 1000 * 30.0, abs=1e-3)
    assert lat["gpu_ms_scoring_batch"]["sh17"]["ours_bonf"] == pytest.approx(1.2 + c / 1000 * 20.0, abs=1e-3)
    assert lat["gpu_ms"]["sh17"]["det_f1"] == 2.5 and lat["gpu_ms_batched"]["sh17"]["det_f1"] == 1.2   # detector only
    assert (lat["gpu_ms"]["sh17"]["verify_all"] is None) == (per["sh17"]["verify_all_infeasible_pct"] >= 100)   # never feasible: null, not 0
    for r in ("1", "2", "5"):
        assert lat["e2e"]["sh17"][f"fps_{r}"]["verified_p95_ms"] >= lat["e2e"]["sh17"][f"fps_{r}"]["verified_p50_ms"] > 0
    assert lat["alert_latency_ms"] == lat["e2e"]["sh17"]["fps_2"]["verified_p50_ms"]
    assert lat["alert_latency_p95_ms"] == lat["e2e"]["sh17"]["fps_2"]["verified_p95_ms"] and lat["alert_latency_rate_fps"] == 2
    gpu_md = (out / "table17_gpu_time.md").read_text()
    assert f"{lat['gpu_ms']['sh17']['ours_bonf']:,.1f}" in gpu_md and "Cascade + LTT (ours)" in gpu_md
    lat_md = (out / "table5_latency.md").read_text()
    assert "31.0" in lat_md and "21.0" in lat_md and "47.6" in lat_md and "Scoring batch" in lat_md


def test_equivalence_paraphrase_batch_and_verifier_diagnostics(world):
    out, nums = world
    eq = nums["bench_equiv"]
    assert eq["max_abs_score_diff"] == 0.004 and eq["set_agreement_pct"] == 97.0
    assert eq["rfdetr_max_abs_score_diff"] == 0.004 and eq["rfdetr_set_agreement_pct"] == 97.0
    assert eq["by_run"]["sh17__rfdetr_s"]["noise_set_agreement_pct"] == 100.0
    dg = nums["diagnostics"]
    assert dg["paraphrase_candidates"] == 60 and 0 <= dg["paraphrase_max_abs_auroc_change"] <= 1
    assert dg["paraphrase_auroc_range"]["min"] <= dg["paraphrase_auroc_range"]["max"]
    assert dg["batch_max_abs_diff"] == pytest.approx(0.001) and dg["batch_candidates"] == 50
    v = dg["verifier"]["sh17"]["qwen3vl_4b"]
    assert v["auroc_p"] == 0.9 and v["no_answer_share"] == 0.01 and v["auroc_p_within_s_ge_0p3"] == 0.88
    assert nums["per_dataset"]["sh17"]["diagnostics"]["auroc_p_within_s_ge_0.3"] == 0.88
    md = (out / "table_diagnostics_checks.md").read_text()
    assert "Prompt wording (p1)" in md and "Batch 1 vs batch 64" in md


def test_audit_keys_are_the_ones_audit_score_writes(world):
    out, nums = world
    written = json.loads((Path(nums_root()) / "datasets" / "sh17" / "audit_heads" / "audit_score.json").read_text(),
                         parse_constant=lambda c: None)
    for key in ("no_helmet", "helmet", "kappa_a_vs_b", "kappa_vs_rule"):
        assert key in nums["audit"] and nums["audit"][key] == written[key], key
    for an in ("annotator_a", "annotator_b"):
        assert nums["audit"][an]["no_helmet"]["rate"] == written[an]["no_helmet"]["rate"]
        assert "kappa_vs_rule" in nums["audit"][an]
    assert 0 < nums["audit"]["no_helmet"]["rate"] < 1 and len(nums["audit"]["no_helmet"]["wilson95"]) == 2


def nums_root():
    import os
    return os.environ["WORK_ROOT"]


def test_timing_and_dataset_counts(world):
    out, nums = world
    t = nums["timing"]
    assert t["calibration_seconds"] == 1.1 and t["evaluation_minutes"] == 2.0
    assert t["by_dataset"]["sh17"]["calibration_seconds_ours_bonf"] == 0.8 and t["by_dataset"]["sh17"]["n_splits_per_n"] == 200
    assert t["shift_total_seconds"]["cctv_gun_shift_loso_ucf"] == 42.0
    dd = nums["datasets"]["dfire"]
    s = json.loads((Path(nums_root()) / "datasets" / "dfire" / "summary.json").read_text())
    assert dd["dedup"]["fraction_removed_filtered_pool"] == s["dedup"]["fraction_removed"]
    assert dd["dedup"]["fraction_removed_unfiltered_pool"] == s["dedup"]["fraction_removed_unfiltered"]
    assert dd["dedup"]["fraction_removed_filtered_pool"] != dd["dedup"]["fraction_removed_unfiltered_pool"]
    assert dd["leakage"]["fraction_leaking"] == s["leakage"]["fraction_leaking"] and dd["groups"]["pool"]["fine_groups"] == 321
    assert nums["design"]["splits_per_n"] == 200 and nums["design"]["allowed_n"]["largest_used"] == 500


def test_units_never_mixed_and_pool_level_violation(world):
    out, nums = world
    per = nums["per_dataset"]
    assert per["sh17"]["unit"] == "frame" and per["sh17"]["unit_label"] == "frames"
    assert per["cctv_gun"]["unit"] == "group" and per["cctv_gun"]["unit_label"] == "clips" and nums["units"]["cctv_gun"] == "group"
    o = nums["overall"]["ours_bonf_calls_per_1k"]
    vals = [per[d]["ours_bonf_calls_per_1k"] for d in ("sh17", "dfire")]
    assert o["frame_units"] == {"min": min(vals), "max": max(vals)}
    assert o["clip_units"]["min"] == o["clip_units"]["max"] == per["cctv_gun"]["ours_bonf_calls_per_1k"]
    assert "ours_bonf_calls_per_1k_min" not in nums["overall"]
    e = per["sh17"]
    assert "ours_bonf_violation_pool_pct" in e and "ours_bonf_violation_given_feasible_pct" in e and "ours_bonf_n_cal_mean" in e
    summ = pd.read_csv(next(Path(nums_root()).glob("results/sh17/yolo26s/qwen3vl-4b/crop_scene_def/summary.csv")))
    row = summ[(summ.method == "ours_bonf") & (summ.alpha == 0.1) & (summ.beta == 0.2) & (summ.n_cal_target == 500)].iloc[0]
    assert e["ours_bonf_violation_given_feasible_pct"] == (round(100 * row.violation_given_feasible, 2) if row.violation_given_feasible == row.violation_given_feasible else None)


def test_shift_per_rotation_with_valid_and_violation_share(world):
    out, nums = world
    sr = nums["shift_by_rotation"]
    assert set(sr) == {"mgd", "usrt", "ucf"}
    assert sr["ucf"]["dataset"] == "cctv_gun_shift_loso_ucf"
    rec = sr["ucf"]["recalibration"]["ours_bonf"]
    assert {"100", "500"} <= set(rec)
    for k, e in rec.items():
        if e["n"] is None:      # k not run: keys present, values null
            assert e["violation_pct"] is None and e["valid_pct"] is None
            continue
        assert e["valid_pct"] == pytest.approx(100 - e["infeasible_pct"]) and e["violation_pct"] is not None and e["n"] == int(k)
    assert sr["ucf"]["source_to_target"]["ours_bonf"]["R_FA"] is not None
    assert sr["usrt"]["source_to_target"]["ours_bonf"]["violation_pct"] is None    # not run: key present, value null
    assert sr["usrt"]["dataset"] == "cctv_gun_shift_loso_usrt"
    assert sr["mgd"]["source_to_source"]["ours_bonf"]["n"] is not None
    assert sr["ucf"]["recalibration_max_violation_pct"] is not None
    text = json.dumps(nums)
    assert "smallest_k" not in text and "k_restored" not in text
    md = (out / "table_shift.md").read_text()
    assert "CCTV-Gun shift loso mgd" in md and "CCTV-Gun shift loso ucf" in md


def test_sensitivity_missing_folders_are_missing_not_zero(world):
    out, nums = world
    s = nums["sensitivity"]
    assert s["group"]["status"] == "ok" and s["group"]["sh17"]["ours_bonf_violation_pct"] is not None
    assert s["group"]["sh17"]["ours_bonf_calls_diff_vs_main"] is not None
    assert s["group"]["max_violation_pct"] is not None and s["group"]["sh17"]["recall_ceiling"] == 0.9
    for tag in ("unit", "unfiltered", "iou03", "hoeffding"):
        assert s[tag]["status"] == "missing" and s[tag]["max_violation_pct"] is None
        assert s[tag]["sh17"]["ours_bonf_violation_pct"] is None
    md = (out / "table_sensitivity.md").read_text()
    assert "folder results_unit missing" in md and "Coarse group unit" in md


def test_ablation_cost_and_alt_unit_values(world):
    out, nums = world
    ab = nums["ablation"]
    per = nums["per_dataset"]["sh17"]
    summ = pd.read_csv(Path(nums_root()) / "results/sh17/yolo26s/qwen3vl-2b/crop_scene_def/summary.csv")
    row = summ[(summ.method == "ours_bonf") & (summ.alpha == 0.1) & (summ.beta == 0.2) & (summ.n_cal_target == 500)].iloc[0]
    assert ab["vlm"]["2b_calls"] == pytest.approx(row.calls_per_1k_mean) and ab["vlm"]["8b_calls"] is None
    assert ab["vlm"]["4b_calls"] == pytest.approx(per["ours_bonf_calls_per_1k"])
    assert ab["recall_ceiling"]["yolo26s"] == 0.9 and ab["detector"]["min_diff"] is not None
    assert nums["ablation_max_violation_pct"] == max(
        r["violation_pct"] for blk in ab["by_setting"].values() for ds in blk.values() for r in ds.values() if r["violation_pct"] is not None)
    assert per["cost_vs_empirical_diff"] == pytest.approx(per["ours_bonf_calls_per_1k"] - per["cascade_empirical_calls_per_1k"], abs=1e-3)
    assert per["ncal_n_smallest"] is not None and per["ncal_calls_smallest"] is not None
    alt = nums["alt_unit"]["cctv_gun"]["frame"]["ours_bonf"]
    assert alt["violation_pct"] is not None and nums["design_effect"]["cctv_gun"]["design_effect_fa"] == 3.2
    assert "alpha_0.1_beta_0.2" in per["feasibility"] and per["feasibility"]["alpha_0.1_beta_0.2"].keys() >= {"ours_bonf_feasible_pct"} \
        if per.get("feasibility") else True
    assert nums["required_n_theory_map"]["alpha_0.1_ratio_0.25_delta_0.1_m_1729"] > nums["required_n_theory_map"]["alpha_0.1_ratio_0.25_delta_0.1_m_1"]


def test_report_files_doc_lists_what_the_demo_writes(world):
    out, nums = world
    text = (REPO / "docs" / "REPORT_FILES.md").read_text()
    block = text.split("<!-- REPORT-FILES-BEGIN -->")[1].split("<!-- REPORT-FILES-END -->")[0]
    names = [ln.split(":", 1)[1].strip() for ln in block.splitlines() if ln.startswith("report:")]
    assert len(names) >= 25
    for n in names:
        assert (out / n).exists(), n
