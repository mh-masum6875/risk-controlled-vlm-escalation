"""Design rules of the sensitivity runs: exact-n calibration sets, group-level 30/70 splits, pool-level
violation, timing.json and design_effect.json, the sensitivity configs, `rcc make-unfiltered` and the sensitivity jobs."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rccascade.calib.grid import build_grid
from rccascade.calib.pvalues import PVALUES
from rccascade.calib.tables import aggregate_by_group, build_tables
from rccascade.cli import build_parser, main
from rccascade.data.manifest import read_manifest
from rccascade.data.prepare import prepare
from rccascade.data.unfiltered import make_unfiltered
from rccascade.eval import run as run_mod
from rccascade.eval.design import design, group_split, partition_groups
from rccascade.eval.methods import EVAL_METHODS, SplitContext
from rccascade.eval.run import evaluate_tables, results_label, summarize
from rccascade.eval.synthetic import make_pool
from rccascade.utils import detector_dir, experiment_config, experiment_tag, load_json, read_table, save_json

from test_data_grouping import _cfg, _dfire_fixture   # fixtures of the data tests (tests/ is on sys.path)

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
SLURM = ROOT / "slurm"
RUNS = ("unit", "group", "unfiltered", "iou03", "hoeffding")
GRID = build_grid([0.1 * i for i in range(1, 10)], [0.2, 0.4, 0.6, 0.8])
EXP = {"grid": {"tau": [0.1 * i for i in range(1, 10)], "tau_v": [0.2, 0.4, 0.6, 0.8]},
       "targets": {"alpha": [0.1], "beta": [0.25], "delta": [0.1]}, "calibration_sizes": [250], "partitions": 2,
       "draws_per_partition": 2, "min_cal_units": 250, "max_cal_fraction": 0.5, "min_test_units": 300, "seed": 0,
       "methods": ["det_ltt", "ours_bonf", "ours_pt"]}


def _tables(n=3000, group_size=5, seed=3):
    cands, frames, p = make_pool(n, seed=seed, group_size=group_size)
    return build_tables(cands, frames, p, GRID)


# ------------------------------------------------------------------ exact-n calibration sets (R04)
@pytest.mark.parametrize("n", [1, 37, 250, 499, 1000])
def test_group_split_exact_returns_exactly_n_rows_and_whole_groups_but_one(n):
    groups = np.repeat(np.arange(400), 7)                 # 2800 rows in groups of 7
    rng = np.random.default_rng(n)
    cal, test = group_split(groups, n, rng, exact=True)
    assert len(cal) == n and len(set(cal)) == n
    assert set(cal).isdisjoint(set(test)) and len(cal) + len(test) == len(groups)
    split_groups = [g for g in np.unique(groups[cal]) if (groups[cal] == g).sum() != 7]
    assert len(split_groups) <= 1                         # only the last group drawn is trimmed
    # without exact the realised size overshoots to whole groups
    cal2, _ = group_split(groups, n, np.random.default_rng(n), exact=False)
    assert len(cal2) >= n and len(cal2) % 7 == 0


def test_group_split_exact_with_fewer_rows_than_n_returns_all_rows():
    cal, test = group_split(np.repeat(np.arange(10), 3), 1000, np.random.default_rng(0), exact=True)
    assert len(cal) == 30 and len(test) == 0


def test_evaluate_tables_realises_the_requested_calibration_size():
    df = evaluate_tables(_tables(), EXP)
    assert (df.n_cal == df.n_cal_target).all() and set(df.n_cal_target) == {250}


# ------------------------------------------------------------------ group-level 30/70 (R05)
def test_partition_groups_keeps_whole_groups_on_each_side_and_is_near_the_fraction():
    groups = np.repeat(np.arange(300), 4)
    first, second, grouped = partition_groups(groups, 0.3, np.random.default_rng(1))
    assert grouped and set(first).isdisjoint(second) and len(first) + len(second) == len(groups)
    assert set(groups[first]).isdisjoint(set(groups[second]))
    assert abs(len(first) / len(groups) - 0.3) <= 4 / len(groups) + 1e-9


def test_partition_groups_falls_back_to_rows_with_a_single_group():
    first, second, grouped = partition_groups(np.zeros(40, int), 0.3, np.random.default_rng(1))
    assert not grouped and len(first) == 12 and len(second) == 28


def test_split_context_parts_are_group_level():
    t = _tables()
    cal = np.random.default_rng(0).permutation(t.n_frames)[:1000]
    ctx = SplitContext(t, cal, {**EXP, "pareto_testing": {"opt_fraction": 0.3}}, np.random.default_rng(2))
    a, b = ctx.parts()
    assert ctx.parts_group_level and set(a).isdisjoint(b) and len(a) + len(b) == len(cal)
    assert set(t.groups[a]).isdisjoint(set(t.groups[b]))
    assert abs(len(a) / len(cal) - 0.3) < 0.06


# ------------------------------------------------------------------ pool-level violation
def test_pool_level_violation_columns_and_summary():
    df = evaluate_tables(_tables(), EXP)
    for c in ("violation_pool", "R_FA_pool", "R_miss_pool"):
        assert c in df.columns
    ok = df[~df.infeasible.astype(bool)]
    assert ok.R_FA_pool.between(0, 1).all()
    s = summarize(df)
    assert "violation_pool_rate" in s.columns and "R_FA_pool_mean" in s.columns


# ------------------------------------------------------------------ timing.json and design_effect.json
def _patch_tables(monkeypatch, t_frame):
    t_group = aggregate_by_group(t_frame)

    def fake_load(ds_cfg, det, vlm, view, exp, split="pool", unit=None):
        unit = unit or run_mod.unit_for(ds_cfg["name"], exp)
        t = t_group if unit == "group" else t_frame
        t.meta["unit"] = unit
        return t
    monkeypatch.setattr(run_mod, "load_tables", fake_load)


def test_run_writes_timing_and_design_effect_under_its_own_results_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))
    _patch_tables(monkeypatch, _tables())
    exp = {**EXP, "design_effect": True, "timing_reps": 2, "feasibility": False, "results_tag": "unit",
           "figures": {"alpha": 0.1, "beta": 0.25, "n_cal": 250, "delta": 0.1}}
    ds_cfg = {"name": "toy"}
    run_mod.run(ds_cfg, "det", "vlm", "view", exp)
    out = tmp_path / "results_unit" / "toy" / "det" / "vlm" / "view"
    assert not (tmp_path / "results").exists()
    tj = load_json(out / "timing.json")
    assert tj["calibration"]["reps"] == 2 and tj["calibration"]["ours_bonf"]["seconds_mean"] > 0
    assert tj["evaluation_seconds"] > 0 and tj["n_splits_per_n"] == 4
    de = load_json(out / "design_effect.json")
    assert de["groups"] < de["frames"] and de["frames_per_group_mean"] == pytest.approx(5.0)
    assert np.isfinite(de["design_effect_fa"]) and de["unit_main"] == "frame"
    assert list(out.glob("splits.*")) and (out / "summary.csv").exists()


def test_design_effect_is_not_written_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))
    _patch_tables(monkeypatch, _tables())
    run_mod.run({"name": "toy"}, "det", "vlm", "view", {**EXP, "timing_reps": 1, "feasibility": False, "results_tag": "t",
                                                               "figures": {"alpha": 0.1, "beta": 0.25, "n_cal": 250, "delta": 0.1}})
    out = tmp_path / "results_t" / "toy" / "det" / "vlm" / "view"
    assert (out / "timing.json").exists() and not (out / "design_effect.json").exists()


# ------------------------------------------------------------------ sensitivity configs
MAIN = experiment_config(CFG / "experiment.yaml")
EXPECTED_DIFF = {
    "unit": {"unit_by_dataset", "methods", "feasibility", "prevalence", "design_effect", "timing_reps", "unit_sensitivity", "results_tag"},
    "group": {"group_key", "methods", "feasibility", "prevalence", "design_effect", "timing_reps", "unit_sensitivity", "results_tag"},
    "unfiltered": {"methods", "feasibility", "prevalence", "design_effect", "timing_reps", "unit_sensitivity", "results_tag"},
    "iou03": {"iou_match", "methods", "feasibility", "prevalence", "design_effect", "timing_reps", "unit_sensitivity", "results_tag"},
    "hoeffding": {"pvalue", "methods", "prevalence", "design_effect", "timing_reps", "unit_sensitivity", "results_tag"},
}


def test_main_config_has_design_effect_and_timing_reps():
    assert MAIN["design_effect"] is True and MAIN["timing_reps"] == 20
    assert "results_tag" not in MAIN


@pytest.mark.parametrize("name", RUNS)
def test_sensitivity_config_differs_from_main_only_in_the_declared_keys(name):
    p = CFG / f"experiment_{name}.yaml"
    exp = experiment_config(p)
    diff = {k for k in set(MAIN) | set(exp) if MAIN.get(k) != exp.get(k)}
    assert diff == EXPECTED_DIFF[name], (name, diff ^ EXPECTED_DIFF[name])
    assert exp["results_tag"] == name == experiment_tag(p, exp)          # writes to results_<name>/, never results/
    assert exp["grid"] == MAIN["grid"] and exp["targets"] == MAIN["targets"] and exp["seed"] == MAIN["seed"]
    assert design(exp) == design(MAIN)                                    # the same splits as the main run
    assert set(exp["methods"]) <= set(EVAL_METHODS) and exp["pvalue"] in PVALUES


def test_sensitivity_config_content():
    c = {n: experiment_config(CFG / f"experiment_{n}.yaml") for n in RUNS}
    assert c["unit"]["unit_by_dataset"] == {"sh17": "group", "dfire": "group", "cctv_gun": "frame"}
    assert c["group"]["group_key"] == "coarse_group" and c["iou03"]["iou_match"] == 0.3
    assert c["hoeffding"]["pvalue"] == "hoeffding" and MAIN["pvalue"] == "hb"
    assert {"ours_bonf_wsr", "ours_pt_wsr"} <= set(c["hoeffding"]["methods"])
    for n in RUNS:
        assert c[n]["feasibility"] in (False, MAIN["feasibility"]) and c[n]["design_effect"] is False
    assert experiment_tag(CFG / "experiment.yaml", MAIN) is None


@pytest.mark.parametrize("name", RUNS)
def test_sensitivity_config_runs_end_to_end_on_a_synthetic_pool(name):
    exp = experiment_config(CFG / f"experiment_{name}.yaml")
    exp = {**exp, "calibration_sizes": [250], "partitions": 1, "draws_per_partition": 1, "min_test_units": 300,
           "targets": {"alpha": [0.1], "beta": [0.2], "delta": [0.1]}}
    t = _tables(n=2500)
    df = evaluate_tables(t, exp, tag={"dataset": "syn"})
    assert not df.empty and set(df.method) == set(exp["methods"])
    if name == "hoeffding":                                              # the p-value family is really used
        d_hb = evaluate_tables(t, {**exp, "pvalue": "hb"}, tag={"dataset": "syn"})
        assert (d_hb.infeasible.sum() <= df.infeasible.sum())


def test_group_key_missing_column_is_an_error_not_a_silent_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))
    from rccascade.utils import candidates_dir, write_table
    d = candidates_dir("toy", "det")
    frames = pd.DataFrame({"frame_idx": [0, 1], "frame_id": ["a", "b"], "split": "pool", "group": ["a", "b"], "n_gt": [0, 0],
                           "domain": "source"})
    write_table(frames, d / "frames.parquet")
    write_table(pd.DataFrame({"cand_id": [], "frame_idx": []}), d / "candidates.parquet")
    with pytest.raises(ValueError, match="coarse_group"):
        run_mod.load_tables({"name": "toy"}, "det", "vlm", "view", {**EXP, "group_key": "coarse_group"})


# ------------------------------------------------------------------ unfiltered datasets
def test_unfiltered_dataset_configs_mirror_their_base():
    for ds in ("sh17", "dfire", "cctv_gun"):
        a = yaml.safe_load((CFG / "datasets" / f"{ds}.yaml").read_text())
        b = yaml.safe_load((CFG / "datasets" / f"{ds}_unfiltered.yaml").read_text())
        assert b["name"] == f"{ds}_unfiltered" and b["derived_from"] == ds and b["results_name"] == ds
        assert b["leakage_filter"] is False
        assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} <= {"name", "derived_from", "results_name", "leakage_filter"}
        assert a["vlm_prompts"] == b["vlm_prompts"] and a["classes"] == b["classes"]    # same frozen prompts


def test_results_label_protects_the_main_results():
    cfg = {"name": "dfire_unfiltered", "results_name": "dfire"}
    with pytest.raises(ValueError):
        results_label(cfg, {})
    assert results_label(cfg, {"results_tag": "unfiltered"}) == "dfire"
    assert results_label({"name": "dfire"}, {}) == "dfire"


def test_make_unfiltered_derives_the_larger_pool_and_links_the_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    root = _dfire_fixture(tmp_path)
    cfg = _cfg(root, "dfire_t9")
    prepare(cfg, workers=1, skip_export=True)
    save_json({"family": "yolo", "weights": "w.pt"}, detector_dir("dfire_t9", "fake") / "detector.json")
    main_man = {f["frame_id"]: f for f in read_manifest(tmp_path / "work" / "datasets" / "dfire_t9" / "manifest.jsonl")}
    assert main_man["dfire/leak"]["split"] == "pool_leak"
    res = make_unfiltered("dfire_t9", cfg["classes"])
    assert res["pool_main"] == 3 and res["pool_unfiltered"] == 4 and res["pool_frames_added"] == 1
    assert res["added_by_split_main"] == {"pool_leak": 1} and res["detectors_linked"] == ["fake"]
    new = {f["frame_id"]: f for f in read_manifest(tmp_path / "work" / "datasets" / "dfire_t9_unfiltered" / "manifest.jsonl")}
    assert set(new) == set(main_man)
    assert new["dfire/leak"]["split"] == "pool" and new["dfire/leak"]["split_main"] == "pool_leak"
    for fid, f in new.items():
        assert f["split"] == main_man[fid]["split_unfiltered"]
        if main_man[fid]["split"] in ("train", "det_val"):
            assert f["split"] == main_man[fid]["split"]
    # the main dataset is untouched, the detector is reused (same detector.json)
    assert read_manifest(tmp_path / "work" / "datasets" / "dfire_t9" / "manifest.jsonl") == list(main_man.values())
    assert load_json(detector_dir("dfire_t9_unfiltered", "fake") / "detector.json")["weights"] == "w.pt"
    assert make_unfiltered("dfire_t9", cfg["classes"])["detectors_linked"] == ["fake"]      # idempotent
    with pytest.raises(ValueError):
        make_unfiltered("dfire_t9_unfiltered", cfg["classes"])


def test_make_unfiltered_cli_and_missing_field(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    root = _dfire_fixture(tmp_path)
    cfg = _cfg(root, "dfire_t10")
    yml = tmp_path / "dfire_t10.yaml"
    yml.write_text(yaml.safe_dump(cfg))
    prepare(cfg, workers=1, skip_export=True)
    main(["make-unfiltered", "--dataset", str(yml), "--no-link-detectors"])
    assert "pool 3 -> 4 frames" in capsys.readouterr().out
    assert (tmp_path / "work" / "datasets" / "dfire_t10_unfiltered" / "summary.json").exists()
    assert not (tmp_path / "work" / "detectors").exists()
    man = tmp_path / "work" / "datasets" / "dfire_t10" / "manifest.jsonl"
    rows = [json.loads(x) for x in man.read_text().splitlines()]
    for r in rows:
        r.pop("split_unfiltered")
    man.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(RuntimeError, match="split_unfiltered"):
        make_unfiltered("dfire_t10", cfg["classes"])


# ------------------------------------------------------------------ audit CLI
def test_audit_score_cli_prints_the_same_json_and_writes_it_with_out(tmp_path):
    key = tmp_path / "key.csv"
    key.write_text("item_id,frame_id,box_idx,rule\nh1,f,0,no_helmet\nh2,f,1,helmet\n")
    j = "item_id,image,crop,judgement,note\nh1,,,no_helmet,\nh2,,,helmet,\n"
    (tmp_path / "a.csv").write_text(j)
    (tmp_path / "b.csv").write_text(j)
    out = tmp_path / "sub" / "audit_score.json"
    out.parent.mkdir()
    base = [sys.executable, "-m", "rccascade", "audit-score", "--key", str(key), "--a", str(tmp_path / "a.csv"), "--b", str(tmp_path / "b.csv")]
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    r1 = subprocess.run(base, capture_output=True, text=True, cwd=ROOT, env=env)
    r2 = subprocess.run(base + ["--out", str(out)], capture_output=True, text=True, cwd=ROOT, env=env)
    assert r1.returncode == 0 and r2.returncode == 0, r1.stderr + r2.stderr
    d1, d2 = (json.loads(r.stdout[r.stdout.index("{\n"):]) for r in (r1, r2))
    assert d1 == d2 == json.loads(out.read_text())
    assert (tmp_path / "audit_score.json").exists()                       # default: next to key.csv
    for d in (d1, json.loads(out.read_text())):
        for k in ("no_helmet", "helmet", "kappa_a_vs_b", "kappa_vs_rule", "annotator_a", "annotator_b"):
            assert k in d
        assert d["kappa_a_vs_b"] == pytest.approx(1.0) and d["no_helmet"]["rate"] == 1.0 and "kappa_vs_rule" in d["annotator_a"]


# ------------------------------------------------------------------ jobs and scripts
def _rows(name):
    return [ln.split() for ln in (SLURM / "jobs" / name).read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def _array(script):
    spec = re.search(r"^#SBATCH --array=(\S+)", (SLURM / script).read_text(), re.M).group(1)
    ids = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b or a) + 1))
    return ids


def test_sensitivity_job_file_is_consistent_with_configs_and_other_jobs():
    rows = _rows("sensitivity.txt")
    dets = yaml.safe_load((CFG / "detectors.yaml").read_text())["detectors"]
    vlms = yaml.safe_load((CFG / "vlm.yaml").read_text())["models"]
    datasets = {p.stem for p in (CFG / "datasets").glob("*.yaml")}
    trained = {tuple(r) for r in _rows("train.txt")}
    scored = {tuple(r) for r in _rows("score.txt")}
    assert len(rows) == 13 and all(len(r) == 5 for r in rows) and len({tuple(r) for r in rows}) == 13
    for run, ds, det, vlm, view in rows:
        assert run in RUNS and (CFG / f"experiment_{run}.yaml").exists()
        assert ds in datasets and det in dets and vlm in vlms
        base = ds[:-len("_unfiltered")] if ds.endswith("_unfiltered") else ds
        assert (run == "unfiltered") == ds.endswith("_unfiltered")
        assert (base, det) in trained and (base, det, vlm, view) in scored       # cached main scores exist for it
    by = {r: sorted(ds for run, ds, *_ in rows if run == r) for r in RUNS}
    assert by["iou03"] == ["dfire"]
    for r in ("unit", "group", "hoeffding"):
        assert by[r] == ["cctv_gun", "dfire", "sh17"]
    assert by["unfiltered"] == ["cctv_gun_unfiltered", "dfire_unfiltered", "sh17_unfiltered"]
    assert [r[0] for r in rows[10:]] == ["unfiltered"] * 3 and all(r[0] != "unfiltered" for r in rows[:10])


def test_sensitivity_scripts_arrays_and_run_all():
    rows = _rows("sensitivity.txt")
    assert _array("10_sensitivity.sbatch") == list(range(1, len(rows) + 1))
    assert _array("10a_sensitivity_unfiltered.sbatch") == [11, 12, 13]
    for s in ("10_sensitivity.sbatch", "10a_sensitivity_unfiltered.sbatch"):
        assert "slurm/jobs/sensitivity.txt" in (SLURM / s).read_text()
    cpu, gpu = (SLURM / "10_sensitivity.sbatch").read_text(), (SLURM / "10a_sensitivity_unfiltered.sbatch").read_text()
    assert "#SBATCH --gpus" not in cpu and "#SBATCH --partition=cpu-epyc" in cpu and "experiment_${RUN}.yaml" in cpu
    assert "#SBATCH --gpus=1" in gpu and "make-unfiltered" in gpu and "rccascade extract" in gpu and "rccascade score " in gpu
    ra = (SLURM / "run_all.sh").read_text()
    assert "10_sensitivity.sbatch" in ra and "10a_sensitivity_unfiltered.sbatch" in ra and "RCC_SENSITIVITY" in ra
    assert "--array=1-10" in ra and "--array=11-13" in ra
    assert subprocess.run(["bash", "-n", str(SLURM / "run_all.sh")]).returncode == 0
    r = subprocess.run(["bash", str(SLURM / "run_all.sh"), "bogus"], capture_output=True, text=True)
    assert r.returncode == 2 and "sensitivity" in r.stdout


def test_cli_has_make_unfiltered():
    a = build_parser().parse_args(["make-unfiltered", "--dataset", "dfire"])
    assert a.dataset == "dfire" and a.name is None and not a.no_link_detectors
