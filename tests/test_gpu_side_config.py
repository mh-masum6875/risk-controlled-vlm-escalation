"""Consistency of configs/detectors.yaml, configs/vlm.yaml, slurm/jobs/*.txt and slurm/*.sbatch (no GPU, no cluster).

What this guards: identical seed handling across detector replicates, job-array sizes that match the job files,
qos/time limits that respect DICC's caps, partitions, and that every `rcc` call in a script parses with the real CLI shape."""
import re
import shlex
from pathlib import Path

import pytest
import yaml

from rccascade.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
SLURM = ROOT / "slurm"
CFG = ROOT / "configs"
LIMITS_H = {"short": 1, "normal": 8, "long": 7 * 24}      # DICC caps as documented in slurm/env.sh


def jobs(name):
    return [ln.split() for ln in (SLURM / "jobs" / name).read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def sbatch(name):
    text = (SLURM / name).read_text()
    opts = dict(re.findall(r"^#SBATCH --([\w-]+)=(\S+)", text, re.M))
    opts["_flags"] = re.findall(r"^#SBATCH --(exclusive)\b", text, re.M)
    return text, opts


def hours(t):
    days, _, rest = t.partition("-") if "-" in t else ("0", "", t)
    h, m, s = (list(map(int, rest.split(":"))) + [0, 0])[:3]
    return int(days) * 24 + h + m / 60 + s / 3600


def array_size(spec):
    n = 0
    for part in spec.split(","):
        a, _, b = part.partition("-")
        n += (int(b) - int(a) + 1) if b else 1
    return n


def array_ids(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


DETS = yaml.safe_load((CFG / "detectors.yaml").read_text())["detectors"]
VLMS = yaml.safe_load((CFG / "vlm.yaml").read_text())["models"]
DATASETS = {p.stem for p in (CFG / "datasets").glob("*.yaml")}


# ---------------------------------------------------------------- seeds
def test_every_detector_sets_seed_and_deterministic_explicitly():
    for name, d in DETS.items():
        args = d["train_args"]
        assert "seed" in args and isinstance(args["seed"], int), name
        assert args.get("deterministic") is True, name


def test_replicates_differ_only_in_the_seed_and_main_runs_use_seed_zero():
    base = DETS["yolo26s"]["train_args"]
    assert base["seed"] == 0
    seeds = {"yolo26s-seed1": 1, "yolo26s-seed2": 2}
    for name, seed in seeds.items():
        d = DETS[name]
        assert d["family"] == "yolo" and d["weights"] == DETS["yolo26s"]["weights"]
        assert d["train_args"]["seed"] == seed
        assert {k: v for k, v in d["train_args"].items() if k != "seed"} == {k: v for k, v in base.items() if k != "seed"}
    for name in ("yolo26m", "rfdetr-s", "rfdetr-m"):
        assert DETS[name]["train_args"]["seed"] == 0
    assert DETS["rfdetr-s"]["train_args"]["deterministic"] and DETS["rfdetr-m"]["train_args"]["seed"] == DETS["rfdetr-s"]["train_args"]["seed"]
    assert len({DETS[n]["train_args"]["epochs"] for n in ("yolo26s", "yolo26m", "yolo26s-seed1", "yolo26s-seed2")}) == 1


def test_extraction_config_has_one_candidate_rule():
    ex = yaml.safe_load((CFG / "detectors.yaml").read_text())["extract"]
    for key in ("conf", "candidate_nms_iou", "top_k", "ultralytics_iou", "yolo_end2end", "probe_frames", "rfdetr_optimize"):
        assert key in ex, key
    assert ex["yolo_end2end"] in (None, True, False) and ex["rfdetr_optimize"] is False and ex["conf"] == 0.05


# ---------------------------------------------------------------- job files
def test_train_and_score_job_files_refer_to_known_things():
    train, score = jobs("train.txt"), jobs("score.txt")
    assert all(len(r) == 2 for r in train) and all(len(r) == 4 for r in score)
    trained = {(d, t) for d, t in train}
    for ds, det in train:
        assert ds in DATASETS and det in DETS
    for ds, det, vlm, view in score:
        assert (ds, det) in trained, (ds, det)
        assert vlm in VLMS and view in ("crop", "crop_scene", "crop_scene_def")
    assert len(set(map(tuple, train))) == len(train) and len(set(map(tuple, score))) == len(score)
    assert ("cctv_gun_shift_loso_ucf", "yolo26s") not in trained      # equals cctv_gun_shift: never trained twice


def test_task_ids_are_stable_and_the_new_rotation_tasks_are_appended():
    train, score = jobs("train.txt"), jobs("score.txt")
    assert len(train) == 20 and len(score) == 41
    assert train[12] == ["cctv_gun_shift", "yolo26s"] and train[18] == ["cctv_gun", "yolo26s-seed2"]
    assert train[19:] == [["cctv_gun_shift_loso_usrt", "yolo26s"]]
    assert score[24] == ["cctv_gun_shift", "yolo26s", "qwen3vl-4b", "crop_scene_def"]
    assert [r[2] for r in score[37:40]] == ["qwen3vl-30b-a3b"] * 3
    assert score[40:] == [["cctv_gun_shift_loso_usrt", "yolo26s", "qwen3vl-4b", "crop_scene_def"]]
    assert sum(r[2] == "qwen3vl-30b-a3b" for r in score) == 3 and VLMS["qwen3vl-30b-a3b"]["tensor_parallel_size"] == 2


def test_dataset_shift_configs_are_consistent():
    for n in ("usrt", "ucf"):
        cfg = yaml.safe_load((CFG / "datasets" / f"cctv_gun_shift_loso_{n}.yaml").read_text())
        assert cfg["name"] == f"cctv_gun_shift_loso_{n}" and cfg["domain"][n] == "target"
        assert sum(v == "target" for v in cfg["domain"].values()) == 1
    a = yaml.safe_load((CFG / "datasets" / "cctv_gun_shift.yaml").read_text())
    b = yaml.safe_load((CFG / "datasets" / "cctv_gun_shift_loso_ucf.yaml").read_text())
    assert a["split_map"] == b["split_map"] and a["domain"] == b["domain"] and a["vlm_prompts"] == b["vlm_prompts"]


def test_detval_diag_and_equiv_job_files():
    for ds, det, vlm, view in jobs("detval.txt"):
        assert vlm == "qwen3vl-4b" and det == "yolo26s" and ds in DATASETS
    assert [r[0] for r in jobs("detval.txt")] == ["sh17", "dfire", "cctv_gun"]
    train = {tuple(r) for r in jobs("train.txt")}
    for kind, ds, det, vlm, view in jobs("diag.txt"):
        assert kind in ("paraphrase-test", "batch-check") and (ds, det) in train and vlm in VLMS
    for ds, det in jobs("equiv.txt"):
        assert (ds, det) in train


# ---------------------------------------------------------------- scripts
ARRAY_FILES = {"02_train.sbatch": "train.txt", "03_extract.sbatch": "train.txt", "04_score.sbatch": "score.txt",
               "05_evaluate.sbatch": "score.txt", "04a_score_detval.sbatch": "detval.txt",
               "08_diagnostics.sbatch": "diag.txt", "09_equiv.sbatch": "equiv.txt"}


@pytest.mark.parametrize("script,jobfile", sorted(ARRAY_FILES.items()))
def test_array_ranges_match_the_job_files(script, jobfile):
    text, opts = sbatch(script)
    ids = array_ids(opts["array"])
    assert ids and max(ids) <= len(jobs(jobfile)) and f"slurm/jobs/{jobfile}" in text
    if script == "04_score.sbatch":
        assert ids == list(range(1, 38)) + [41]                       # 38-40 (two GPUs) are submitted separately
    else:
        assert ids == list(range(1, len(jobs(jobfile)) + 1)), (script, ids)


def test_prepare_array_matches_the_dataset_list_and_covers_every_trained_dataset():
    text, opts = sbatch("01_prepare.sbatch")
    names = re.search(r"DATASETS=\(([^)]*)\)", text).group(1).split()
    assert array_size(opts["array"]) == len(names) == 5 and len(set(names)) == len(names)
    assert {ds for ds, _ in jobs("train.txt")} == set(names)
    assert "cctv_gun_shift_loso_ucf" not in names and set(names) <= DATASETS


def test_run_all_submits_every_task_once():
    text = (SLURM / "run_all.sh").read_text()
    assert '--partition=$PART' in text and 'RCC_PARTITION:-gpu-a100' in text
    assert "--gpus=2 --array=38-40" in text and "cd \"$RCC_SUBMIT_DIR\"" in text
    for script in ("01_prepare", "02_train", "03_extract", "04a_score_detval", "04b_freeze", "04_score", "05_evaluate",
                   "06_bench", "07_figures", "08_diagnostics", "09_equiv"):
        assert f"{script}.sbatch" in text, script
    assert text.index("04b_freeze") < text.index("04_score.sbatch\"") < text.index("05_evaluate")   # freeze before pool scoring


@pytest.mark.parametrize("script", sorted(p.name for p in SLURM.glob("*.sbatch")))
def test_qos_time_and_partition_are_consistent(script):
    text, opts = sbatch(script)
    qos, t = opts["qos"], hours(opts["time"])
    assert t <= LIMITS_H[qos], (script, qos, t)
    if qos == "normal":
        assert t <= 8
    if script in ("02_train.sbatch", "04_score.sbatch"):
        assert qos == "long" and t == 12
    else:
        assert qos != "long" and t <= 8
    gpu = "gpus" in opts
    assert opts["partition"] == ("gpu-a100" if gpu else "cpu-epyc")
    assert opts["output"].startswith("logs/")                              # relative to the scratch submit folder
    assert 'source "${PROJECT_DIR:-$HOME/RiskControlledCascade}/slurm/env.sh"' in text    # not a path relative to the submit folder
    assert "set -eo pipefail" in text


def test_scripts_do_not_use_the_old_24_hour_limit():
    for p in SLURM.glob("*.sbatch"):
        assert "24:00:00" not in p.read_text(), p.name


def test_env_sh_has_pythonpath_and_gpu_notes():
    env = (SLURM / "env.sh").read_text()
    assert 'PYTHONPATH="$PROJECT_DIR/src' in env and "RCC_SUBMIT_DIR" in env and "V100S" in env and "bf16" in env
    assert "3.9" in env and "gpu-a100" in env


def test_evaluation_routes_shift_datasets_to_rcc_shift():
    text, _ = sbatch("05_evaluate.sbatch")
    assert re.search(r"cctv_gun_shift\*\)\s*python -m rccascade shift", text) and "rccascade evaluate" in text


def test_smoke_test_freezes_before_pool_scoring_and_checks_the_new_commands():
    text = (SLURM / "00_smoke.sbatch").read_text()
    i_freeze = text.index("freeze-prompts")
    pool_scores = [m.start() for m in re.finditer(r"rccascade score --dataset sh17 --detector yolo26s --vlm (?!qwen3vl-4b)", text)]
    assert pool_scores and all(i_freeze < i for i in pool_scores)
    assert text.index("--split det_val") < i_freeze
    for cmd in ("freeze-prompts", "verifier-report", "paraphrase-test", "batch-check", "bench-equiv", "bench-e2e", "--split det_val"):
        assert cmd in text, cmd
    assert 'SMOKE TEST PASSED' in text and text.count("optional python") >= 3
    _, opts = sbatch("00_smoke.sbatch")
    assert hours(opts["time"]) <= 8 and opts["qos"] == "normal"


def _commands(text):
    """Every `python -m rccascade ...` call of a script, with shell variables replaced by a dummy value."""
    text = text.replace("\\\n", " ")
    for line in text.splitlines():
        m = re.search(r"python -m rccascade (.+)$", line)
        if m and not line.lstrip().startswith("#"):
            cmd = re.split(r"\s*(?:\|\||&&|\|)\s*", m.group(1))[0].rstrip("; ")
            yield shlex.split(re.sub(r"\$\{[^}]*\}|\$\w+", "1", cmd).replace('"', ""))


@pytest.mark.parametrize("script", sorted(p.name for p in SLURM.glob("*.sbatch")) + ["setup_env.sh"])
def test_every_rcc_call_in_the_scripts_parses_with_the_cli(script):
    parser = build_parser()
    n = 0
    for argv in _commands((SLURM / script).read_text()):
        if argv[0] == "1":                                  # python -m rccascade "$KIND" ... : checked via diag.txt
            argv[0] = "batch-check"
        parser.parse_args(argv)
        n += 1
    assert n > 0, script


def test_diag_script_commands_exist_in_the_cli():
    parser = build_parser()
    for kind, ds, det, vlm, view in jobs("diag.txt"):
        parser.parse_args([kind, "--dataset", ds, "--detector", det, "--vlm", vlm, "--view", view])
    for ds, det in jobs("equiv.txt"):
        parser.parse_args(["bench-equiv", "--dataset", ds, "--detector", det])


def test_freezing_works_with_the_real_configs_and_covers_every_dataset(tmp_path, monkeypatch):
    from rccascade.cli import main
    from rccascade.utils import dataset_config, vlm_config
    from rccascade.vlm import frozen
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.delenv("RCC_ALLOW_UNFROZEN", raising=False)
    monkeypatch.delenv("RCC_FROZEN_PATH", raising=False)
    main(["freeze-prompts"])
    doc = frozen.load_frozen()
    assert set(doc["datasets"]) == DATASETS and len(doc["hash"]) == 64
    for name in DATASETS:
        assert frozen.check_for_scoring(dataset_config(name), vlm_config())["hash"] == doc["hash"]
    assert set(doc["spec"]["shared"]["models"]) == set(VLMS)
    main(["freeze-prompts"])                                            # idempotent
    main(["verifier-report"])                                           # no scores yet: an empty report, no crash
