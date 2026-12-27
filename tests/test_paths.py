"""Run bookkeeping: results tags for non-default configs, weight lookup, per-dataset n fallback."""
import os

import pandas as pd

from rccascade.utils import (experiment_tag, resolve_weights, results_dir, results_root, weights_dir, work_root,
                             working_dir)


def test_experiment_tag():
    assert experiment_tag(None, {}) is None
    assert experiment_tag("configs/experiment.yaml", {}) is None
    assert experiment_tag("configs/experiment_group.yaml", {}) == "group"
    assert experiment_tag("configs/my_run.yaml", {}) == "my_run"
    assert experiment_tag("configs/experiment.yaml", {"results_tag": "iou03"}) == "iou03"
    assert experiment_tag("configs/custom.yaml", {"results_tag": None}) is None


def test_results_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))
    assert results_root() == tmp_path / "results"
    assert results_dir("a", "b", "c", "d", "group") == tmp_path / "results_group" / "a" / "b" / "c" / "d"


def test_weights_lookup_and_working_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORK_ROOT", "work")  # relative on purpose: must still resolve to an absolute path
    assert work_root().is_absolute()
    assert resolve_weights("yolo26s.pt") == "yolo26s.pt"  # not downloaded yet: left to the library
    weights_dir().mkdir(parents=True)
    (weights_dir() / "yolo26s.pt").write_bytes(b"x")
    assert resolve_weights("yolo26s.pt") == str(weights_dir() / "yolo26s.pt")
    assert resolve_weights("/abs/best.pt") == "/abs/best.pt"
    before = os.getcwd()
    with working_dir(weights_dir()):
        assert os.path.exists("yolo26s.pt")
    assert os.getcwd() == before


def test_ncal_fallback():
    from rccascade.eval.plots import _ncal_for
    d = pd.DataFrame({"n_cal_target": [250, 500, 250, 500]})
    assert _ncal_for(d, 1000) == 500 and _ncal_for(d, 500) == 500 and _ncal_for(d, 100) == 250
