"""Extraction details (candidate rule, YOLO head switch and probe, manifest group columns, per-class counts, seeding,
training wrappers with fake libraries) and one end-to-end synthetic run: prepare-like manifest -> extract -> score ->
evaluate (clip-level analysis, per-class risks) -> report. Fake detector and VLM; no GPU."""
import base64
import io
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import rccascade.detect.extract as ex
import rccascade.vlm.score as sc
from rccascade.data.manifest import write_manifest
from rccascade.utils import (candidates_dir, dataset_dir, detector_dir, read_table, results_dir, save_json, table_exists, work_root)
from test_gpu_side_helpers import DS_CFG, FakeRunner, make_dataset

EX_CFG = {"conf": 0.05, "batch": 8, "top_k": 30}


# ------------------------------------------------------------------ candidate rule
def test_candidates_from_pred_applies_class_filter_conf_nms_and_top_k():
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60], [0, 0, 10, 10], [70, 70, 80, 80], [5, 5, 9, 9]], float)
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.02, 0.5])
    c = np.array([0, 0, 0, 1, 0, 2])
    kb, ks, kc = ex.candidates_from_pred(b, s, c, {0, 1}, conf=0.05, cand_nms=0.7, top_k=30)
    # class 2 dropped, 0.02 below conf, the 0.8 box suppressed by the 0.9 box (same class), the class-1 twin kept
    assert ks.tolist() == [0.9, 0.7, 0.6] and kc.tolist() == [0, 0, 1]
    assert ex.candidates_from_pred(b, s, c, {0, 1}, 0.05, 0.7, top_k=2)[1].tolist() == [0.9, 0.7]
    e = ex.candidates_from_pred(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), {0}, 0.05, 0.7, 30)
    assert len(e[0]) == len(e[1]) == len(e[2]) == 0


# ------------------------------------------------------------------ YOLO head switch and probe
class _Head:
    def __init__(self, end2end=True):
        self.end2end, self.max_det, self.one2one_cv2 = end2end, 300, object()


class _Model:
    def __init__(self, head, nms_applied):
        self.model = types.SimpleNamespace(model=[object(), head])
        self.nms_applied = nms_applied

    def predict(self, source, conf, iou, **kw):
        n = 5 if (iou >= 1.0 or not self.nms_applied) else 3
        return [types.SimpleNamespace(boxes=list(range(n))) for _ in source]


def test_describe_set_and_probe_yolo_head():
    m = _Model(_Head(True), nms_applied=False)
    d = ex.describe_yolo_head(m)
    assert d["head_class"] == "_Head" and d["end2end"] is True and d["has_one2one_branch"] and d["head_max_det"] == 300
    assert ex.describe_yolo_head(object())["error"].startswith("could not inspect")
    ex.set_yolo_end2end(m, None)
    assert m.model.model[-1].end2end is True
    ex.set_yolo_end2end(m, False)
    assert m.model.model[-1].end2end is False
    with pytest.raises(RuntimeError, match="no 'end2end' switch"):
        ex.set_yolo_end2end(types.SimpleNamespace(model=types.SimpleNamespace(model=[object()])), True)
    nms_free = ex.probe_yolo_head(_Model(_Head(), nms_applied=False), ["a", "b"], "0")
    assert nms_free["nms_applied_by_head"] is False and nms_free["frames_where_iou_matters"] == 0
    with_nms = ex.probe_yolo_head(_Model(_Head(False), nms_applied=True), ["a", "b"], "0")
    assert with_nms["nms_applied_by_head"] is True and with_nms["mean_dets_iou0.7"] == 3 and with_nms["mean_dets_iou1.0"] == 5


# ------------------------------------------------------------------ manifest columns and class counts in frames.parquet
def _manifest_fixture(tmp_path, n=40):
    rng = np.random.default_rng(1)
    frames = []
    for i in range(n):
        p = tmp_path / "img" / f"{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(p)
        boxes = [[10.0, 10.0, 50.0, 60.0, 0]] * (i % 3 > 0) + [[60.0, 60.0, 90.0, 100.0, 1]] * (i % 2) + [[90.0, 20.0, 130.0, 80.0, 2]]
        frames.append({"frame_id": f"toy/{i}", "image": str(p), "width": 160, "height": 120, "source": "toy",
                       "split": "pool", "group": f"v{i // 4}", "domain": "source", "dup_cluster": 100 + i,
                       "video_key": f"v{i // 4}" if i < 32 else f"frame:toy/{i}", "has_video_key": i < 32,
                       "scene_key": f"s{i // 10}", "has_scene_key": True, "coarse_group": f"c{i // 8}", "boxes": boxes})
    write_manifest(frames, dataset_dir("toy3")  / "manifest.jsonl")
    save_json({"family": "yolo", "weights": "none"}, detector_dir("toy3", "fake") / "detector.json")
    return frames


CFG3 = {"name": "toy3", "classes": ["fire", "smoke", "other"], "alert_classes": ["fire", "smoke"], "iou_match": 0.5}


def test_extract_joins_group_columns_and_writes_class_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    man = _manifest_fixture(tmp_path)

    class R(FakeRunner):
        def predict(self, paths, conf):
            return [(np.array([[10.0, 10.0, 50.0, 60.0]]), np.array([0.8]), np.array([0])) for _ in paths]

    monkeypatch.setattr(ex, "Runner", R)
    ex.extract(CFG3, "fake", EX_CFG)
    fr = read_table(candidates_dir("toy3", "fake") / "frames.parquet")
    cands = read_table(candidates_dir("toy3", "fake") / "candidates.parquet")
    for col in ("group", "video_key", "scene_key", "coarse_group", "has_video_key", "has_scene_key", "dup_cluster",
                "n_gt", "n_gt_c0", "n_gt_c1"):
        assert col in fr.columns, col
    assert "n_gt_c2" not in fr.columns                                    # only alert classes get a count
    assert fr.n_gt.tolist() == (fr.n_gt_c0 + fr.n_gt_c1).tolist()
    assert fr.n_gt_c0.tolist() == [int(i % 3 > 0) for i in range(40)] and fr.n_gt_c1.tolist() == [i % 2 for i in range(40)]
    assert fr.video_key.tolist() == [m["video_key"] for m in man] and fr.has_video_key.dtype == bool
    assert fr.has_video_key.sum() == 32 and fr.coarse_group.tolist() == [f"c{i // 8}" for i in range(40)]
    assert fr.scene_key.iloc[0] == "s0" and fr.dup_cluster.iloc[3] == 103
    assert "cls" in cands.columns and set(cands.cls) == {0}


def test_extract_with_an_old_manifest_uses_singleton_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    make_dataset(tmp_path, n=12, n_det_val=3)                             # no v1 columns in this manifest
    monkeypatch.setattr(ex, "Runner", FakeRunner)
    ex.extract(DS_CFG, "fake", EX_CFG)
    fr = read_table(candidates_dir("toy", "fake") / "frames.parquet")
    assert fr.video_key.tolist() == [f"frame:toy/{i}" for i in range(12)] and not fr.has_video_key.any()
    assert (fr.coarse_group == fr.group).all() and (fr.dup_cluster == np.arange(12)).all() and "n_gt_c0" in fr.columns


def test_empty_candidate_table_still_has_cls(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    make_dataset(tmp_path, n=6, n_det_val=0)

    class Empty(FakeRunner):
        def predict(self, paths, conf):
            return [(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)) for _ in paths]

    monkeypatch.setattr(ex, "Runner", Empty)
    ex.extract(DS_CFG, "fake", EX_CFG)
    cands = read_table(candidates_dir("toy", "fake") / "candidates.parquet")
    assert len(cands) == 0 and "cls" in cands.columns and "cand_id" in cands.columns


# ------------------------------------------------------------------ seeding and training wrappers
def test_seed_everything_sets_python_numpy_and_torch(monkeypatch):
    import random
    from rccascade.detect.train import seed_everything
    calls = {}
    fake = types.ModuleType("torch")
    fake.__version__ = "9.9"
    fake.manual_seed = lambda s: calls.setdefault("manual", s)
    fake.cuda = types.SimpleNamespace(is_available=lambda: True, manual_seed_all=lambda s: calls.setdefault("cuda", s))
    fake.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False, benchmark=True))
    fake.use_deterministic_algorithms = lambda flag, warn_only=False: calls.update(det=(flag, warn_only))
    monkeypatch.setitem(sys.modules, "torch", fake)
    st = seed_everything(7, True)
    assert st == {"seed": 7, "deterministic": True, "torch": "9.9"}
    assert calls == {"manual": 7, "cuda": 7, "det": (True, True)}
    assert fake.backends.cudnn.deterministic and not fake.backends.cudnn.benchmark
    a = (random.random(), np.random.rand())
    seed_everything(7, True)
    assert a == (random.random(), np.random.rand())
    calls.clear()
    seed_everything(3, False)
    assert "det" not in calls


def _fake_yolo_module(record):
    class YOLO:
        def __init__(self, w):
            self.w = w
            self.trainer = types.SimpleNamespace(best=None)

        def train(self, **kw):
            record.update(kw)
            from pathlib import Path
            best = Path(kw["project"]) / kw["name"] / "weights" / "best.pt"
            best.parent.mkdir(parents=True, exist_ok=True)
            best.write_text("w")
            self.trainer.best = best
    return types.SimpleNamespace(YOLO=YOLO)


def test_train_yolo_passes_seed_and_records_it(tmp_path, monkeypatch):
    from rccascade.detect.train import train
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    rec: dict = {}
    monkeypatch.setitem(sys.modules, "ultralytics", _fake_yolo_module(rec))
    det_cfg = {"family": "yolo", "weights": "yolo26s.pt", "train_args": {"epochs": 100, "seed": 2, "deterministic": True}}
    final = train(DS_CFG, "yolo26s-seed2", det_cfg, device="0", smoke=True)
    assert rec["seed"] == 2 and rec["deterministic"] is True and rec["epochs"] == 1 and rec["fraction"] == 0.05
    info = json.loads((detector_dir("toy", "yolo26s-seed2") / "detector.json").read_text())
    assert info["seeding"]["seed"] == 2 and info["seed_passed_to_trainer"] is True and info["smoke"] is True
    assert final.exists() and info["weights"] == str(final)


def test_train_rfdetr_falls_back_when_the_trainer_has_no_seed_argument(tmp_path, monkeypatch):
    from rccascade.detect.train import train
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    seen = []

    class RFDETRSmall:
        def train(self, **kw):
            seen.append(dict(kw))
            if "seed" in kw:
                raise TypeError("train() got an unexpected keyword argument 'seed'")
            from pathlib import Path
            (Path(kw["output_dir"])).mkdir(parents=True, exist_ok=True)
            (Path(kw["output_dir"]) / "checkpoint_best_total.pth").write_text("w")

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRSmall=RFDETRSmall))
    det_cfg = {"family": "rfdetr", "model_class": "RFDETRSmall",
               "train_args": {"epochs": 50, "seed": 0, "deterministic": True, "lr": 1e-4}}
    train(DS_CFG, "rfdetr-s", det_cfg, device="0")
    assert "deterministic" not in seen[0] and "seed" in seen[0] and "seed" not in seen[1]     # retried without seed
    info = json.loads((detector_dir("toy", "rfdetr-s") / "detector.json").read_text())
    assert info["seed_passed_to_trainer"] is False and info["seeding"]["seed"] == 0
    with pytest.raises(ValueError):
        train(DS_CFG, "x", {"family": "other"})


# ------------------------------------------------------------------ end to end
N_FRAMES, CLIP, N_DETVAL = 720, 6, 30


def _build_prepared_dataset(tmp_path):
    """What `rcc prepare` leaves behind: images with painted objects, a v1 manifest with clips as video keys,
    two alert classes (fire, smoke). True objects are bright squares; false candidates are dark spots."""
    rng = np.random.default_rng(5)
    frames = []
    for i in range(N_FRAMES + N_DETVAL):
        img = rng.integers(0, 90, (120, 160), dtype=np.uint8)
        boxes = []
        for _ in range(rng.poisson(0.9)):
            x, y = rng.integers(0, 120), rng.integers(0, 80)
            k = int(rng.integers(0, 2))
            img[y:y + 30, x:x + 30] = 255
            boxes.append([float(x), float(y), float(x + 30), float(y + 30), k])
        p = tmp_path / "img" / f"{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.stack([img] * 3, -1)).save(p)
        clip = i // CLIP
        frames.append({"frame_id": f"dfire/{i}", "image": str(p), "width": 160, "height": 120, "source": "dfire",
                       "split": "pool" if i < N_FRAMES else "det_val", "group": f"v{clip}", "domain": "source",
                       "dup_cluster": i, "video_key": f"v{clip}", "has_video_key": True, "scene_key": f"v{clip}",
                       "has_scene_key": True, "coarse_group": f"c{i // 12}", "boxes": boxes})
    write_manifest(frames, dataset_dir("dfire") / "manifest.jsonl")
    save_json({"family": "yolo", "weights": "none"}, detector_dir("dfire", "fake") / "detector.json")
    return frames


class PaintRunner:
    """Finds painted squares (score from Beta(5, 2)) plus random false boxes (score from Beta(1.5, 5))."""

    def __init__(self, info, ex_cfg, device="0", **kw):
        self.class_offset = 0
        self.man = None

    def predict(self, paths, conf):
        if self.man is None:
            from rccascade.data.manifest import read_manifest
            self.man = {f["image"]: f for f in read_manifest(dataset_dir("dfire") / "manifest.jsonl")}
        out = []
        for p in paths:
            fr = self.man[p]
            rng = np.random.default_rng(int(fr["frame_id"].split("/")[1]))
            b, s, c = [], [], []
            for x1, y1, x2, y2, k in fr["boxes"]:
                if rng.random() < 0.92:
                    b.append([x1 + rng.integers(-2, 3), y1 + rng.integers(-2, 3), x2, y2])
                    s.append(rng.beta(5, 2))
                    c.append(int(k))
            for _ in range(rng.poisson(1.6)):
                x, y = rng.integers(0, 120), rng.integers(0, 80)
                b.append([x, y, x + 30, y + 30])
                s.append(rng.beta(1.5, 5))
                c.append(int(rng.integers(0, 2)))
            out.append((np.array(b, float).reshape(-1, 4), np.array(s), np.array(c, int)))
        return out


class PaintVLM:
    """P(yes) from the share of bright pixels in the crop (first image): informative but not perfect."""
    uses_urls = True
    info = {"dtype": "fake"}

    def score(self, conversations):
        res = []
        for conv in conversations:
            url = conv[0]["content"][0]["image_url"]["url"]
            im = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("L"))
            p = float(np.clip(0.08 + 0.9 * (im > 200).mean() * 2.0, 0.0, 0.97))
            res.append({"p_yes": p, "lp_yes": float(np.log(p)), "lp_no": float(np.log(1 - p)), "top_token": "Yes" if p > .5 else "No"})
        return res


E2E_CFG = {"name": "dfire", "classes": ["fire", "smoke"], "alert_classes": ["fire", "smoke"], "iou_match": 0.5,
           "camera": "test", "vlm_prompts": {c: {"question": f"Is it {c}?", "definition": "A test object."} for c in ("fire", "smoke")}}
E2E_VCFG = {"models": {"fake": {"hf_id": "none", "backend": "vllm", "batch_size": 16}}, "crop": {}, "scene": {}, "seed": 0}
E2E_EXP = {
    "grid": {"tau": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], "tau_v": [0.2, 0.4, 0.6], "include_never": True},
    "targets": {"alpha": [0.3], "beta": [0.5], "delta": [0.1, 0.05]},
    "partitions": 2, "draws_per_partition": 2, "reservoir_fraction": 0.5, "calibration_sizes": [30, 50], "min_cal_units": 20,
    "max_cal_fraction": 0.8, "min_test_units": 30, "test_subsample": 40, "unit": "frame", "unit_by_dataset": {"dfire": "group"},
    "unit_sensitivity": ["dfire"], "pvalue": "hb", "seed": 0,
    "methods": ["det_f1", "det_ltt", "verify_all", "ours_bonf", "ours_pt", "ours_per_class", "fused_ltt"],
    "fixed_band": {"tau_lo": 0.3, "tau_hi": 0.6, "tau_v": 0.5}, "pareto_testing": {"opt_fraction": 0.3},
    "feasibility": {"alpha": [0.2, 0.3], "beta": [0.4, 0.5], "extra_sizes": []},
    "prevalence": {"fractions": [1.0, 0.1], "partitions": 1, "methods": ["det_ltt", "ours_bonf"]},
    "figures": {"alpha": 0.3, "beta": 0.5, "n_cal": 30, "delta": 0.1},
}


def test_end_to_end_prepare_extract_score_evaluate_report(tmp_path, monkeypatch):
    from rccascade.cli import main
    from rccascade.eval.run import load_tables, run
    from rccascade.vlm import frozen

    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.delenv("RCC_ALLOW_UNFROZEN", raising=False)          # run with the real prompt-freezing gate
    monkeypatch.delenv("RCC_FROZEN_PATH", raising=False)
    _build_prepared_dataset(tmp_path)
    monkeypatch.setattr(ex, "Runner", PaintRunner)
    monkeypatch.setattr(sc, "make_backend", lambda *a, **k: PaintVLM())

    # 1. extract (pool and the development split), 2. score det_val, freeze, score pool, merge
    ex.extract(E2E_CFG, "fake", EX_CFG)
    ex.extract(E2E_CFG, "fake", EX_CFG, splits=("det_val",))
    sc.score(E2E_CFG, "fake", "fake", "crop_scene_def", E2E_VCFG, splits=("det_val",))
    sc.merge("dfire", "fake", "fake", "crop_scene_def", splits=("det_val",))
    frozen.freeze(E2E_VCFG, {"dfire": E2E_CFG})
    sc.score(E2E_CFG, "fake", "fake", "crop_scene_def", E2E_VCFG)
    sc.merge("dfire", "fake", "fake", "crop_scene_def")

    fr = read_table(candidates_dir("dfire", "fake") / "frames.parquet")
    cands = read_table(candidates_dir("dfire", "fake") / "candidates.parquet")
    assert len(fr) == N_FRAMES and fr.video_key.nunique() == N_FRAMES // CLIP and {"n_gt_c0", "n_gt_c1"} <= set(fr.columns)
    assert set(cands.cls) == {0, 1} and cands.is_true.sum() > 100

    # 3. the loss tables see clips, per-class tables and group columns
    t = load_tables(E2E_CFG, "fake", "fake", "crop_scene_def", E2E_EXP)
    assert t.meta["unit"] == "group" and t.n_frames == N_FRAMES // CLIP and sorted(t.by_class) == [0, 1]
    assert t.meta["diagnostics"]["auroc_p"] > t.meta["diagnostics"]["auroc_s"] - 0.2 and t.meta["groups"] == N_FRAMES // CLIP

    # 4. evaluate
    run(E2E_CFG, "fake", "fake", "crop_scene_def", E2E_EXP)
    out = results_dir("dfire", "fake", "fake", "crop_scene_def")
    sp = read_table(out / "splits.parquet")
    assert {"ours_per_class", "ours_bonf", "ours_pt", "det_ltt"} <= set(sp.method)
    assert {"R_FA_c0", "R_FA_c1", "R_miss_c0", "R_miss_c1", "grp_fa_exceed", "n_test_groups"} <= set(sp.columns)
    assert sp.n_test_groups.max() <= N_FRAMES // CLIP and sp[sp.method == "ours_bonf"].R_FA_c0.notna().any()
    assert table_exists(out / "alt_unit_frame" / "splits.parquet") and (out / "feasibility.csv").exists()
    assert json.loads((out / "meta.json").read_text())["unit"] == "group"

    # 5. report
    rep = work_root() / "report"
    import yaml
    exp_path = tmp_path / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(E2E_EXP))
    main(["report", "--experiment", str(exp_path), "--out", str(rep), "--detector", "fake", "--vlm", "fake"])
    nums = json.loads((rep / "numbers.json").read_text())
    pd_ = nums["per_dataset"]["dfire"]
    assert pd_["pool"]["unit"] == "group" and "ours_bonf_violation_pct" in pd_
    assert "class_risk" in pd_ and set(pd_["class_risk"]["ours_bonf"]) == {"class_0", "class_1"}
    assert "group_risk" in pd_
    assert "ours_per_class_violation_pct" in pd_ and "ours_per_class" in set(sp.method)
    assert "class_0" in (rep / "table_class_risk.md").read_text() or "0" in (rep / "table_class_risk.md").read_text()
