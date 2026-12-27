"""Glue tests: extract -> score -> merge -> evaluate, with fake detector and VLM backends.

The real Ultralytics / RF-DETR / vLLM calls are replaced, so this checks the file formats and the
hand-offs between stages, not the models.
"""
import numpy as np
import pandas as pd
from PIL import Image

from rccascade.data.manifest import write_manifest
from rccascade.utils import candidates_dir, dataset_dir, detector_dir, read_table, save_json, table_exists, write_table

DS_CFG = {
    "name": "toy", "classes": ["alert", "other"], "alert_classes": ["alert"], "iou_match": 0.5,
    "camera": "test", "vlm_prompts": {"alert": {"question": "Is it an alert?", "definition": "A test object."}},
}
VCFG = {"models": {"fake": {"hf_id": "none", "backend": "vllm", "batch_size": 7}}, "crop": {}, "scene": {}}


def _make_dataset(tmp_path, n=60):
    rng = np.random.default_rng(0)
    frames = []
    for i in range(n):
        p = tmp_path / "img" / f"{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(p)
        boxes = [[10.0 + i % 5, 10.0, 50.0, 60.0, 0]] if i % 3 else []
        boxes.append([90.0, 20.0, 130.0, 80.0, 1])
        frames.append({"frame_id": f"toy/{i}", "image": str(p), "width": 160, "height": 120, "source": "toy",
                       "split": "pool", "group": f"g{i // 2}", "domain": "source" if i < 40 else "target",
                       "dup_cluster": i, "boxes": boxes})
    write_manifest(frames, dataset_dir("toy") / "manifest.jsonl")
    save_json({"family": "yolo", "weights": "none"}, detector_dir("toy", "fake") / "detector.json")
    return frames


class FakeRunner:
    """Predicts each alert box with a high score plus one false alert-class box per frame."""

    def __init__(self, info, ex_cfg, device="0"):
        self.class_offset = 0
        self.manifest = {}

    def predict(self, paths, conf):
        out = []
        for p in paths:
            i = int(p.rsplit("/", 1)[-1].split(".")[0])
            b, s, c = [[140.0, 90.0, 158.0, 118.0]], [0.3 + 0.01 * (i % 10)], [0]
            if i % 3:
                b.append([10.0 + i % 5, 10.0, 50.0, 60.0])
                s.append(0.5 + 0.005 * i)
                c.append(0)
            b.append([90.0, 20.0, 130.0, 80.0])  # 'other' class, must be ignored
            s.append(0.9)
            c.append(1)
            out.append((np.array(b), np.array(s), np.array(c)))
        return out


class FakeVLM:
    uses_urls = True

    def __init__(self, *a, **k):
        pass

    def score(self, conversations):
        assert all(c[0]["content"][-1]["type"] == "text" for c in conversations)
        n_img = [sum(x["type"] == "image_url" for x in c[0]["content"]) for c in conversations]
        assert set(n_img) <= {1, 2}
        return [{"p_yes": 0.5, "lp_yes": -0.69, "lp_no": -0.69, "top_token": "Yes"} for _ in conversations]


def test_table_io_roundtrip(tmp_path, monkeypatch):
    df = pd.DataFrame({"a": [1, 2]})
    out = write_table(df, tmp_path / "x.parquet")
    assert table_exists(tmp_path / "x.parquet") and table_exists(out)
    assert read_table(out).a.tolist() == [1, 2] and read_table(tmp_path / "x").a.tolist() == [1, 2]


def test_extract_score_evaluate(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    _make_dataset(tmp_path)
    import rccascade.detect.extract as ex
    import rccascade.vlm.score as sc
    monkeypatch.setattr(ex, "Runner", FakeRunner)
    ex.extract(DS_CFG, "fake", {"conf": 0.05, "batch": 8, "top_k": 30})

    cands = read_table(candidates_dir("toy", "fake") / "candidates.parquet")
    frames = read_table(candidates_dir("toy", "fake") / "frames.parquet")
    assert len(frames) == 60 and set(cands.cls) == {0}
    assert cands.is_true.sum() == frames.n_gt.sum() == 40  # every alert object found once
    assert (~cands.is_true).sum() == 60

    # VLM scores: per-candidate p_yes follows truth, so the cascade has something to calibrate
    monkeypatch.setattr(sc, "make_backend", lambda *a, **k: FakeVLM())
    for shard in (0, 1):
        sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG, shard=shard, num_shards=2)
    sc.score(DS_CFG, "fake", "fake", "crop", VCFG)  # crop-only view sends one image
    path = sc.merge("toy", "fake", "fake", "crop_scene_def")
    scores = read_table(path)
    assert sorted(scores.cand_id) == sorted(cands.cand_id)
    # resume: a second call scores nothing new
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG, shard=0, num_shards=2)
    assert len(read_table(sc.merge("toy", "fake", "fake", "crop_scene_def"))) == len(cands)

    from rccascade.eval.run import load_tables, evaluate_tables
    exp = {"grid": {"tau": [0.2, 0.4, 0.6], "tau_v": [0.4, 0.6]}, "targets": {"alpha": [0.3], "beta": [None], "delta": 0.2},
           "calibration_sizes": [20], "n_splits": 3, "min_test_units": 10, "seed": 0,
           "methods": ["det_f1", "det_ltt", "ours_bonf", "ours_pt"]}
    t = load_tables(DS_CFG, "fake", "fake", "crop_scene_def", exp)
    assert t.n_frames == 60 and t.meta["recall_ceiling"] == 1.0
    df = evaluate_tables(t, exp, tag={"dataset": "toy"})
    assert len(df) == 3 * 4 and set(df.method) == {"det_f1", "det_ltt", "ours_bonf", "ours_pt"}

    # IoU sensitivity: re-matching at the extraction threshold reproduces the labels; an impossible
    # threshold makes every candidate false, and load_tables applies the override from the config
    from rccascade.detect.extract import rematch
    pool = cands[cands.split == "pool"].reset_index(drop=True)
    same = rematch(pool, "toy", 0.5)
    assert (same.is_true.values == pool.is_true.values).all() and (same.gt_idx.values == pool.gt_idx.values).all()
    assert rematch(pool, "toy", 1.01).is_true.sum() == 0
    t_none = load_tables(DS_CFG, "fake", "fake", "crop_scene_def", {**exp, "iou_match": 1.01})
    assert t_none.meta["recall_ceiling"] == 0.0 and t_none.meta["iou_match_override"] == 1.01
