"""Tests for the dataset converters and exporters on tiny fake datasets."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rccascade.data import cctv_gun, dfire, sh17
from rccascade.data.export import assign_export_names, export_coco, export_yolo
from rccascade.data.grouping import near_duplicate_clusters, phash, popcount64
from rccascade.data.prepare import carve_det_val, dedup_pool, map_split


def _img(path: Path, seed: int, size=(64, 48)):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)


# ------------------------------------------------------------------ SH17
def test_sh17_helmet_rule():
    heads = np.array([[10, 10, 30, 30], [100, 100, 120, 120]])
    helmets = np.array([[8, 2, 32, 22]])  # sits on the first head
    assert sh17.derive_helmet_labels(heads, helmets, 0.3).tolist() == [sh17.HEAD_HELMET, sh17.HEAD_NO_HELMET]
    assert sh17.derive_helmet_labels(heads, np.zeros((0, 4)), 0.3).tolist() == [0, 0]


def test_sh17_loader(tmp_path):
    root = tmp_path / "sh17"
    names = ["person", "head", "helmet"]
    (root).mkdir()
    (root / "names.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    _img(root / "images" / "a.jpg", 0, (100, 100))
    _img(root / "images" / "b.jpg", 1, (100, 100))
    (root / "labels").mkdir()
    # a: head with helmet; b: bare head
    (root / "labels" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n2 0.5 0.45 0.22 0.15\n0 0.5 0.6 0.4 0.8\n")
    (root / "labels" / "b.txt").write_text("1 0.3 0.3 0.2 0.2\n")
    (root / "train_files.txt").write_text("images/a.jpg\n")
    (root / "val_files.txt").write_text("b.jpg\n")
    frames = sh17.load({"root": str(root), "names_yaml": str(root / "names.yaml")})
    by = {f["frame_id"]: f for f in frames}
    assert by["sh17/a"]["orig_split"] == "train" and by["sh17/b"]["orig_split"] == "val"
    assert [b[4] for b in by["sh17/a"]["boxes"]] == [sh17.HEAD_HELMET]
    assert [b[4] for b in by["sh17/b"]["boxes"]] == [sh17.HEAD_NO_HELMET]
    assert by["sh17/b"]["boxes"][0][:4] == pytest.approx([20, 20, 40, 40])


# ------------------------------------------------------------------ D-Fire
def test_dfire_class_map_inference():
    from collections import Counter
    assert dfire.infer_class_map(Counter({0: 11865, 1: 14692})) == {"fire": 1, "smoke": 0}
    assert dfire.infer_class_map(Counter({0: 14692, 1: 11865})) == {"fire": 0, "smoke": 1}


def test_dfire_loader(tmp_path):
    root = tmp_path / "dfire"
    for split, n in (("train", 3), ("test", 2)):
        for i in range(n):
            _img(root / split / "images" / f"{split}{i}.jpg", i)
            (root / split / "labels").mkdir(parents=True, exist_ok=True)
            (root / split / "labels" / f"{split}{i}.txt").write_text("1 0.5 0.5 0.5 0.5\n" if i else "")
    frames = dfire.load({"root": str(root), "class_map": {"fire": 1, "smoke": 0}})
    assert len(frames) == 5
    assert {f["orig_split"] for f in frames} == {"train", "test"}
    assert all(b[4] == 0 for f in frames for b in f["boxes"])  # raw 1 = fire -> output 0


# ------------------------------------------------------------------ CCTV-Gun
def test_cctv_gun_loader(tmp_path):
    root = tmp_path / "data"
    for src in ("mgd", "ucf"):
        _img(root / src / "images" / f"{src}_cam_001.jpg", 0)
        coco = {"images": [{"id": 7, "file_name": f"{src}_cam_001.jpg", "width": 64, "height": 48}],
                "annotations": [{"id": 1, "image_id": 7, "category_id": 2, "bbox": [1, 2, 10, 5]},
                                {"id": 2, "image_id": 7, "category_id": 1, "bbox": [0, 0, 30, 40]}],
                "categories": [{"id": 1, "name": "Person"}, {"id": 2, "name": "Handgun"}]}
        for sp in ("train", "all"):
            d = root / src / "annotation_detection"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"annotations_{sp}.json").write_text(json.dumps(coco))
    cfg = {"root": str(root), "split_map": {"mgd": {"train": "train"}, "ucf": {"all": "pool"}},
           "domain": {"mgd": "source", "ucf": "target"}}
    frames = cctv_gun.load(cfg)
    assert len(frames) == 2
    f = [x for x in frames if x["source"] == "ucf"][0]
    assert f["domain"] == "target" and map_split(cfg, f) == "pool"
    assert sorted(b[4] for b in f["boxes"]) == [0, 1]
    gun = [b for b in f["boxes"] if b[4] == 0][0]
    assert gun[:4] == [1, 2, 11, 7]


# ------------------------------------------------------------------ grouping
def test_phash_and_clusters(tmp_path):
    _img(tmp_path / "a.png", 0)
    Image.open(tmp_path / "a.png").save(tmp_path / "a_copy.jpg", quality=95)
    _img(tmp_path / "b.png", 99)
    h = np.array([phash(tmp_path / n) for n in ("a.png", "a_copy.jpg", "b.png")], dtype=np.uint64)
    labels = near_duplicate_clusters(h, 4)
    assert labels[0] == labels[1] != labels[2]


def test_multi_index_matches_brute_force():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 2**63, 40, dtype=np.uint64)
    flips = np.array([np.uint64(1) << np.uint64(b) for b in rng.integers(0, 64, 40)], dtype=np.uint64)
    h = np.concatenate([base, base ^ flips])
    labels = near_duplicate_clusters(h, 3)
    for i in range(len(h)):
        for j in range(len(h)):
            if popcount64(np.array([h[i] ^ h[j]]))[0] <= 3:
                assert labels[i] == labels[j]


# ------------------------------------------------------------------ splits and exports
def _frames(tmp_path, n=10):
    out = []
    for i in range(n):
        p = tmp_path / "raw" / f"img{i}.jpg"
        _img(p, i)
        out.append({"frame_id": f"s/img{i}", "image": str(p), "width": 64, "height": 48, "source": "s",
                    "orig_split": "train", "split": "train" if i < 6 else "pool", "group": f"g{i // 2}",
                    "dup_cluster": i // 2, "boxes": [[2.0, 3.0, 20.0, 30.0, i % 2]]})
    return out


def test_carve_and_dedup(tmp_path):
    frames = _frames(tmp_path)
    carve_det_val(frames, 0.3, seed=0)
    dv = [f for f in frames if f["split"] == "det_val"]
    assert dv and len({f["group"] for f in dv}) * 2 == len(dv)  # whole groups move
    dedup_pool(frames, seed=0)
    assert sum(f["split"] == "pool" for f in frames) == 2 and sum(f["split"] == "pool_dup" for f in frames) == 2


def test_exports(tmp_path):
    frames = _frames(tmp_path)
    frames[0]["split"] = "det_val"
    assign_export_names(frames)
    data_yaml = export_yolo(frames, ["a", "b"], tmp_path / "yolo", "copy")
    assert data_yaml.exists()
    lab = (tmp_path / "yolo" / "labels" / "train" / "s__img1.txt").read_text().split()
    assert lab[0] == "1" and float(lab[1]) == pytest.approx(11 / 64, abs=1e-5)
    export_coco(frames, ["a", "b"], tmp_path / "coco", "copy")
    coco = json.loads((tmp_path / "coco" / "test" / "_annotations.coco.json").read_text())
    assert len(coco["images"]) == 4 and coco["annotations"][0]["bbox"] == [2.0, 3.0, 18.0, 27.0]
    assert (tmp_path / "coco" / "valid" / "s__img0.jpg").exists()
