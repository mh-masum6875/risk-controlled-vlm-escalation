"""Groups, cluster guard, leakage filter and head audit on tiny fixtures."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from rccascade.data.audit import (audit_heads, audit_heads_score, cohen_kappa, sample_heads, wilson)
from rccascade.data.grouping import (assign_groups, cluster_size_stats, near_duplicate_clusters,
                                     split_oversized_clusters)
from rccascade.data.manifest import read_manifest, write_manifest
from rccascade.data.prepare import flag_training_leakage, prepare

ROOT = Path(__file__).resolve().parents[1]


def _pattern(path: Path, seed: int, size=(96, 64)):
    """Smooth random image: distinct seeds give clearly different pHashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(small).resize(size, Image.BICUBIC).save(path, quality=100) if path.suffix == ".jpg" else \
        Image.fromarray(small).resize(size, Image.BICUBIC).save(path)


def _copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


# ------------------------------------------------------------------ cluster guard
def _chain_hashes():
    rng = np.random.default_rng(0)
    base = int(rng.integers(0, 2**62))
    chain = []
    for k in range(11):  # consecutive members differ by 3 bits: one cluster at distance 4, singletons at 2
        mask = (1 << (3 * k)) - 1
        chain.append(base ^ mask)
    tight = [int(rng.integers(0, 2**62))] * 4  # four identical hashes: below the guard
    rest = [int(x) for x in rng.integers(0, 2**63, 300, dtype=np.uint64)]
    return np.array(chain + tight + rest, dtype=np.uint64)


def test_cluster_guard_splits_only_oversized_clusters():
    h = _chain_hashes()
    invalid = np.zeros(len(h), bool)
    labels = near_duplicate_clusters(h, 4, invalid)
    assert len(set(labels[:11].tolist())) == 1  # chain merged transitively
    pool = np.ones(len(h), bool)
    new, st = split_oversized_clusters(h, invalid, labels, pool, fraction=0.01, min_size=5, split_dist=2)
    assert st["threshold"] == pytest.approx(5.0) and st["n_split"] == 1
    assert st["before"]["max"] == 11 and st["after"]["max"] <= 4
    assert len(set(new[:11].tolist())) == 11          # chain broken into singletons at distance 2
    assert len(set(new[11:15].tolist())) == 1          # the 4 identical hashes stay together
    assert new[15:].tolist() == labels[15:].tolist()   # untouched clusters keep their ids


def test_cluster_guard_uses_pool_counts_only():
    h = _chain_hashes()
    invalid = np.zeros(len(h), bool)
    labels = near_duplicate_clusters(h, 4, invalid)
    pool = np.ones(len(h), bool)
    pool[:8] = False  # only 3 chain members are in the pool: below threshold, no split
    new, st = split_oversized_clusters(h, invalid, labels, pool, 0.01, 5, 2)
    assert st["n_split"] == 0 and new.tolist() == labels.tolist()
    assert cluster_size_stats(labels, pool)["max"] == 4


# ------------------------------------------------------------------ group columns
def test_assign_groups_columns(tmp_path):
    frames = []
    def add(name, seed, source="ucf", copy_of=None):
        p = tmp_path / source / f"{name}.jpg"
        if copy_of is None:
            _pattern(p, seed)
        else:
            _copy(tmp_path / source / f"{copy_of}.jpg", p)
        frames.append({"frame_id": f"{source}/{name}", "image": str(p), "source": source, "split": "pool"})
    add("vidA_001", 1); add("vidA_002", 2); add("vidB_001", 3); add("vidB_002", 4, copy_of="vidB_001")
    add("vidC_001", 5); add("vidD_001", 6); add("vidE_001", 7)
    for k in range(6):  # enough other videos that no key exceeds 20 percent of the source
        add(f"vidF{k}_001", 40 + k)
    add("x1", 8, source="dfire"); add("x2", 9, source="dfire")
    cfg = {"grouping": {"regex": {"ucf": r"^(?P<g>.+?)[_-]?\d+$"}, "scene_regex": {}, "cluster_guard_min_size": 50}}
    assign_groups(frames, cfg, workers=1)
    by = {f["frame_id"].split("/")[1]: f for f in frames}
    for f in frames:
        for col in ("video_key", "scene_key", "coarse_group", "group", "dup_cluster", "phash", "has_video_key", "has_scene_key"):
            assert col in f and f[col] not in ("", None)
    assert by["vidA_001"]["video_key"] == by["vidA_002"]["video_key"] == "ucf:vidA"
    assert by["vidA_001"]["group"] == by["vidA_002"]["group"]          # video key unions the group
    assert by["vidA_001"]["group"] != by["vidC_001"]["group"]
    assert by["vidB_001"]["coarse_group"] == by["vidB_002"]["coarse_group"]  # identical copy
    assert by["vidB_001"]["dup_cluster"] == by["vidB_002"]["dup_cluster"]
    assert by["vidA_001"]["scene_key"] == by["vidA_001"]["video_key"]  # scene falls back to the video key
    assert by["x1"]["has_video_key"] is False and by["x1"]["video_key"] == "frame:dfire/x1"
    assert by["x1"]["scene_key"] != by["x2"]["scene_key"] and by["x1"]["has_scene_key"] is False


def test_regex_guard_ignores_degenerate_pattern(tmp_path):
    frames = []
    for i in range(5):
        p = tmp_path / f"a{i}.jpg"
        _pattern(p, i + 20)
        frames.append({"frame_id": f"s/a{i}", "image": str(p), "source": "s", "split": "pool"})
    # every file name maps to the same scene key: more than 20 percent in one key, so the pattern is ignored
    st = assign_groups(frames, {"grouping": {"scene_regex": {"s": r"^(?P<g>a)\d+$"}}}, workers=1)
    assert st["scene_keys"]["s"]["ignored"] is True
    assert all(not f["has_scene_key"] for f in frames)


# ------------------------------------------------------------------ leakage filter
def test_flag_training_leakage_threshold():
    base = 0x0F0F0F0F0F0F0F0F
    def fr(split, h):
        return {"split": split, "phash": f"{h:016x}"}
    frames = [fr("train", base), fr("pool", base ^ 0b111), fr("pool", base ^ 0b11111), fr("pool", base ^ 0xFFFF),
              fr("det_val", base)]
    flag_training_leakage(frames, 4)
    assert [f["leak_dist"] for f in frames[1:4]] == [3, 5, 16]
    assert [f["leaks_train"] for f in frames[1:4]] == [True, False, False]
    assert frames[0]["leaks_train"] is False and frames[4]["leaks_train"] is False  # only pool frames are flagged


def _dfire_fixture(tmp_path):
    root = tmp_path / "dfire"
    def put(split, name, seed=None, copy_of=None):
        p = root / split / "images" / f"{name}.jpg"
        if copy_of:
            _copy(root / copy_of[0] / "images" / f"{copy_of[1]}.jpg", p)
        else:
            _pattern(p, seed)
        lab = root / split / "labels"
        lab.mkdir(parents=True, exist_ok=True)
        (lab / f"{name}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    for i in range(4):
        put("train", f"tr{i}", 100 + i)
    put("val", "va0", 200)
    put("test", "leak", copy_of=("train", "tr0"))   # near-duplicate of a training frame
    put("test", "uniq1", 301)
    put("test", "uniq2", 302)
    put("test", "dupA", 303)
    put("test", "dupB", copy_of=("test", "dupA"))   # duplicate inside the pool
    return root


def _cfg(root, name):
    return {"name": name, "loader": "dfire", "root": str(root), "class_map": {"fire": 0, "smoke": 1},
            "classes": ["fire", "smoke"], "alert_classes": ["fire", "smoke"],
            "split_map": {"train": "train", "val": "det_val", "test": "pool"}, "det_val_fraction": 0.0,
            "pool_dedup": True, "seed": 0,
            "grouping": {"phash": True, "max_hamming": 4, "coarse_hamming": 10, "cluster_guard_min_size": 50}}


def test_prepare_leakage_filter_and_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    root = _dfire_fixture(tmp_path)
    s = prepare(_cfg(root, "dfire_t1"), workers=1, skip_export=True)
    man = {f["frame_id"]: f for f in read_manifest(tmp_path / "work" / "datasets" / "dfire_t1" / "manifest.jsonl")}
    assert man["dfire/leak"]["split"] == "pool_leak" and man["dfire/leak"]["leaks_train"] is True
    assert man["dfire/leak"]["split_unfiltered"] == "pool"        # the unfiltered version is reconstructable
    assert man["dfire/uniq1"]["split"] == "pool" and man["dfire/uniq1"]["leak_dist"] > 4
    assert {man["dfire/dupA"]["split"], man["dfire/dupB"]["split"]} == {"pool", "pool_dup"}
    # summary keys and counts
    assert s["leakage"]["n_leaking"] == 1 and s["leakage"]["removed"] == 1 and s["leakage"]["filter_applied"] is True
    assert s["leakage"]["pool_mapped"] == 5 and s["leakage"]["fraction_leaking"] == pytest.approx(0.2)
    assert s["dedup"]["removed"] == 1 and s["dedup"]["fraction_removed"] == pytest.approx(1 / 4)
    assert s["dedup"]["pool_final"] == 3 and s["dedup"]["pool_final_unfiltered"] == 4
    assert s["dedup"]["removed_unfiltered"] == 1
    assert s["groups"]["pool"]["frames"] == 3 and s["groups"]["pool_unfiltered"]["frames"] == 4
    for k in ("video_keys", "scene_keys", "fine_groups", "dup_clusters", "coarse_groups"):
        assert k in s["groups"]["pool"]
    assert "max" in s["cluster_stats"]["fine"]["before"] and "p99" in s["cluster_stats"]["coarse"]["after"]
    on_disk = json.loads((tmp_path / "work" / "datasets" / "dfire_t1" / "summary.json").read_text())
    assert on_disk["leakage"]["n_leaking"] == 1


def test_prepare_unfiltered_flag_keeps_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    root = _dfire_fixture(tmp_path)
    s = prepare(_cfg(root, "dfire_t2"), workers=1, skip_export=True, leakage_filter=False)
    man = {f["frame_id"]: f for f in read_manifest(tmp_path / "work" / "datasets" / "dfire_t2" / "manifest.jsonl")}
    assert man["dfire/leak"]["leaks_train"] is True and man["dfire/leak"]["split"] == "pool"
    assert s["leakage"]["filter_applied"] is False and s["leakage"]["removed"] == 0 and s["leakage"]["n_leaking"] == 1
    assert s["dedup"]["pool_final"] == s["dedup"]["pool_final_unfiltered"] == 4


# ------------------------------------------------------------------ dataset configs
def _load(name):
    return yaml.safe_load((ROOT / "configs" / "datasets" / f"{name}.yaml").read_text())


def test_loso_configs_agree_in_structure():
    shift = _load("cctv_gun_shift")
    for held in ("usrt", "ucf"):
        c = _load(f"cctv_gun_shift_loso_{held}")
        assert c["name"] == f"cctv_gun_shift_loso_{held}"
        assert set(c) == set(shift) and set(c["grouping"]) == set(shift["grouping"])
        assert c["domain"][held] == "target" and sum(v == "target" for v in c["domain"].values()) == 1
        assert c["split_map"][held] == {"all": "pool"}
        for s in set(c["split_map"]) - {held}:
            assert c["split_map"][s] == {"train": "train", "val": "det_val", "test": "pool"}
            assert c["domain"][s] == "source"
    ucf = _load("cctv_gun_shift_loso_ucf")
    assert {k: v for k, v in ucf.items() if k != "name"} == {k: v for k, v in shift.items() if k != "name"}


def test_all_configs_have_grouping_keys():
    for p in (ROOT / "configs" / "datasets").glob("*.yaml"):
        g = yaml.safe_load(p.read_text())["grouping"]
        assert g["coarse_hamming"] == 10 and g["cluster_guard_fraction"] == 0.01 and g["cluster_guard_split"] == 2
        assert "scene_regex" in g


# ------------------------------------------------------------------ audit statistics
def test_wilson_and_kappa_known_values():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert cohen_kappa(list("yynn"), list("ynnn")) == pytest.approx(0.5)
    assert cohen_kappa(list("yynn"), list("yynn")) == pytest.approx(1.0)
    assert cohen_kappa(list("yn" * 5), list("ny" * 5)) == pytest.approx(-1.0)


def _head_manifest(tmp_path, monkeypatch, n=30):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    frames = []
    for i in range(n):
        p = tmp_path / "img" / f"f{i}.jpg"
        _pattern(p, i, (200, 120))
        frames.append({"frame_id": f"sh17/f{i}", "image": str(p), "split": "pool" if i < 20 else "pool_dup",
                       "boxes": [[10.0, 10.0, 50.0, 50.0, i % 2], [100.0, 20.0, 140.0, 60.0, 0]]})
    write_manifest(frames, tmp_path / "work" / "datasets" / "sh17" / "manifest.jsonl")
    return frames


def test_audit_sampling_restricted_to_pool(tmp_path, monkeypatch):
    frames = _head_manifest(tmp_path, monkeypatch)
    heads = sample_heads(frames, 5, seed=1)
    assert len(heads) == 10 and sum(h["rule"] == "no_helmet" for h in heads) == 5
    assert all(int(h["frame_id"].split("f")[-1]) < 20 for h in heads)  # pool_dup frames never sampled
    assert heads == sample_heads(frames, 5, seed=1)


def test_audit_files_and_score(tmp_path, monkeypatch):
    _head_manifest(tmp_path, monkeypatch)
    out = audit_heads("sh17", n_per_class=5, seed=3)
    for f in ("key.csv", "annotator_A.csv", "annotator_B.csv"):
        assert (out / f).exists()
    key = list(csv.DictReader(open(out / "key.csv")))
    a_rows = list(csv.DictReader(open(out / "annotator_A.csv")))
    b_rows = list(csv.DictReader(open(out / "annotator_B.csv")))
    assert len(key) == 10 and {r["item_id"] for r in a_rows} == {r["item_id"] for r in key}
    assert "rule" not in a_rows[0] and "frame_id" not in a_rows[0]   # annotators never see the rule label
    assert [r["item_id"] for r in a_rows] != [r["item_id"] for r in b_rows]  # independent order
    assert (out / "images" / "h0000.jpg").exists() and (out / "crops" / "h0000.jpg").exists()

    rule = {r["item_id"]: r["rule"] for r in key}
    nh = [i for i, r in rule.items() if r == "no_helmet"]
    hh = [i for i, r in rule.items() if r == "helmet"]
    flip = {"no_helmet": "helmet", "helmet": "no_helmet"}
    def fill(path, rows, wrong):
        for r in rows:
            r["judgement"] = flip[rule[r["item_id"]]] if r["item_id"] in wrong else rule[r["item_id"]]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fill(tmp_path / "a.csv", a_rows, wrong={nh[0]})                 # A disagrees with the rule on one no_helmet head
    fill(tmp_path / "b.csv", b_rows, wrong={nh[0], nh[1], hh[0]})   # B on two no_helmet heads and one helmet head
    res = audit_heads_score(out / "key.csv", tmp_path / "a.csv", tmp_path / "b.csv")
    assert res["annotator_a"]["no_helmet"]["agree"] == 4 and res["annotator_a"]["no_helmet"]["n"] == 5
    assert res["annotator_a"]["helmet"]["rate"] == 1.0
    assert res["annotator_b"]["no_helmet"]["agree"] == 3 and res["annotator_b"]["helmet"]["agree"] == 4
    lo, hi = wilson(4, 5)
    assert res["annotator_a"]["no_helmet"]["wilson95"] == pytest.approx([lo, hi])
    # a and b differ on nh[1] and hh[0]: 8 of 10 raw agreement
    assert res["raw_agreement_a_vs_b"] == pytest.approx(0.8)
    assert res["kappa_a_vs_b"] == pytest.approx(
        cohen_kappa([r for r in _col(tmp_path / "a.csv", sorted(rule))], [r for r in _col(tmp_path / "b.csv", sorted(rule))]))
    assert res["consensus"]["no_helmet"]["n_annotators_disagree"] == 1
    assert res["consensus"]["no_helmet"]["agree"] == 3   # nh[2..4]: both agree with the rule


def _col(path, ids):
    d = {r["item_id"]: r["judgement"] for r in csv.DictReader(open(path))}
    return [d[i] for i in ids]


def test_audit_score_unsure_and_bad_label(tmp_path):
    key = tmp_path / "key.csv"
    key.write_text("item_id,frame_id,box_idx,rule\nh1,f,0,no_helmet\nh2,f,1,helmet\n")
    a = tmp_path / "a.csv"; b = tmp_path / "b.csv"
    a.write_text("item_id,image,crop,judgement,note\nh1,,,unsure,\nh2,,,helmet,\n")
    b.write_text("item_id,image,crop,judgement,note\nh1,,,no_helmet,\nh2,,,helmet,\n")
    res = audit_heads_score(key, a, b)
    assert res["annotator_a"]["no_helmet"]["agree"] == 0 and res["annotator_a"]["no_helmet"]["n_unsure"] == 1
    a.write_text("item_id,image,crop,judgement,note\nh1,,,yes,\n")
    with pytest.raises(ValueError):
        audit_heads_score(key, a, b)


def test_cli_audit_score_head_level(tmp_path):
    key = tmp_path / "key.csv"
    key.write_text("item_id,frame_id,box_idx,rule\nh1,f,0,no_helmet\nh2,f,1,helmet\n")
    j = "item_id,image,crop,judgement,note\nh1,,,no_helmet,\nh2,,,helmet,\n"
    (tmp_path / "a.csv").write_text(j); (tmp_path / "b.csv").write_text(j)
    r = subprocess.run([sys.executable, "-m", "rccascade", "audit-score", "--key", str(key), "--a", str(tmp_path / "a.csv"),
                        "--b", str(tmp_path / "b.csv")], capture_output=True, text=True, cwd=ROOT,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout[r.stdout.index("{\n"):])["kappa_a_vs_b"] == pytest.approx(1.0)
