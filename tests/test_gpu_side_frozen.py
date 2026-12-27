"""Prompt freezing, det_val scoring path and no-answer share."""
import copy
import json

import pytest

import rccascade.detect.extract as ex
import rccascade.vlm.score as sc
from rccascade.utils import candidates_dir, read_table, work_root
from rccascade.vlm import frozen
from rccascade.vlm.frozen import FrozenPromptError
from test_gpu_side_helpers import DS_CFG, VCFG, FakeRunner, FakeVLM, make_dataset


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.delenv("RCC_ALLOW_UNFROZEN", raising=False)   # conftest allows it by default; these tests are about the gate
    monkeypatch.delenv("RCC_FROZEN_PATH", raising=False)
    make_dataset(tmp_path)
    monkeypatch.setattr(ex, "Runner", FakeRunner)
    monkeypatch.setattr(sc, "make_backend", lambda *a, **k: FakeVLM())
    ex.extract(DS_CFG, "fake", {"conf": 0.05, "batch": 8, "top_k": 30})
    return tmp_path


def test_freeze_hash_is_deterministic_and_covers_prompts():
    a = frozen.build_spec(VCFG, {"toy": DS_CFG})
    b = frozen.build_spec(copy.deepcopy(VCFG), {"toy": copy.deepcopy(DS_CFG)})
    assert frozen.hashes(a) == frozen.hashes(b)
    for change in (lambda v, d: d["vlm_prompts"]["alert"].update(question="Different?"),
                   lambda v, d: v["crop"].update(pad=2.0),
                   lambda v, d: v["models"]["fake"].update(chat_template_kwargs={"enable_thinking": False}),
                   lambda v, d: v["paraphrases"]["toy"]["alert"][0].update(question="x"),
                   lambda v, d: d.update(camera="other camera")):
        v, d = copy.deepcopy(VCFG), copy.deepcopy(DS_CFG)
        change(v, d)
        assert frozen.hashes(frozen.build_spec(v, {"toy": d}))["hash"] != frozen.hashes(a)["hash"]
    # batch size is not part of the hash (it does not change the prompt)
    v = copy.deepcopy(VCFG)
    v["models"]["fake"]["batch_size"] = 3
    assert frozen.hashes(frozen.build_spec(v, {"toy": DS_CFG}))["hash"] == frozen.hashes(a)["hash"]


def test_pool_scoring_refuses_without_frozen_file(env):
    with pytest.raises(FrozenPromptError, match="prompts_frozen.json"):
        sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG)
    assert not (work_root() / "vlm_scores").exists()      # refused before any scoring


def test_freeze_score_merge_load_roundtrip_and_guards(env):
    doc = frozen.freeze(VCFG, {"toy": DS_CFG})
    assert (work_root() / "prompts_frozen.json").exists() and len(doc["hash"]) == 64
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG)
    out = sc.split_scores_dir("toy", "fake", "fake", "crop_scene_def")
    meta = json.loads((out / "meta_shard000.json").read_text())
    assert meta["prompts_hash"] == doc["hash"] and meta["prompts_ds_hash"] == doc["datasets"]["toy"]
    sc.merge("toy", "fake", "fake", "crop_scene_def")
    assert json.loads((out / "scores_meta.json").read_text())["prompts_hash"] == doc["hash"]
    assert len(sc.load_scores("toy", "fake", "fake", "crop_scene_def")) > 0

    # a prompt edited after freezing is refused (scoring and re-freezing)
    changed = copy.deepcopy(DS_CFG)
    changed["vlm_prompts"]["alert"]["question"] = "Something else?"
    with pytest.raises(FrozenPromptError, match="prompts of dataset"):
        sc.score(changed, "fake", "fake", "crop", VCFG)
    with pytest.raises(FrozenPromptError, match="Something changed"):
        frozen.freeze(VCFG, {"toy": changed})
    v2 = copy.deepcopy(VCFG)
    v2["crop"]["pad"] = 3.0
    with pytest.raises(FrozenPromptError, match="crop"):
        sc.score(DS_CFG, "fake", "fake", "crop", v2)

    # evaluation refuses scores made under another hash, and a tampered frozen file
    (out / "scores_meta.json").write_text(json.dumps({"prompts_hash": "0" * 64}))
    with pytest.raises(FrozenPromptError, match="refusing to evaluate"):
        sc.load_scores("toy", "fake", "fake", "crop_scene_def")
    p = work_root() / "prompts_frozen.json"
    d = json.loads(p.read_text())
    d["spec"]["shared"]["crop"]["pad"] = 9
    p.write_text(json.dumps(d))
    with pytest.raises(FrozenPromptError, match="edited after freezing"):
        frozen.load_frozen()


def test_freeze_refuses_after_pool_scoring_without_file(env, monkeypatch):
    monkeypatch.setenv("RCC_ALLOW_UNFROZEN", "1")
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG)           # a throw-away unfrozen run
    monkeypatch.delenv("RCC_ALLOW_UNFROZEN")
    with pytest.raises(FrozenPromptError, match="already been scored"):
        frozen.freeze(VCFG, {"toy": DS_CFG})
    frozen.freeze(VCFG, {"toy": DS_CFG}, force=True)                  # explicit override is possible


def test_unfrozen_run_records_unfrozen_and_evaluation_accepts_only_with_flag(env, monkeypatch):
    monkeypatch.setenv("RCC_ALLOW_UNFROZEN", "1")
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG)
    sc.merge("toy", "fake", "fake", "crop_scene_def")
    out = sc.split_scores_dir("toy", "fake", "fake", "crop_scene_def")
    assert json.loads((out / "scores_meta.json").read_text())["prompts_hash"] == "unfrozen"
    monkeypatch.delenv("RCC_ALLOW_UNFROZEN")
    frozen.freeze(VCFG, {"toy": DS_CFG}, force=True)
    with pytest.raises(FrozenPromptError):
        sc.load_scores("toy", "fake", "fake", "crop_scene_def")


def test_det_val_path_is_separate_and_needs_no_frozen_file(env):
    ex.extract(DS_CFG, "fake", {"conf": 0.05, "batch": 8, "top_k": 30}, splits=("det_val",))
    pool = read_table(candidates_dir("toy", "fake") / "candidates.parquet")
    dv = read_table(candidates_dir("toy", "fake") / "candidates_det_val.parquet")
    assert set(pool.split) == {"pool"} and set(dv.split) == {"det_val"}      # the pool file was not overwritten
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG, splits=("det_val",))   # no prompts_frozen.json
    path = sc.merge("toy", "fake", "fake", "crop_scene_def", splits=("det_val",))
    assert "vlm_scores_det_val" in str(path)
    assert len(read_table(path)) == len(dv)
    assert not (work_root() / "vlm_scores").exists()                  # nothing touched the pool score folder
    meta = json.loads((path.parent / "scores_meta.json").read_text())
    assert meta["prompts_hash"] == "dev" and meta["splits"] == ["det_val"]


def test_no_answer_share_is_recorded(env, monkeypatch):
    monkeypatch.setattr(sc, "make_backend", lambda *a, **k: FakeVLM(nan_every=4))
    frozen.freeze(VCFG, {"toy": DS_CFG})
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG)
    out = sc.split_scores_dir("toy", "fake", "fake", "crop_scene_def")
    m = json.loads((out / "meta_shard000.json").read_text())
    assert m["missing_yes_no"] > 0 and abs(m["no_answer_share"] - m["missing_yes_no"] / m["scored"]) < 1e-12
    sc.merge("toy", "fake", "fake", "crop_scene_def")
    sm = json.loads((out / "scores_meta.json").read_text())
    assert 0.2 < sm["no_answer_share"] < 0.3 and sm["first_token_top10"]
    from rccascade.vlm.diagnostics import verifier_report
    df = verifier_report()
    assert len(df) == 1 and 0.2 < df.iloc[0].no_answer_share_meta < 0.3 and "auroc_vlm_p" in df.columns


def test_resume_with_a_different_hash_is_refused(env):
    frozen.freeze(VCFG, {"toy": DS_CFG})
    sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG, limit=5)
    out = sc.split_scores_dir("toy", "fake", "fake", "crop_scene_def")
    (out / "parts" / "HASH").write_text("f" * 64)
    with pytest.raises(FrozenPromptError, match="delete those parts"):
        sc.score(DS_CFG, "fake", "fake", "crop_scene_def", VCFG)
