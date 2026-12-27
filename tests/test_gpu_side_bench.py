"""Latency benchmark, backend equivalence, end-to-end alert latency, verifier diagnostics and the new commands,
all with fake detector and VLM backends (no GPU, no models). Timings of fakes are meaningless; these tests check
the protocol (what is sampled, what is inside the timed region, which files are written and read)."""
import json

import numpy as np
import pytest

import rccascade.bench.equiv as eqv
import rccascade.bench.latency as lat
import rccascade.detect.extract as ex
from rccascade.bench.e2e import bench_e2e, simulate_alert_latency
from rccascade.cli import build_parser
from rccascade.utils import candidates_dir, read_table, work_root
from rccascade.vlm import diagnostics as dg
from test_gpu_side_helpers import DS_CFG, VCFG, FakeRunner, FakeVLM, make_dataset

EX_CFG = {"conf": 0.05, "batch": 8, "top_k": 30, "candidate_nms_iou": 0.7, "imgsz": 640}
BENCH_VCFG = {**VCFG, "models": {"fake": {**VCFG["models"]["fake"], "hf_id": "none/fake"}}}


class ImageRunner:
    """Accepts PIL images or paths like the real Runner. Scores shifted by `shift` (an alternative backend)."""

    def __init__(self, info=None, ex_cfg=None, device="0", weights=None, rfdetr_optimize=None, shift=0.0):
        self.class_offset = 0
        self.weights = weights
        self.shift = shift or (0.003 if (weights or rfdetr_optimize) else 0.0)
        self.calls = []

    def predict(self, items, conf):
        self.calls.append(len(items))
        out = []
        for k, _ in enumerate(items):
            b = np.array([[10.0, 10.0, 50.0, 60.0], [140.0, 90.0, 158.0, 118.0]])
            s = np.array([0.55 + self.shift, 0.30 + self.shift])
            out.append((b, s, np.array([0, 0])))
        return out


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "work"))
    make_dataset(tmp_path)
    monkeypatch.setattr(ex, "Runner", FakeRunner)
    ex.extract(DS_CFG, "fake", EX_CFG)
    for mod in (lat, eqv):
        monkeypatch.setattr(mod, "vlm_config", lambda: BENCH_VCFG)
        monkeypatch.setattr(mod, "detectors_config", lambda: {"extract": EX_CFG})
    monkeypatch.setattr(lat, "Runner", ImageRunner)
    monkeypatch.setattr(eqv, "Runner", ImageRunner)
    monkeypatch.setattr(lat, "tensorrt_engine", lambda info, device, imgsz: "fake.engine")
    return tmp_path


def test_sample_band_candidates_is_stratified_seeded_and_inside_the_band(env):
    cands = read_table(candidates_dir("toy", "fake") / "candidates.parquet")
    a = lat.sample_band_candidates(cands, (0.2, 0.8), 40, 4, seed=0)
    b = lat.sample_band_candidates(cands, (0.2, 0.8), 40, 4, seed=0)
    assert a.cand_id.tolist() == b.cand_id.tolist()
    assert ((a.score >= 0.2) & (a.score < 0.8)).all() and a.cand_id.is_unique
    assert len(a) == 40 and a.stratum.nunique() >= 2
    assert lat.sample_band_candidates(cands, (0.2, 0.8), 40, 4, seed=1).cand_id.tolist() != a.cand_id.tolist()
    assert lat.sample_band_candidates(cands, (0.97, 0.99), 10, 4, seed=0).empty
    assert len(lat.sample_band_candidates(cands, (0.2, 0.8), 10_000, 4, seed=0)) == ((cands.score >= 0.2) & (cands.score < 0.8)).sum()


def test_sample_frames_is_reproducible_across_processes_of_the_same_seed(env):
    a, b = lat.sample_frames("toy", "fake", 25, 0), lat.sample_frames("toy", "fake", 25, 0)
    assert a.frame_idx.tolist() == b.frame_idx.tolist() and len(a) == 25 and (a.split == "pool").all()
    assert lat.sample_frames("toy", "fake", 25, 3).frame_idx.tolist() != a.frame_idx.tolist()


def test_time_each_skips_warmup_and_synchronises():
    seen = []
    ts = lat.time_each(lambda x: seen.append(x), list(range(10)), warmup=3)
    assert seen == list(range(10)) and len(ts) == 7 and all(t >= 0 for t in ts)
    assert lat.stats_ms([])["n"] == 0 and lat.stats_ms([1.0, 3.0])["mean_ms"] == 2.0


def test_bench_detector_uses_identical_postprocessing_and_both_backends(env):
    res = lat.bench_detector(DS_CFG, "fake", {"warmup_calls": 3, "n_frames_e2e": 20, "seed": 0})
    assert set(res["backends"]) == {"pytorch-fp16", "tensorrt-fp16"} and res["backend"] == "tensorrt-fp16"
    assert res["backends"]["tensorrt-fp16"]["deployed"] and not res["backends"]["pytorch-fp16"]["deployed"]
    assert res["n"] == 17 and "batch_ms_per_frame" in res and res["batch_size"] == 8
    e = res["e2e_frames"]
    assert len(e["frame_idx"]) == len(e["det_ms"]) == 20 and e["det_ms"][:3] == [None] * 3 and e["det_ms"][3] is not None
    assert res["protocol"]["postprocess"].startswith("candidates_from_pred")


def test_detector_runners_fall_back_when_tensorrt_is_missing(env, monkeypatch):
    monkeypatch.setattr(lat, "tensorrt_engine", lambda *a, **k: None)
    runners = lat.detector_runners({"family": "yolo", "weights": "x"}, EX_CFG, "0")
    assert [(n, d) for n, d, _ in runners] == [("pytorch-fp16", True)]
    rf = lat.detector_runners({"family": "rfdetr", "weights": "x"}, EX_CFG, "0")
    assert [(n, d) for n, d, _ in rf] == [("pytorch-unoptimised", False), ("pytorch-optimized", True)]


def test_bench_vlm_times_preparation_and_writes_end_to_end_frames(env):
    vlm = FakeVLM()
    res = lat.bench_vlm([DS_CFG], "fake", "fake", "crop_scene_def", {**BENCH_VCFG["bench"], "band": [0.2, 0.6]}, backend=vlm)
    assert res["protocol"]["datasets"] == ["toy"] and res["protocol"]["image_preparation"].startswith("inside")
    assert res["prep_mean_ms"] > 0 and res["model_mean_ms"] >= 0
    assert set(res["serving"]) == {"4", "7"}                       # serving batch 4 and the scoring batch 7
    assert max(vlm.sizes) == 7 and 1 in vlm.sizes                   # batch-1 calls and the scoring batch were used
    e = res["e2e_frames"]["toy"]
    assert len(e["frame_idx"]) == len(e["vlm_ms"]) == len(e["n_band"]) == 20
    assert all((ms is None) == (nb == 0) for ms, nb in zip(e["vlm_ms"], e["n_band"]))
    assert any(nb > 0 for nb in e["n_band"]) and any(nd > 0 for nd in e["n_direct"])


def test_bench_writes_json_and_bench_e2e_joins_it(env):
    out = lat.bench(DS_CFG, "fake", "fake", "crop_scene_def", backend=FakeVLM())
    path = work_root() / "bench" / "toy" / "fake__fake__crop_scene_def.json"
    assert path.exists() and set(json.loads(path.read_text())) >= {"detector", "vlm"} and "detector" in out
    res = bench_e2e("toy", "fake", "fake", "crop_scene_def", rates=[1, 5], n_sim=300)
    assert res["frames_measured"] > 0 and len(res["queue"]) == 2
    assert (work_root() / "bench" / "toy" / "e2e__fake__fake__crop_scene_def.json").exists()
    q = res["queue"][0]
    assert q["verified_alert"]["n"] > 0 and q["verified_alert"]["mean_ms"] > 0 and "vlm_utilisation" in q
    with pytest.raises(FileNotFoundError):
        bench_e2e("toy", "fake", "other-vlm", "crop_scene_def")


def test_bench_vlm_only_skips_the_detector(env):
    out = lat.bench(DS_CFG, "fake", "fake", "crop_scene_def", skip_detector=True, backend=FakeVLM())
    assert "detector" not in out and "vlm" in out


def test_queue_simulation_is_stable_below_and_unstable_above_capacity():
    det, vlm = [5.0] * 50, [200.0] * 50
    nb, nd = [1] * 50, [0] * 50
    low = simulate_alert_latency(det, vlm, nb, nd, rate_fps=1, n_sim=500, arrivals="fixed")
    high = simulate_alert_latency(det, vlm, nb, nd, rate_fps=20, n_sim=500, arrivals="fixed")
    assert low["stable"] and not high["stable"]
    assert low["verified_alert"]["p50_ms"] == pytest.approx(205.0) and low["vlm_wait"]["max_ms"] == pytest.approx(0.0)
    assert high["verified_alert"]["p95_ms"] > 10 * low["verified_alert"]["p95_ms"]
    assert low["direct_alert"] == {"n": 0}
    direct = simulate_alert_latency(det, vlm, [0] * 50, [1] * 50, rate_fps=1, n_sim=100, arrivals="fixed")
    assert direct["direct_alert"]["p50_ms"] == pytest.approx(5.0) and direct["verified_alert"] == {"n": 0}


def test_compare_candidate_sets_detects_differences():
    def cs(scores, shift=0.0, drop=0):
        b = np.array([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 70, 70]], float)[:len(scores)]
        return b[drop:], np.array(scores, float)[drop:] + shift, np.zeros(len(scores) - drop, int)
    refs = [cs([0.9, 0.5, 0.2]) for _ in range(4)]
    same = eqv.compare_candidate_sets(refs, [cs([0.9, 0.5, 0.2]) for _ in range(4)])
    assert same["max_abs_score_diff"] == 0 and same["candidate_jaccard"] == 1 and same["frames_identical_set"] == 1
    assert all(v == 1 for v in same["frames_concordant_at_tau"].values())
    shifted = eqv.compare_candidate_sets(refs, [cs([0.9, 0.5, 0.2], shift=0.004) for _ in range(4)])
    assert shifted["max_abs_score_diff"] == pytest.approx(0.004) and shifted["frames_identical_set"] == 1
    dropped = eqv.compare_candidate_sets(refs, [cs([0.9, 0.5, 0.2], drop=1) for _ in range(4)])
    assert dropped["frames_identical_set"] == 0 and dropped["unmatched_reference"] == 4 and dropped["unmatched_max_score"] == 0.9
    assert dropped["candidate_jaccard"] == pytest.approx(8 / 12)
    crossing = eqv.compare_candidate_sets(refs[:1], [cs([0.9, 0.49, 0.2], shift=0.0)])      # 0.5 -> 0.49 changes the alert set at tau 0.5
    assert crossing["frames_concordant_at_tau"]["0.5"] == 0 and crossing["frames_concordant_at_tau"]["0.4"] == 1


def test_bench_equiv_writes_a_report_with_a_noise_floor(env):
    res = eqv.bench_equiv(DS_CFG, "fake", n_frames=12)
    assert res["alternative_backend"] == "tensorrt-fp16" and res["n_frames"] == 12
    assert res["reference_vs_alternative"]["max_abs_score_diff"] == pytest.approx(0.003)
    assert res["reference_vs_reference_rerun"]["max_abs_score_diff"] == 0
    assert (work_root() / "diagnostics" / "equiv_toy_fake.json").exists()


def test_bench_equiv_stops_without_an_engine(env, monkeypatch):
    monkeypatch.setattr(lat, "tensorrt_engine", lambda *a, **k: None)
    with pytest.raises(SystemExit):
        eqv.bench_equiv(DS_CFG, "fake", n_frames=5)


def test_auroc_and_summarize_scores():
    assert dg.auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert dg.auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(dg.auroc([1, 1], [0.1, 0.2]))


def test_paraphrase_test_with_a_fake_verifier(env, tmp_path):
    res = dg.paraphrase_test(DS_CFG, "fake", "fake", "crop_scene_def", BENCH_VCFG, backend=FakeVLM(), n=40)
    assert set(res["paraphrases"]) == {"pa", "pb"} and res["n"] == 40
    for v in res["paraphrases"].values():
        assert 0 <= v["max_abs_diff_p"] <= 1 and "auroc_change_vs_default" in v and "decision_agreement_at_0.5" in v
    assert (work_root() / "diagnostics" / "paraphrase_toy_fake_fake_crop_scene_def.json").exists()
    # the inverted paraphrase is scored as 1 - P(yes): feed a verifier that answers constant 0.9
    class Const(FakeVLM):
        def score(self, convs):
            return [{"p_yes": 0.9, "lp_yes": -0.1, "lp_no": -2.3, "top_token": "Yes"} for _ in convs]
    c = dg.paraphrase_test(DS_CFG, "fake", "fake", "crop_scene_def", BENCH_VCFG, backend=Const(), n=20)
    assert c["paraphrases"]["pa"]["max_abs_diff_p"] == pytest.approx(0.0)
    assert c["paraphrases"]["pb"]["mean_abs_diff_p"] == pytest.approx(0.8)
    with pytest.raises(SystemExit):
        dg.paraphrase_test({**DS_CFG, "name": "other"}, "fake", "fake", "crop", BENCH_VCFG, backend=FakeVLM())


def test_batch_check_measures_batch_composition_effects(env):
    clean = dg.batch_check(DS_CFG, "fake", "fake", "crop_scene_def", BENCH_VCFG, backend=FakeVLM(), n=30)
    assert clean["max_abs_diff_p"] == 0 and clean["batch_composition_max_abs_diff_p"] == 0 and clean["batch_size_compared"] == 7
    noisy = dg.batch_check(DS_CFG, "fake", "fake", "crop_scene_def", BENCH_VCFG, backend=FakeVLM(batch_noise=0.02), n=30)
    assert 0 < noisy["max_abs_diff_p"] <= 0.02 + 1e-9 and noisy["share_diff_above_0.01"] > 0
    assert sum(noisy["decision_flips_per_tau_v"].values()) >= 0


def test_verifier_metrics_helpers():
    m = dg.batch_equivalence_metrics(np.array([0.1, 0.5]), np.array([0.1, 0.52]))
    assert m["max_abs_diff_p"] == pytest.approx(0.02) and m["decision_flips_per_tau_v"]["0.5"] == 0
    assert dg.batch_equivalence_metrics(np.array([0.49]), np.array([0.51]))["decision_flips_per_tau_v"]["0.5"] == 1


def test_new_commands_are_registered_and_extend_old_ones():
    p = build_parser()
    a = p.parse_args(["freeze-prompts", "--datasets", "sh17", "dfire", "--force"])
    assert a.datasets == ["sh17", "dfire"] and a.force and a.fn.__name__ == "cmd_freeze"
    a = p.parse_args(["score", "--dataset", "sh17", "--detector", "yolo26s", "--vlm", "qwen3vl-4b", "--split", "det_val"])
    assert a.split == "det_val" and a.fn.__module__.endswith("bench.commands")
    a = p.parse_args(["score-merge", "--dataset", "sh17", "--detector", "d", "--vlm", "v", "--split", "det_val"])
    assert a.split == "det_val"
    a = p.parse_args(["bench", "--dataset", "sh17", "--detector", "d", "--vlm", "v", "--also-datasets", "dfire", "cctv_gun"])
    assert a.also_datasets == ["dfire", "cctv_gun"]
    for cmd in (["paraphrase-test"], ["batch-check"], ["bench-e2e"]):
        a = p.parse_args(cmd + ["--dataset", "sh17", "--detector", "d", "--vlm", "v"])
        assert a.view == "crop_scene_def"
    a = p.parse_args(["bench-equiv", "--dataset", "sh17", "--detector", "yolo26s", "--n-frames", "100"])
    assert a.n_frames == 100 and a.device == "0"
    with pytest.raises(SystemExit):
        p.parse_args(["score", "--dataset", "x", "--detector", "d", "--vlm", "v", "--split", "nonsense"])
    assert p.parse_args(["score", "--dataset", "x", "--detector", "d", "--vlm", "v"]).split == "pool"


def test_bench_vlm_skips_a_dataset_with_too_few_band_candidates(env):
    with pytest.raises(SystemExit, match="No band candidates"):
        lat.bench_vlm([DS_CFG], "fake", "fake", "crop_scene_def", {**BENCH_VCFG["bench"], "band": [0.97, 0.99]}, backend=FakeVLM())
    with pytest.raises(SystemExit):     # fewer in-band candidates than warm-up calls
        lat.bench_vlm([DS_CFG], "fake", "fake", "crop_scene_def", {**BENCH_VCFG["bench"], "warmup_calls": 10_000}, backend=FakeVLM())
