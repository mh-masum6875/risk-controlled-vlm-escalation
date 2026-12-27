"""`rcc bench`: measured latency, so the paper can report GPU time and not only call counts.

Protocol:

Detector
  * Every detector is timed through the SAME path: preloaded RGB PIL images (no file decoding in the timed
    region), `Runner.predict` (the model's own resize/letterbox, inference, result conversion) and then
    `candidates_from_pred` (confidence filter, class-wise NMS, top-k), identical for YOLO26 and RF-DETR.
  * Frames: a seeded random sample of pool frames (the same frames for every detector of a dataset).
  * 20 warm-up frames, then batch-1 latency per frame (mean, p50, p95) and the serving batch
    (`extract.batch` frames per call, one warm-up call first) as ms per frame.
  * Backends: YOLO26 PyTorch FP16 and TensorRT FP16; RF-DETR unoptimised and `optimize_for_inference`. The
    candidates for calibration come from the PyTorch FP16 / unoptimised backend; `rcc bench-equiv` shows what
    changes with the deployed one.
VLM
  * Candidates are drawn at random inside the verification band [tau_lo, tau_hi) of the detector score,
    equal numbers from `band_strata` equal-width sub-bands, the same number for every dataset (stratified by
    dataset). Seeded.
  * Image preparation (crop, outlined scene, JPEG/base64) is INSIDE the timed region, from preloaded frames.
  * Warm-up: `warmup_calls` batch-1 calls, and one untimed full batch before each batched pass.
  * Batch-1: total ms per candidate and its split into preparation and model call. Serving batch
    (`bench.serving_batch`) and the scoring batch size: ms per candidate (preparation included).
  * End-to-end alert latency of the cascade: per-frame detector time and per-frame VLM time (all band
    candidates of the frame in one call) are measured on the same random frames; `rcc bench-e2e` joins them in
    a queue simulation (bench/e2e.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..detect.extract import Runner, candidates_from_pred
from ..utils import (LOG, candidates_dir, detector_dir, detectors_config, load_json, read_table, save_json, vlm_config,
                     work_root)


def _sync() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def stats_ms(ts) -> dict:
    ts = np.asarray(ts, float)
    if len(ts) == 0:
        return {"n": 0}
    return {"n": int(len(ts)), "mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts)),
            "p95_ms": float(np.percentile(ts, 95)), "std_ms": float(ts.std())}


def time_each(fn, items, warmup: int) -> list[float]:
    """ms per call for items[warmup:] after `warmup` untimed calls, with GPU synchronisation."""
    for x in items[:warmup]:
        fn(x)
    _sync()
    out = []
    for x in items[warmup:]:
        t0 = time.perf_counter()
        fn(x)
        _sync()
        out.append(1000 * (time.perf_counter() - t0))
    return out


# ---------------------------------------------------------------- sampling
def sample_frames(ds: str, det: str, n: int, seed: int) -> pd.DataFrame:
    """Seeded random pool frames (frame_idx, image, ...). The same call gives the same frames in the detector
    environment and in the VLM environment, which `rcc bench-e2e` relies on."""
    frames = read_table(candidates_dir(ds, det) / "frames.parquet")
    pool = frames[frames.split == "pool"].reset_index(drop=True)
    rng = np.random.default_rng([seed, 101])
    take = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    return pool.iloc[take].reset_index(drop=True)   # random order, kept (the first rows serve as warm-up)


def sample_band_candidates(cands: pd.DataFrame, band, n: int, strata: int, seed: int) -> pd.DataFrame:
    """n candidates drawn at random inside the band, equally from `strata` equal-width sub-bands (a shortfall
    in a sparse sub-band is filled at random from the rest of the band)."""
    lo, hi = float(band[0]), float(band[1])
    inband = cands[(cands.score >= lo) & (cands.score < hi)].reset_index(drop=True)
    if inband.empty:
        return inband
    rng = np.random.default_rng([seed, 202])
    edges = np.linspace(lo, hi, strata + 1)
    which = np.clip(np.digitize(inband.score.to_numpy(), edges[1:-1]), 0, strata - 1)
    chosen: list[int] = []
    per = n // strata
    for k in range(strata):
        idx = np.flatnonzero(which == k)
        chosen.extend(rng.choice(idx, size=min(per, len(idx)), replace=False).tolist())
    short = min(n, len(inband)) - len(chosen)
    if short > 0:
        rest = np.setdiff1d(np.arange(len(inband)), chosen)
        chosen.extend(rng.choice(rest, size=min(short, len(rest)), replace=False).tolist())
    out = inband.iloc[chosen].copy()
    out["stratum"] = which[chosen]
    return out.sample(frac=1.0, random_state=int(rng.integers(0, 2 ** 31 - 1))).reset_index(drop=True)


def _load_images(paths) -> dict:
    return {p: Image.open(p).convert("RGB") for p in dict.fromkeys(paths)}


# ---------------------------------------------------------------- detector
def tensorrt_engine(info: dict, device: str, imgsz: int) -> str | None:
    """Export the TensorRT FP16 engine (always rebuilt: an engine is tied to the GPU model and TensorRT version)."""
    try:
        from ultralytics import YOLO
        return str(YOLO(info["weights"]).export(format="engine", half=True, device=device, imgsz=imgsz))
    except Exception as e:  # noqa: BLE001  (TensorRT not installed on the node)
        LOG.warning("TensorRT export failed (%s).", e)
        return None


def detector_runners(info: dict, ex_cfg: dict, device: str) -> list[tuple[str, bool, Runner]]:
    """[(backend name, is_deployed, runner)]: the extraction backend first, then the deployed one."""
    out = []
    if info["family"] == "yolo":
        out.append(("pytorch-fp16", False, Runner(info, ex_cfg, device)))
        eng = tensorrt_engine(info, device, int(ex_cfg.get("imgsz", 640)))
        if eng:
            out.append(("tensorrt-fp16", True, Runner(info, ex_cfg, device, weights=eng)))
    else:
        out.append(("pytorch-unoptimised", False, Runner(info, ex_cfg, device, rfdetr_optimize=False)))
        out.append(("pytorch-optimized", True, Runner(info, ex_cfg, device, rfdetr_optimize=True)))
    if not any(d for _, d, _ in out):   # no deployed backend available: the first one is what was timed
        n, _, r = out[0]
        out[0] = (n, True, r)
    return out


def time_detector_runner(runner: Runner, imgs: list, conf: float, alert_ids, cand_nms: float, top_k: int,
                         warmup: int, batch: int) -> dict:
    def one(img):
        b, s, c = runner.predict([img], conf)[0]
        return candidates_from_pred(b, s, c, alert_ids, conf, cand_nms, top_k)

    def many(group):
        for b, s, c in runner.predict(group, conf):
            candidates_from_pred(b, s, c, alert_ids, conf, cand_nms, top_k)

    ts = time_each(one, imgs, warmup)
    res = stats_ms(ts)
    timed = imgs[warmup:]
    groups = [timed[i:i + batch] for i in range(0, len(timed), batch)]
    if groups:
        many(imgs[:batch])                    # warm-up of the batched path
        _sync()
        t0 = time.perf_counter()
        for g in groups:
            many(g)
        _sync()
        res["batch_size"] = batch
        res["batch_ms_per_frame"] = 1000 * (time.perf_counter() - t0) / len(timed)
    res["per_frame_ms"] = [float(x) for x in ts]
    return res


def bench_detector(ds_cfg: dict, det: str, bcfg: dict, device: str = "0") -> dict:
    ds = ds_cfg["name"]
    info = load_json(detector_dir(ds, det) / "detector.json")
    ex_cfg = detectors_config()["extract"]
    alert_ids = {ds_cfg["classes"].index(c) for c in ds_cfg["alert_classes"]}
    warm = int(bcfg.get("warmup_calls", 20))
    sample = sample_frames(ds, det, int(bcfg.get("n_frames_e2e", 300)), int(bcfg.get("seed", 0)))
    imgs_by_path = _load_images(sample.image.tolist())
    imgs = [imgs_by_path[p] for p in sample.image]    # preloaded: decoding is outside the timed region
    out: dict = {"protocol": {"images": "preloaded RGB PIL", "frames": len(imgs), "warmup": warm,
                              "seed": int(bcfg.get("seed", 0)), "postprocess": "candidates_from_pred (identical for all detectors)",
                              "conf": float(ex_cfg.get("conf", 0.05)), "top_k": int(ex_cfg.get("top_k", 30))}}
    backends = {}
    for name, deployed, runner in detector_runners(info, ex_cfg, device):
        res = time_detector_runner(runner, imgs, float(ex_cfg.get("conf", 0.05)), alert_ids,
                                   float(ex_cfg.get("candidate_nms_iou", 0.7)), int(ex_cfg.get("top_k", 30)), warm,
                                   int(ex_cfg.get("batch", 16)))
        res["deployed"] = deployed
        backends[name] = res
        LOG.info("Detector %s / %s [%s]: %s", ds, det, name, {k: v for k, v in res.items() if k != "per_frame_ms"})
    main_name = next(n for n, r in backends.items() if r["deployed"])
    main = backends[main_name]
    out.update({k: v for k, v in main.items() if k != "per_frame_ms"})   # keys read by `rcc report`
    out["backend"] = main_name
    out["backends"] = {n: {k: v for k, v in r.items() if k != "per_frame_ms"} for n, r in backends.items()}
    out["e2e_frames"] = {"frame_idx": sample.frame_idx.astype(int).tolist(),
                         "det_ms": [None] * warm + main["per_frame_ms"], "warmup": warm}
    return out


# ---------------------------------------------------------------- VLM
def _vlm_bits(ds_cfg: dict, det: str, vcfg: dict, view: str):
    from ..vlm.diagnostics import _texts
    ds = ds_cfg["name"]
    cands = read_table(candidates_dir(ds, det) / "candidates.parquet")
    frames = read_table(candidates_dir(ds, det) / "frames.parquet")
    return cands[cands.split == "pool"], frames.set_index("frame_idx").image.to_dict(), _texts(ds_cfg, view)


def time_vlm_candidates(backend, rows: list[dict], images: dict, texts: dict, view: str, ccfg: dict, scfg: dict,
                        warmup: int, batches: list[int]) -> dict:
    """Batch-1 and batched timings over `rows` (see module docstring). `images` maps frame_idx -> PIL image."""
    from ..vlm.score import prepare_conversation

    def prep(r):
        return prepare_conversation(backend, r, images[r["frame_idx"]], texts[int(r["cls"])], view, ccfg, scfg)

    warm_rows, timed = rows[:warmup], rows[warmup:]
    for r in warm_rows:
        backend.score([prep(r)])
    _sync()
    prep_ms, model_ms = [], []
    for r in timed:
        t0 = time.perf_counter()
        conv = prep(r)
        t1 = time.perf_counter()
        backend.score([conv])
        _sync()
        t2 = time.perf_counter()
        prep_ms.append(1000 * (t1 - t0))
        model_ms.append(1000 * (t2 - t1))
    total = np.asarray(prep_ms) + np.asarray(model_ms)
    res = {**stats_ms(total), "prep_mean_ms": float(np.mean(prep_ms)) if prep_ms else None,
           "model_mean_ms": float(np.mean(model_ms)) if model_ms else None, "serving": {}}
    for bs in batches:
        if not timed:
            break
        backend.score([prep(r) for r in (warm_rows or timed)[:bs]])   # untimed warm-up of this batch shape
        _sync()
        t0 = time.perf_counter()
        model_t = 0.0
        for i in range(0, len(timed), bs):
            convs = [prep(r) for r in timed[i:i + bs]]
            m0 = time.perf_counter()
            backend.score(convs)
            _sync()
            model_t += time.perf_counter() - m0
        wall = time.perf_counter() - t0
        res["serving"][str(bs)] = {"batch_size": bs, "ms_per_candidate": 1000 * wall / len(timed),
                                   "model_ms_per_candidate": 1000 * model_t / len(timed),
                                   "throughput_per_s": len(timed) / wall}
    return res


def time_vlm_frames(backend, ds_cfg: dict, det: str, vcfg: dict, view: str, sample: pd.DataFrame, cands: pd.DataFrame,
                    images: dict, texts: dict, band, bs: int, warmup: int, top_k: int) -> dict:
    """Per-frame VLM time for the end-to-end simulation: all band candidates of a frame go in one call."""
    from ..vlm.score import prepare_conversation
    ccfg, scfg = vcfg.get("crop", {}), vcfg.get("scene", {})
    lo, hi = float(band[0]), float(band[1])
    by_frame = {k: g for k, g in cands.groupby("frame_idx")}
    out = {"frame_idx": [], "n_band": [], "n_direct": [], "vlm_ms": []}
    for fidx in sample.frame_idx.astype(int).tolist():
        g = by_frame.get(fidx)
        band_rows = [] if g is None else g[(g.score >= lo) & (g.score < hi)].sort_values("score", ascending=False).head(top_k).to_dict("records")
        n_direct = 0 if g is None else int((g.score >= hi).sum())
        ms = None
        if band_rows:
            t0 = time.perf_counter()
            for i in range(0, len(band_rows), bs):
                backend.score([prepare_conversation(backend, r, images[fidx], texts[int(r["cls"])], view, ccfg, scfg)
                               for r in band_rows[i:i + bs]])
            _sync()
            ms = 1000 * (time.perf_counter() - t0)
        out["frame_idx"].append(fidx)
        out["n_band"].append(len(band_rows))
        out["n_direct"].append(n_direct)
        out["vlm_ms"].append(ms)
    out["warmup"] = warmup
    out["band"] = [lo, hi]
    return out


def bench_vlm(ds_cfgs: list[dict], det: str, vlm: str, view: str, bcfg: dict | None = None, backend=None) -> dict:
    vcfg = vlm_config()
    bcfg = bcfg or vcfg.get("bench", {})
    mcfg = vcfg["models"][vlm]
    if backend is None:
        from ..vlm.score import make_backend
        backend = make_backend("vllm", mcfg, seed=int(vcfg.get("seed", 0)))
    band = bcfg.get("band", [0.15, 0.60])
    warm = int(bcfg.get("warmup_calls", 20))
    scoring_bs = int(mcfg.get("batch_size", vcfg.get("batch_size", 64)))
    batches = sorted({int(bcfg.get("serving_batch", 16)), scoring_bs})
    ccfg, scfg = vcfg.get("crop", {}), vcfg.get("scene", {})
    seed = int(bcfg.get("seed", 0))
    per_ds, pooled_rows, e2e = {}, [], {}
    totals = {"prep": [], "model": [], "total": []}
    for ds_cfg in ds_cfgs:
        ds = ds_cfg["name"]
        cands, image_of, texts = _vlm_bits(ds_cfg, det, vcfg, view)
        samp = sample_band_candidates(cands, band, int(bcfg.get("n_candidates", 400)) + warm, int(bcfg.get("band_strata", 4)), seed)
        if len(samp) <= warm:
            LOG.warning("Only %d candidates in the band %s for %s/%s (warm-up needs %d, then at least one timed call): skipped.",
                        len(samp), band, ds, det, warm)
            continue
        e2e_sample = sample_frames(ds, det, int(bcfg.get("n_frames_e2e", 300)), seed)
        need = set(samp.frame_idx.astype(int)) | set(e2e_sample.frame_idx.astype(int))
        images = {f: Image.open(image_of[f]).convert("RGB") for f in need}   # preloaded: decoding is not timed
        rows = samp.to_dict("records")
        res = time_vlm_candidates(backend, rows, images, texts, view, ccfg, scfg, warm, batches)
        res["stratum_counts"] = {str(k): int(v) for k, v in samp.stratum.value_counts().sort_index().items()}
        res["n_drawn"] = int(len(samp))
        per_ds[ds] = res
        LOG.info("VLM %s / %s: %s", ds, vlm, {k: v for k, v in res.items() if k not in ("serving",)})
        e2e[ds] = time_vlm_frames(backend, ds_cfg, det, vcfg, view, e2e_sample, cands, images, texts, band, scoring_bs, warm,
                                  int(detectors_config()["extract"].get("top_k", 30)))
    if not per_ds:
        raise SystemExit("No band candidates in any dataset; check extraction and bench.band in configs/vlm.yaml.")
    # pooled over datasets with equal weight per dataset (same number of candidates each)
    def avg(key, sub=None):
        vals = [(r["serving"][sub][key] if sub else r[key]) for r in per_ds.values() if (sub is None or sub in r["serving"])]
        return float(np.mean(vals)) if vals else None
    out = {"protocol": {"band": band, "band_strata": int(bcfg.get("band_strata", 4)), "candidates_per_dataset": int(bcfg.get("n_candidates", 400)),
                        "warmup_calls": warm, "image_preparation": "inside the timed region (crop, scene, JPEG/base64), frames preloaded",
                        "seed": seed, "datasets": list(per_ds), "scoring_batch": scoring_bs, "serving_batch": int(bcfg.get("serving_batch", 16))},
           "n": int(sum(r["n"] for r in per_ds.values())), "mean_ms": avg("mean_ms"), "p50_ms": avg("p50_ms"), "p95_ms": avg("p95_ms"),
           "prep_mean_ms": avg("prep_mean_ms"), "model_mean_ms": avg("model_mean_ms"),
           "serving": {str(b): {"ms_per_candidate": avg("ms_per_candidate", str(b)),
                                "model_ms_per_candidate": avg("model_ms_per_candidate", str(b)),
                                "throughput_per_s": avg("throughput_per_s", str(b))} for b in batches},
           "throughput_per_s": avg("throughput_per_s", str(scoring_bs)), "batch_size": scoring_bs,
           "by_dataset": per_ds, "e2e_frames": e2e, "hf_id": mcfg["hf_id"], "view": view,
           "backend_info": getattr(backend, "info", {})}
    return out


def bench(ds_cfg: dict, det: str, vlm: str | None, view: str, device: str = "0", skip_detector: bool = False,
          also_datasets: list[dict] | None = None, backend=None) -> dict:
    vcfg = vlm_config()
    bcfg = vcfg.get("bench", {})
    out = {} if skip_detector else {"detector": bench_detector(ds_cfg, det, bcfg, device=device)}
    if vlm:
        out["vlm"] = bench_vlm([ds_cfg] + list(also_datasets or []), det, vlm, view, bcfg, backend=backend)
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    path = work_root() / "bench" / ds_cfg["name"] / f"{det}__{vlm or 'none'}__{view}.json"
    save_json(out, path)
    LOG.info("Latency written to %s", path)
    return out
