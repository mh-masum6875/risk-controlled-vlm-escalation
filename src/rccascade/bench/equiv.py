"""`rcc bench-equiv`: does the deployed inference backend reproduce the scores used for calibration?

Calibration candidates are extracted with Ultralytics PyTorch FP16 (YOLO26) and unoptimised RF-DETR. Latency is
reported for TensorRT FP16 (YOLO26) and `optimize_for_inference` (RF-DETR). This command runs both on
`equiv.n_frames` random pool frames (default 500, seeded) with the same candidate rule
(`candidates_from_pred`) and reports, per detector:

    max_abs_score_diff        largest |score difference| over candidate pairs that match (same class, IoU >= iou_pair)
    candidate_jaccard         matched / (reference + alternative - matched)
    frames_identical_set      share of frames whose candidate sets match completely
    unmatched_*               candidates present in only one set (usually scores near the 0.05 cut-off)
    frames_concordant_at_tau  share of frames with the same alert set at detector score thresholds 0.1 ... 0.9
and the same numbers for the reference backend run twice (the noise floor of the comparison).
"""
from __future__ import annotations

import numpy as np

from ..boxes import greedy_match
from ..detect.extract import Runner, candidates_from_pred
from ..utils import LOG, candidates_dir, detector_dir, detectors_config, load_json, read_table, save_json, vlm_config, work_root

TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def match_sets(ref, alt, iou_pair: float):
    """ref, alt: (boxes, scores, classes). Returns (ref->alt index or -1, alt matched mask); same class, IoU >= iou_pair."""
    rb, rs, rc = ref
    ab, as_, ac = alt
    m = np.full(len(rb), -1, int)
    for k in np.unique(rc):
        ri, ai = np.flatnonzero(rc == k), np.flatnonzero(ac == k)
        if len(ri) and len(ai):
            g = greedy_match(rb[ri], rs[ri], ab[ai], iou_pair)
            m[ri] = np.where(g >= 0, ai[np.maximum(g, 0)], -1)
    used = np.zeros(len(ab), bool)
    used[m[m >= 0]] = True
    return m, used


def compare_candidate_sets(refs: list, alts: list, iou_pair: float = 0.9, taus=TAUS) -> dict:
    """Per-frame lists of (boxes, scores, classes) from two backends -> agreement statistics."""
    diffs, n_ref, n_alt, n_match = [], 0, 0, 0
    identical = 0
    unm_scores = []
    conc = {t: 0 for t in taus}
    for ref, alt in zip(refs, alts):
        m, used = match_sets(ref, alt, iou_pair)
        n_ref += len(ref[1])
        n_alt += len(alt[1])
        n_match += int((m >= 0).sum())
        for i, j in enumerate(m):
            if j >= 0:
                diffs.append(abs(float(ref[1][i]) - float(alt[1][j])))
            else:
                unm_scores.append(float(ref[1][i]))
        unm_scores.extend(float(x) for x in alt[1][~used])
        if (m >= 0).all() and used.all():
            identical += 1
        for t in taus:
            rset = {i for i in range(len(ref[1])) if ref[1][i] >= t}
            mapped = {int(m[i]) for i in rset if m[i] >= 0}
            aset = {j for j in range(len(alt[1])) if alt[1][j] >= t}
            conc[t] += int(all(m[i] >= 0 for i in rset) and mapped == aset)
    n = max(1, len(refs))
    d = np.asarray(diffs, float)
    return {"n_frames": len(refs), "n_candidates_reference": n_ref, "n_candidates_alternative": n_alt, "n_matched": n_match,
            "max_abs_score_diff": float(d.max()) if len(d) else None, "mean_abs_score_diff": float(d.mean()) if len(d) else None,
            "p99_abs_score_diff": float(np.percentile(d, 99)) if len(d) else None,
            "candidate_jaccard": n_match / max(1, n_ref + n_alt - n_match),
            "frames_identical_set": identical / n,
            "unmatched_reference": n_ref - n_match, "unmatched_alternative": n_alt - n_match,
            "unmatched_max_score": float(max(unm_scores)) if unm_scores else None,
            "frames_concordant_at_tau": {str(t): conc[t] / n for t in taus}}


def run_candidates(runner: Runner, paths: list, alert_ids, conf: float, cand_nms: float, top_k: int, batch: int) -> list:
    out = []
    for i in range(0, len(paths), batch):
        for b, s, c in runner.predict(paths[i:i + batch], conf):
            out.append(candidates_from_pred(b, s, c, alert_ids, conf, cand_nms, top_k))
    return out


def bench_equiv(ds_cfg: dict, det: str, device: str = "0", n_frames: int | None = None, seed: int | None = None) -> dict:
    from .latency import tensorrt_engine

    ds = ds_cfg["name"]
    eq = vlm_config().get("equiv", {})
    n_frames = n_frames or int(eq.get("n_frames", 500))
    seed = int(eq.get("seed", 0) if seed is None else seed)
    iou_pair = float(eq.get("iou_pair", 0.9))
    info = load_json(detector_dir(ds, det) / "detector.json")
    ex = detectors_config()["extract"]
    conf, cand_nms, top_k, batch = float(ex.get("conf", 0.05)), float(ex.get("candidate_nms_iou", 0.7)), int(ex.get("top_k", 30)), int(ex.get("batch", 16))
    alert_ids = {ds_cfg["classes"].index(c) for c in ds_cfg["alert_classes"]}
    frames = read_table(candidates_dir(ds, det) / "frames.parquet")
    pool = frames[frames.split == "pool"].reset_index(drop=True)
    take = np.sort(np.random.default_rng([seed, 404]).choice(len(pool), size=min(n_frames, len(pool)), replace=False))
    paths = pool.image.iloc[take].tolist()

    ref_runner = Runner(info, ex, device, rfdetr_optimize=False)   # what extraction used
    ref = run_candidates(ref_runner, paths, alert_ids, conf, cand_nms, top_k, batch)
    ref2 = run_candidates(ref_runner, paths, alert_ids, conf, cand_nms, top_k, batch)
    if info["family"] == "yolo":
        eng = tensorrt_engine(info, device, int(ex.get("imgsz", 640)))
        if eng is None:
            raise SystemExit("TensorRT engine could not be built: nothing to compare (see the warning above).")
        alt_runner, alt_name, ref_name = Runner(info, ex, device, weights=eng), "tensorrt-fp16", "pytorch-fp16"
    else:
        alt_runner, alt_name, ref_name = Runner(info, ex, device, rfdetr_optimize=True), "pytorch-optimized", "pytorch-unoptimised"
    alt = run_candidates(alt_runner, paths, alert_ids, conf, cand_nms, top_k, batch)
    res = {"dataset": ds, "detector": det, "n_frames": len(paths), "seed": seed, "iou_pair": iou_pair,
           "reference_backend": ref_name, "alternative_backend": alt_name,
           "reference_vs_alternative": compare_candidate_sets(ref, alt, iou_pair),
           "reference_vs_reference_rerun": compare_candidate_sets(ref, ref2, iou_pair)}
    path = work_root() / "diagnostics" / f"equiv_{ds}_{det}.json"
    save_json(res, path)
    r = res["reference_vs_alternative"]
    LOG.info("bench-equiv %s/%s: max |dscore| %s, Jaccard %.4f, identical frames %.3f -> %s", ds, det,
             r["max_abs_score_diff"], r["candidate_jaccard"], r["frames_identical_set"], path)
    return res
