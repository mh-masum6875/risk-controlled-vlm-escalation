"""Verifier diagnostics.

CPU only (works on cached scores):
    verifier_report   per verifier and dataset: share of candidates without a Yes/No first token among the
                      top-20 tokens, first-token distribution, AUROC of the detector score s_j, of the VLM
                      probability p_j and of s_j * p_j against the candidate label.
GPU (need a verifier backend; the backend is injectable so the logic is unit-tested with a fake one):
    paraphrase_test   three prompt paraphrases of the SH17 question (configs/vlm.yaml `paraphrases`)
    batch_check       largest absolute difference of p_j between batch 1 and the scoring batch on 1,000 candidates
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..detect.extract import candidate_files
from ..utils import LOG, load_json, read_table, save_json, work_root
from .prompts import build_text
from .score import _ImageCache, make_backend, score_rows, split_scores_dir


def auroc(y, s) -> float:
    """Rank-based AUROC with tie correction; NaN if one class is absent."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def summarize_scores(cands: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """AUROC of s_j, p_j, s_j*p_j and the no-answer share for one (dataset, detector, verifier, view)."""
    m = cands.merge(scores[["cand_id", "p_yes", "no_answer"]], on="cand_id", how="inner")
    if m.empty:
        return {"n": 0}
    return {"n": int(len(m)), "true_fraction": float(m.is_true.mean()),
            "auroc_detector_score": auroc(m.is_true, m.score), "auroc_vlm_p": auroc(m.is_true, m.p_yes),
            "auroc_fused": auroc(m.is_true, m.score * m.p_yes),
            "no_answer_share": float(m.no_answer.mean())}


def verifier_report(root: Path | None = None, out: Path | None = None) -> pd.DataFrame:
    """Aggregate every scores_meta.json under vlm_scores*/ into diagnostics/verifier_report.csv."""
    root = Path(root) if root else work_root()
    rows = []
    for meta_path in sorted(glob.glob(str(root / "vlm_scores*" / "*" / "*" / "*" / "*" / "scores_meta.json"))):
        meta = load_json(meta_path)
        splits = tuple(meta.get("splits", ["pool"]))
        row = {"split": "+".join(splits), "dataset": meta["dataset"], "detector": meta["detector"], "vlm": meta["vlm"],
               "view": meta["view"], "n_scored": meta["n_scored"], "no_answer_share_meta": meta["no_answer_share"],
               "one_sided_share": meta.get("one_sided_share"), "prompts_hash": (meta.get("prompts_hash") or "")[:12],
               "first_tokens": json.dumps(meta.get("first_token_top10", [])),
               "dtype": (meta.get("backend_info") or {}).get("dtype"), "gpu": (meta.get("backend_info") or {}).get("gpu")}
        try:
            cand_path, _, _ = candidate_files(meta["dataset"], meta["detector"], splits)
            cands = read_table(cand_path)
            scores = read_table(Path(meta_path).parent / "scores.parquet")
            row.update(summarize_scores(cands, scores))
        except FileNotFoundError as e:
            row["error"] = str(e)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(out) if out else root / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "verifier_report.csv", index=False)
    LOG.info("Verifier report: %d rows -> %s", len(df), out / "verifier_report.csv")
    return df


# ---------------------------------------------------------------- sampling helpers
def sample_pool_candidates(ds: str, det: str, n: int, seed: int) -> tuple[list[dict], dict]:
    """Random pool candidates (without replacement) and the frame_idx -> image path map."""
    cand_path, frame_path, _ = candidate_files(ds, det, ("pool",))
    cands = read_table(cand_path)
    frames = read_table(frame_path)
    cands = cands[cands.split == "pool"]
    rng = np.random.default_rng([seed, 17])
    take = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    sel = cands.iloc[np.sort(take)]
    return sel.to_dict("records"), frames.set_index("frame_idx").image.to_dict()


def _texts(ds_cfg: dict, view: str, override: dict | None = None) -> dict:
    camera = ds_cfg.get("camera", "surveillance")
    out = {}
    for i, c in enumerate(ds_cfg["classes"]):
        if c in ds_cfg["alert_classes"]:
            prompt = (override or {}).get(c) or ds_cfg["vlm_prompts"][c]
            out[i] = build_text(view, prompt, camera)
    return out


# ---------------------------------------------------------------- paraphrase test
def paraphrase_metrics(rows: list[dict], p_default: np.ndarray, variants: dict) -> dict:
    """variants: name -> (alert probability array, no_answer bool array). Labels come from rows[*]['is_true']."""
    y = np.array([bool(r["is_true"]) for r in rows])
    s = np.array([float(r["score"]) for r in rows])
    out = {"n": len(rows), "default": {"auroc_vlm_p": auroc(y, p_default), "auroc_fused": auroc(y, s * p_default),
                                      "mean_p": float(np.mean(p_default))}, "paraphrases": {}}
    for name, (p, na) in variants.items():
        p = np.asarray(p, float)
        d = np.abs(p - p_default)
        out["paraphrases"][name] = {
            "auroc_vlm_p": auroc(y, p), "auroc_fused": auroc(y, s * p),
            "auroc_change_vs_default": auroc(y, p) - out["default"]["auroc_vlm_p"],
            "mean_abs_diff_p": float(d.mean()), "max_abs_diff_p": float(d.max()),
            "pearson_with_default": float(np.corrcoef(p, p_default)[0, 1]) if np.std(p) > 0 and np.std(p_default) > 0 else float("nan"),
            "decision_agreement_at_0.5": float(((p >= 0.5) == (p_default >= 0.5)).mean()),
            "no_answer_share": float(np.mean(na))}
    return out


def paraphrase_test(ds_cfg: dict, det: str, vlm_name: str, view: str, vcfg: dict, backend=None, n: int | None = None,
                    seed: int | None = None, out: Path | None = None) -> dict:
    ds = ds_cfg["name"]
    para = (vcfg.get("paraphrases") or {}).get(ds)
    if not para:
        raise SystemExit(f"No paraphrases for dataset '{ds}' in configs/vlm.yaml (paraphrases:).")
    pt = vcfg.get("paraphrase_test", {})
    n = n or int(pt.get("n_candidates", 4000))
    seed = int(pt.get("seed", 0) if seed is None else seed)
    rows, image_of = sample_pool_candidates(ds, det, n, seed)
    mcfg = vcfg["models"][vlm_name]
    backend = backend or make_backend(mcfg.get("backend", "vllm"), mcfg, seed=int(vcfg.get("seed", 0)))
    bs = int(mcfg.get("batch_size", 64))
    ccfg, scfg = vcfg.get("crop", {}), vcfg.get("scene", {})
    cache = _ImageCache(256)
    base = score_rows(backend, rows, image_of, _texts(ds_cfg, view), view, ccfg, scfg, bs, cache)
    p_default = base.p_yes.fillna(0.5).to_numpy(float)
    n_variants = max(len(v) for v in para.values())
    variants = {}
    for k in range(n_variants):
        override = {c: v[k] for c, v in para.items() if k < len(v)}
        name = next(iter(override.values())).get("name", f"p{k + 1}")
        res = score_rows(backend, rows, image_of, _texts(ds_cfg, view, override), view, ccfg, scfg, bs, cache)
        p = res.p_yes.fillna(0.5).to_numpy(float)
        if any(v.get("invert") for v in override.values()):
            p = 1.0 - p   # question asks for the opposite of the alert
        variants[name] = (p, res.p_yes.isna().to_numpy())
    result = {"dataset": ds, "detector": det, "vlm": vlm_name, "view": view, "seed": seed,
              **paraphrase_metrics(rows, p_default, variants), "paraphrase_texts": para,
              "backend_info": getattr(backend, "info", {})}
    out = Path(out) if out else work_root() / "diagnostics" / f"paraphrase_{ds}_{det}_{vlm_name}_{view}.json"
    save_json(result, out)
    LOG.info("Paraphrase test -> %s: %s", out, {k: round(v["auroc_vlm_p"], 3) for k, v in result["paraphrases"].items()})
    return result


# ---------------------------------------------------------------- batch-1 versus batch-64
def batch_equivalence_metrics(p1: np.ndarray, pb: np.ndarray, pb_perm: np.ndarray | None = None,
                              taus=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    p1, pb = np.asarray(p1, float), np.asarray(pb, float)
    d = np.abs(p1 - pb)
    out = {"n": int(len(p1)), "max_abs_diff_p": float(d.max()) if len(d) else None,
           "mean_abs_diff_p": float(d.mean()) if len(d) else None,
           "p99_abs_diff_p": float(np.quantile(d, 0.99)) if len(d) else None,
           "share_diff_above_0.01": float((d > 0.01).mean()) if len(d) else None,
           "decision_flips_per_tau_v": {str(t): int(((p1 >= t) != (pb >= t)).sum()) for t in taus}}
    if pb_perm is not None:
        dp = np.abs(np.asarray(pb_perm, float) - pb)
        out["batch_composition_max_abs_diff_p"] = float(dp.max()) if len(dp) else None
    return out


def batch_check(ds_cfg: dict, det: str, vlm_name: str, view: str, vcfg: dict, backend=None, n: int | None = None,
                seed: int | None = None, out: Path | None = None) -> dict:
    ds = ds_cfg["name"]
    bc = vcfg.get("batch_check", {})
    n = n or int(bc.get("n_candidates", 1000))
    seed = int(bc.get("seed", 0) if seed is None else seed)
    rows, image_of = sample_pool_candidates(ds, det, n, seed)
    mcfg = vcfg["models"][vlm_name]
    backend = backend or make_backend(mcfg.get("backend", "vllm"), mcfg, seed=int(vcfg.get("seed", 0)))
    bs = int(mcfg.get("batch_size", 64))
    ccfg, scfg = vcfg.get("crop", {}), vcfg.get("scene", {})
    texts, cache = _texts(ds_cfg, view), _ImageCache(256)
    r1 = score_rows(backend, rows, image_of, texts, view, ccfg, scfg, 1, cache)
    rb = score_rows(backend, rows, image_of, texts, view, ccfg, scfg, bs, cache)
    perm = np.random.default_rng([seed, 3]).permutation(len(rows))
    rp = score_rows(backend, [rows[i] for i in perm], image_of, texts, view, ccfg, scfg, bs, cache)
    p_perm = np.empty(len(rows))
    p_perm[perm] = rp.p_yes.fillna(0.5).to_numpy(float)
    res = {"dataset": ds, "detector": det, "vlm": vlm_name, "view": view, "batch_size_compared": bs, "seed": seed,
           **batch_equivalence_metrics(r1.p_yes.fillna(0.5).to_numpy(float), rb.p_yes.fillna(0.5).to_numpy(float), p_perm),
           "max_abs_diff_logit_margin": float(np.nanmax(np.abs((r1.lp_yes - r1.lp_no).to_numpy(float) - (rb.lp_yes - rb.lp_no).to_numpy(float))))
           if len(rows) else None, "backend_info": getattr(backend, "info", {})}
    out = Path(out) if out else work_root() / "diagnostics" / f"batch_check_{ds}_{det}_{vlm_name}_{view}.json"
    save_json(res, out)
    LOG.info("Batch 1 vs %d on %d candidates: max |dp| = %s -> %s", bs, res["n"], res["max_abs_diff_p"], out)
    return res
