"""Synthetic candidate pools for tests and for a GPU-free end-to-end demo.

Each frame has Poisson(obj_rate) ground-truth objects; each object is detected with probability
`det_recall` with a high-ish score; false candidates arrive Poisson(fp_rate) per frame with low-ish
scores. The VLM separates true from false candidates better than the detector does, but is fooled
more often by high-scoring false candidates, as real verifiers are.

`n_classes > 1` labels every object and false candidate with one of several alert classes (random, from a separate
random stream so the single-class pool is unchanged) and adds the per-class ground-truth counts n_gt_c<k> that
the per-class variant needs. `group_size > 1` makes consecutive frames share a group (a clip).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_pool(n_frames: int = 6000, seed: int = 0, obj_rate: float = 0.8, det_recall: float = 0.95,
              fp_rate: float = 1.5, group_size: int = 1, domain: str = "source", vlm_strength: float = 1.0,
              min_score: float = 0.05, fp_beta: tuple[float, float] = (1.2, 4.0),
              n_classes: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_gt = rng.poisson(obj_rate, n_frames)
    frames = pd.DataFrame({
        "frame_idx": np.arange(n_frames), "frame_id": [f"syn/{i:06d}" for i in range(n_frames)],
        "image": "", "width": 640, "height": 480, "split": "pool",
        "group": [f"g{i // max(1, group_size)}" for i in range(n_frames)],
        "domain": domain, "source": "synthetic", "n_gt": n_gt,
    })
    # true candidates
    f_true = np.repeat(np.arange(n_frames), n_gt)
    detected = rng.random(len(f_true)) < det_recall
    c_obj = None
    if n_classes > 1:
        crng = np.random.default_rng(seed + 100003)
        c_obj = crng.integers(0, n_classes, len(f_true))
        for k in range(n_classes):
            frames[f"n_gt_c{k}"] = np.bincount(f_true[c_obj == k], minlength=n_frames)
    f_true = f_true[detected]
    s_true = rng.beta(4.0, 1.6, len(f_true))
    p_true = rng.beta(5.0 * vlm_strength, 1.2, len(f_true))
    # false candidates
    n_fp = rng.poisson(fp_rate, n_frames)
    f_false = np.repeat(np.arange(n_frames), n_fp)
    s_false = rng.beta(fp_beta[0], fp_beta[1], len(f_false))
    p_false = rng.beta(1.2 + 2.5 * s_false, 4.0 * vlm_strength)

    f = np.concatenate([f_true, f_false])
    s = np.concatenate([s_true, s_false])
    p = np.concatenate([p_true, p_false])
    t = np.concatenate([np.ones(len(f_true), bool), np.zeros(len(f_false), bool)])
    cls = np.zeros(len(f), int)
    if n_classes > 1:
        cls = np.concatenate([c_obj[detected], crng.integers(0, n_classes, len(f_false))])
    keep = s >= min_score
    f, s, p, t, cls = f[keep], s[keep], p[keep], t[keep], cls[keep]
    order = np.lexsort((-s, f))
    f, s, p, t, cls = f[order], s[order], p[order], t[order], cls[order]
    cands = pd.DataFrame({
        "cand_id": np.arange(len(f)), "frame_idx": f, "frame_id": frames.frame_id.values[f], "split": "pool",
        "cls": cls, "score": s, "x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0, "is_true": t,
        "gt_idx": np.where(t, 0, -1),
    })
    return cands, frames, p


def make_shift_pool(n_source: int = 4000, n_target: int = 3000, seed: int = 0):
    """Source domain as above; the target domain has more false candidates, with higher detector scores.
    Target frames come in clips of 20 (groups), so that the per-video shift design has videos to use."""
    cs, fs, ps = make_pool(n_source, seed, domain="source")
    ct, ft, pt = make_pool(n_target, seed + 1, fp_rate=1.8, fp_beta=(1.7, 4.0), domain="target", group_size=20)
    ft = ft.assign(frame_idx=ft.frame_idx + n_source, frame_id="t" + ft.frame_id, group="t" + ft.group)
    ct = ct.assign(frame_idx=ct.frame_idx + n_source, cand_id=ct.cand_id + len(cs), frame_id="t" + ct.frame_id)
    return (pd.concat([cs, ct], ignore_index=True), pd.concat([fs, ft], ignore_index=True),
            np.concatenate([ps, pt]))
