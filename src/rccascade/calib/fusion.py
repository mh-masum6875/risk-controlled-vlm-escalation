"""Learned score fusion: logistic regression on logit(detector score) and logit(VLM p_yes).

The weights are fitted on the detector's development split (det_val) only, so the pool and the
calibration data are never touched. The fused score is monotone in both inputs.
"""
import json
import numpy as np
from rccascade.utils import work_root, read_table

_EPS = 1e-4


def _logit(x):
    x = np.clip(np.asarray(x, float), _EPS, 1 - _EPS)
    return np.log(x / (1 - x))


def _fit(X, y, ridge=1e-2, iters=50):
    A = np.c_[X, np.ones(len(X))]
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        z = A @ w
        p = 1 / (1 + np.exp(-z))
        g = A.T @ (p - y) + ridge * np.r_[w[:-1], 0.0]
        H = (A * (p * (1 - p))[:, None]).T @ A + ridge * np.diag([1, 1, 0])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def fit_fusion(ds, det, vlm, view):
    """Return fuse(s, p) fitted on det_val of the base dataset, or None when unavailable."""
    base = ds.split('_cv')[0] if '_cv' in ds else ds
    root = work_root()
    cp = root / 'candidates' / base / det / 'candidates_det_val'
    sp = root / 'vlm_scores_det_val' / base / det / vlm / view / 'scores'
    try:
        c = read_table(str(cp) + '.parquet')
        s = read_table(str(sp) + '.parquet')
    except Exception:
        return None
    d = c.merge(s[['cand_id', 'p_yes']], on='cand_id').dropna(subset=['p_yes'])
    if len(d) < 200 or d.is_true.nunique() < 2:
        return None
    X = np.c_[_logit(d.score.values), _logit(d.p_yes.values)]
    w = _fit(X, d.is_true.values.astype(float))

    def fuse(s_, p_):
        z = w[0] * _logit(s_) + w[1] * _logit(p_) + w[2]
        return 1 / (1 + np.exp(-z))

    fuse.weights = [float(v) for v in w]
    return fuse
