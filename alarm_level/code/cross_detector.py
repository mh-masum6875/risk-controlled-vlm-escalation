"""Paired comparison of two detectors on the same frozen D-Fire frames.

usage: python cross_detector.py <out_csv> <scores_a.npz>:<arm_a> <scores_b.npz>:<arm_b> [...more pairs]
Each scores.npz is written by reanalysis.py for one detector. The false-alert rate at 10 % frame miss is read
from the lower convex hull; the difference a - b is computed on the original sample, with a 95 % interval from
1,000 paired resamples of coarse scene clusters (hull recomputed in every resample, scores held fixed).
"""
import sys
import numpy as np, pandas as pd


def lower_hull(pts):
    pts = sorted(set(map(tuple, pts))); h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
            h.pop()
        h.append(p)
    return np.array(h)


def prep(z, key):
    H = z["H"]; cl = z["cl_id"]; C = cl.max() + 1; sc = z[key]
    th = np.r_[np.unique(np.quantile(sc, np.linspace(0, 1, 600))), np.inf]; A = sc[:, None] >= th[None, :]
    a0 = np.zeros((C, len(th))); m1 = np.zeros((C, len(th)))
    np.add.at(a0, cl[~H], A[~H].astype(float)); np.add.at(m1, cl[H], (~A[H]).astype(float))
    return a0, m1, np.bincount(cl, weights=(~H).astype(float), minlength=C), np.bincount(cl, weights=H.astype(float), minlength=C)


def rate(P, w):
    a0, m1, n0, n1 = P; fa = (w @ a0) / (w @ n0); mi = (w @ m1) / (w @ n1)
    h = lower_hull(np.r_[np.c_[mi, fa], [[1, 0], [0, 1]]]); return float(np.interp(0.10, h[:, 0], h[:, 1]))


out = sys.argv[1]; specs = sys.argv[2:]
rows = []
for i in range(0, len(specs), 2):
    (fa_, ka), (fb_, kb) = specs[i].rsplit(":", 1), specs[i + 1].rsplit(":", 1)
    za, zb = np.load(fa_), np.load(fb_)
    assert (za["frame_idx"] == zb["frame_idx"]).all() and (za["cl_id"] == zb["cl_id"]).all(), "pools differ"
    C = za["cl_id"].max() + 1; rng = np.random.default_rng(1)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C).astype(float) for _ in range(1000)])
    Pa, Pb = prep(za, ka), prep(zb, kb); one = np.ones(C)
    d = np.array([rate(Pa, w) - rate(Pb, w) for w in W]) * 100
    rows.append(dict(a=f"{fa_}:{ka}", b=f"{fb_}:{kb}", fa_a=round(100 * rate(Pa, one), 3), fa_b=round(100 * rate(Pb, one), 3),
                     diff_pp=round(100 * (rate(Pa, one) - rate(Pb, one)), 3),
                     ci_lo=round(float(np.percentile(d, 2.5)), 3), ci_hi=round(float(np.percentile(d, 97.5)), 3)))
T = pd.DataFrame(rows); T.to_csv(out, index=False); print(T.to_string(index=False))
