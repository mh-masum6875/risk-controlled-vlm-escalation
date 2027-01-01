"""Confidence-region ablation on scene-clustered folds (coarse_group), same features and classifier as alarm_verifiers.py.
usage: python ablation_cg.py <work_root> <dataset> <detector> <out_dir> <verifier>"""
import os, sys, runpy
import numpy as np, pandas as pd
root, ds, det, out, ver = sys.argv[1:6]
os.environ["AV_SKIP_RC"] = "1"; os.environ.pop("AV_SAVE_SCORES", None)
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [f"{here}/alarm_verifiers.py", root, ds, det, out, ver]
src = open(f"{here}/alarm_verifiers.py").read().split("if os.environ.get('AV_SAVE_SCORES')")[0]
g = {"__name__": "__av__"}; exec(compile(src, "alarm_verifiers.py", "exec"), g)
F, H, X, top, f, s = g["F"], g["H"], g["X"], g["top"], g["f"], g["s"]
cf, frontier, hull_fa, fa_frames, top1, c = g["cf"], g["frontier"], g["hull_fa"], g["fa_frames"], g["top1"], g["c"]
P1 = top1(ver); has = P1 >= 0
S = np.zeros(F); S[f[top]] = s[top]
CL = np.full(F, -1); CL[f[top]] = c.cls.values[top]
rng = np.random.default_rng(0)
Pperm = P1.copy(); key = np.where(has, np.floor(S / 0.05).astype(int) * 10 + CL, -1)
for k in np.unique(key[has]):
    ix = np.flatnonzero(key == k); Pperm[ix] = P1[rng.permutation(ix)]
def arm(mask, pv=P1):
    Xa = X.copy(); m = mask & has; Xa["v0"] = np.where(m, pv, -1.0); Xa["vavail"] = m.astype(int); return cf(Xa), 1000 * m.mean()
nC = int(((S >= 0.6) & has).sum()); rm = np.zeros(F, bool); rm[rng.choice(np.flatnonzero(has), nC, replace=False)] = True
A = {"none": (cf(X), 0.0), "uncertain 0.1<=S<0.6": arm((S >= 0.1) & (S < 0.6)), "confident S>=0.6": arm(S >= 0.6),
     "all top-1": arm(np.ones(F, bool)), "random, confident budget": arm(rm), "permuted top-1": arm(np.ones(F, bool), Pperm)}
rows = []
for name, (sc, calls) in A.items():
    rows.append(dict(pool=f"{ds}/{det}", arm=name, calls_per_1k=round(calls), FA10=round(100 * hull_fa(frontier(sc, False), 0.10), 3),
                     FA_frames10=int(fa_frames(sc, H).sum())))
# strict veto: detector-only classifier alarm fixed, verifier may only suppress
zA = A["none"][0]; pts = [(1.0, 0.0), (0.0, 1.0)]
for t0 in np.quantile(zA[H], np.linspace(0, 0.3, 31)):
    B = zA >= t0
    for tau in np.r_[-1, np.linspace(0.02, 0.98, 49)]:
        Fd = B & (~has | (P1 >= tau)); pts.append(((~Fd[H]).mean(), Fd[~H].mean()))
pts = np.array(pts); hv = g["lower_hull"](pts[:, 0], pts[:, 1])
rows.append(dict(pool=f"{ds}/{det}", arm="strict veto", calls_per_1k=round(1000 * has.mean()), FA10=round(100 * hull_fa(hv, 0.10), 3), FA_frames10=np.nan))
T = pd.DataFrame(rows)
idx = [rng.integers(0, F, F) for _ in range(1000)]; pr = []
for a, b in [("none", "all top-1"), ("none", "uncertain 0.1<=S<0.6"), ("none", "confident S>=0.6"), ("confident S>=0.6", "random, confident budget"),
             ("none", "permuted top-1"), ("uncertain 0.1<=S<0.6", "confident S>=0.6")]:
    d = [100 * (fa_frames(A[a][0][ii], H[ii]).mean() - fa_frames(A[b][0][ii], H[ii]).mean()) for ii in idx]
    pr.append(dict(pool=f"{ds}/{det}", a=a, b=b, diff_pp=round(float(np.mean(d)), 3), ci_lo=round(float(np.percentile(d, 2.5)), 3), ci_hi=round(float(np.percentile(d, 97.5)), 3)))
P = pd.DataFrame(pr); os.makedirs(out, exist_ok=True)
T.to_csv(f"{out}/ablation.csv", index=False); P.to_csv(f"{out}/ablation_paired.csv", index=False)
print(T.to_string(index=False)); print(P.to_string(index=False))
