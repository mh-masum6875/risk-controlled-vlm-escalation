"""Alarm-level comparison of verifiers on the top-1 candidate of each frame, with scene-clustered folds.

usage: python alarm_verifiers.py <work_root> <dataset> <detector> <out_dir> <verifier> [<verifier> ...]
A verifier is a folder name under vlm_scores/<dataset>/<detector>/ holding crop/scores.parquet (cand_id, p_yes).
"a+b" adds the top-1 scores of both verifiers as features.

Part 1. Cross-fitted frame classifier (HistGradientBoosting, 5 folds hashed on coarse_group). For each arm:
        false-alarm rate on hazard-free frames at matched missed-hazard rate (overall and worst class),
        false-alarm frame counts at 10 % miss, and paired frame-bootstrap intervals against "none" and "qwen".
Part 2. Confirmatory risk control on 50 scene-disjoint splits (train 40 % / calibrate 40 % / test 20 %).
        The classifier is fitted on the training part only. Thresholds are ordered on a development third of
        the calibration part and tested in fixed sequence on the rest, with exact binomial p-values for the
        false-alarm rate and for the miss rate of every hazard class separately (p = max of the three).
        Reported: share of runs that return a threshold, test false-alarm and class misses, and the share
        of returned thresholds that exceed any target on the test part.
"""
import os, sys, hashlib
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

root, ds, det, out = sys.argv[1:5]; arms_in = sys.argv[5:]
os.makedirs(out, exist_ok=True)
c = pd.read_parquet(f"{root}/candidates/{ds}/{det}/candidates.parquet")
fr = pd.read_parquet(f"{root}/candidates/{ds}/{det}/frames.parquet")
fr = fr[fr.split == "pool"].reset_index(drop=True)
pos = pd.Series(np.arange(len(fr)), index=fr.frame_idx.values)
c = c[c.frame_idx.isin(fr.frame_idx)].reset_index(drop=True)
F = len(fr); f = pos[c.frame_idx.values].values; s = c.score.values.astype(float)
H = fr.n_gt.values > 0
CLS = {col: fr[col].values > 0 for col in fr.columns if col.startswith("n_gt_c") and (fr[col].values > 0).sum() >= 30}
fi = fr.set_index("frame_idx")
area = (c.x2 - c.x1).clip(lower=1).values * (c.y2 - c.y1).clip(lower=1).values / (
    c.frame_idx.map(fi.width).values.astype(float) * c.frame_idx.map(fi.height).values.astype(float))
order = np.lexsort((-s, f)); rank = np.empty(len(s), int)
st = np.r_[0, np.flatnonzero(np.diff(f[order])) + 1]
for a, b in zip(st, np.r_[st[1:], len(order)]):
    rank[order[a:b]] = np.arange(b - a)
X = pd.DataFrame(index=range(F))
mx = np.zeros(F); np.maximum.at(mx, f, s); X["mx"] = mx
t3 = rank < 3; X["nor"] = 1 - np.exp(np.bincount(f[t3], weights=np.log(1 - np.clip(s[t3], 0, 0.999999)), minlength=F))
for k in range(5):
    v = np.zeros(F); sel = rank == k; v[f[sel]] = s[sel]; X[f"top{k}"] = v
for t in [0.1, 0.25, 0.5]:
    X[f"n{t}"] = np.bincount(f[s >= t], minlength=F)
for cl in np.unique(c.cls.values):
    v = np.zeros(F); sel = c.cls.values == cl; np.maximum.at(v, f[sel], s[sel]); X[f"maxc{cl}"] = v
ma = np.zeros(F); np.maximum.at(ma, f, area); X["maxarea"] = ma
am = np.zeros(F); m_ = area >= 0.001; np.maximum.at(am, f[m_], s[m_]); X["amax"] = am
top = rank == 0
def top1(name):
    p = pd.read_parquet(f"{root}/vlm_scores/{ds}/{det}/{name}/crop/scores.parquet").set_index("cand_id").p_yes
    v = np.full(F, -1.0); ids = c.cand_id.values[top]; pv = p.reindex(ids).values
    ok = ~np.isnan(pv); v[f[top][ok]] = pv[ok]; return v
ARMS = {"none": X}
for a in arms_in:
    Xa = X.copy()
    for j, name in enumerate(a.split("+")):
        Xa[f"v{j}"] = top1(name)
    Xa["vavail"] = (Xa["v0"] >= 0).astype(int); ARMS[a] = Xa
cg = fr.coarse_group.astype(str).values
hsh = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 100000 for x in cg])
fold = hsh % 5
def cf(Xm):
    o = np.zeros(F)
    for k in range(5):
        tr = fold != k
        o[~tr] = HGB(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0).fit(Xm[tr], H[tr]).predict_proba(Xm[~tr])[:, 1]
    return o
def lower_hull(m, fa):
    pts = sorted(set(zip(m, fa))); hull = []
    for p in pts:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) <= 0:
            hull.pop()
        hull.append(p)
    return np.array(hull)
def hull_fa(h, m):
    return float(np.interp(m, h[:, 0], h[:, 1]))
def frontier(sc, worst):
    th = np.unique(np.quantile(sc, np.linspace(0, 1, 600))); pts = [(1.0, 0.0), (0.0, 1.0)]
    for t in th:
        a = sc >= t
        m = max((~a[v]).mean() for v in CLS.values()) if worst else (~a[H]).mean()
        pts.append((m, a[~H].mean()))
    pts = np.array(pts); return lower_hull(pts[:, 0], pts[:, 1])
def fa_frames(sc, hh, m=0.10):
    t = np.quantile(sc[hh], m); return sc[~hh] > t
S = {a: cf(Xm) for a, Xm in ARMS.items()}
rows = []
for a, sc in S.items():
    r = dict(pool=f"{ds}/{det}", arm=a, calls_per_1k=round(1000 * (ARMS[a]["v0"] >= 0).mean()) if a != "none" else 0)
    for worst in [False, True]:
        h = frontier(sc, worst)
        for m in [0.05, 0.10, 0.20]:
            r[f"FA@{'worst' if worst else 'all'}{m}"] = round(100 * hull_fa(h, m), 3)
    r["FA_frames@0.10"] = int(fa_frames(sc, H).sum()); r["neg_frames"] = int((~H).sum()); rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f"{out}/frontier.csv", index=False); print(T.to_string(index=False))
rng = np.random.default_rng(1); idx = [rng.integers(0, F, F) for _ in range(1000)]
pr = []
refs = ["none"] + [a for a in S if a.startswith("qwen") and "+" not in a]
for ref in refs:
    for a in S:
        if a == ref:
            continue
        d = [100 * (fa_frames(S[ref][ii], H[ii]).mean() - fa_frames(S[a][ii], H[ii]).mean()) for ii in idx]
        pr.append(dict(ref=ref, arm=a, FA_frames=(int(fa_frames(S[ref], H).sum()), int(fa_frames(S[a], H).sum())),
                       diff_pp=round(float(np.mean(d)), 3), ci_lo=round(float(np.percentile(d, 2.5)), 3), ci_hi=round(float(np.percentile(d, 97.5)), 3)))
P = pd.DataFrame(pr); P.to_csv(f"{out}/paired.csv", index=False); print(P.to_string(index=False))

if os.environ.get('AV_SAVE_SCORES'):
    np.savez(f'{out}/scores.npz', H=H, hsh=hsh, **{k.replace('+','__'): v for k, v in S.items()}, **{'cls_'+k: v for k, v in CLS.items()})
if os.environ.get('AV_SKIP_RC'):
    sys.exit(0)
# Part 2: confirmatory risk control
def pval(k, n, target):  # H0: risk > target; exact binomial p = P(Bin(n, target) <= k)
    return 1.0 if n == 0 else float(binom.cdf(k, n, target))
ALS = [0.005, 0.01, 0.02, 0.03, 0.05]; BES = [0.05, 0.10, 0.15, 0.20]; DELTA = 0.05
res = []
for rep in range(50):
    u = ((hsh + rep * 7919) % 1000) / 1000.0
    tr, ca, te = u < 0.4, (u >= 0.4) & (u < 0.8), u >= 0.8
    cal = np.flatnonzero(ca); rng2 = np.random.default_rng(rep); rng2.shuffle(cal)
    nd = int(0.3 * len(cal)); idd, ida = cal[:nd], cal[nd:]
    for a, Xm in [("detector_max", None)] + list(ARMS.items()):
        sc = mx if Xm is None else HGB(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=rep).fit(Xm[tr], H[tr]).predict_proba(Xm)[:, 1]
        th = np.r_[np.unique(np.quantile(sc[tr], np.linspace(0, 1, 200))), np.inf]
        A = sc[:, None] >= th[None, :]
        def stats(ix):
            a_ = A[ix]; hh = H[ix]
            out_ = dict(n0=int((~hh).sum()), k0=a_[~hh].sum(0))
            for cn, cm in CLS.items():
                cc = cm[ix]; out_[cn] = (int(cc.sum()), (~a_[cc]).sum(0))
            return out_
        Sd, Sa = stats(idd), stats(ida)
        for al in ALS:
            for be in BES:
                # order on dev by the worst normalised risk, most promising first
                rd = np.maximum(Sd["k0"] / max(Sd["n0"], 1) / al, np.max([Sd[cn][1] / max(Sd[cn][0], 1) / be for cn in CLS], 0))
                seq = np.argsort(rd, kind="stable"); ok = []
                for j in seq:
                    p = max([pval(Sa["k0"][j], Sa["n0"], al)] + [pval(Sa[cn][1][j], Sa[cn][0], be) for cn in CLS])
                    if p > DELTA:
                        break
                    ok.append(j)
                r = dict(rep=rep, arm=a, alpha=al, beta=be, returned=bool(ok))
                if ok:
                    j = min(ok, key=lambda jj: Sa["k0"][jj])
                    at = A[te][:, j]; ht = H[te]
                    r["test_fa"] = float(at[~ht].mean())
                    r["test_miss_worst"] = float(max((~at[CLS[cn][te]]).mean() for cn in CLS))
                    r["viol"] = bool(r["test_fa"] > al or r["test_miss_worst"] > be)
                res.append(r)
D = pd.DataFrame(res); D.to_csv(f"{out}/risk_control.csv", index=False)
g = D.groupby("arm").agg(returned=("returned", "mean"), viol_all=("viol", lambda x: x.fillna(False).astype(float).mean()),
                         viol_given_return=("viol", lambda x: x.dropna().astype(float).mean() if x.notna().any() else np.nan),
                         median_test_fa=("test_fa", "median")).round(4)
print(g.to_string()); g.to_csv(f"{out}/risk_control_summary.csv")
print("DONE")
