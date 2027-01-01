"""Hull-consistent paired intervals, automatic-acceptance cascade and cluster-level calibration split.

usage: python reanalysis.py <work_root> <dataset> <detector> <out_dir> <verifier> [<verifier> ...]
           [--intervention] [--no-rc]

Builds the same frame features and cross-fitted classifier as alarm_verifiers.py and then
  1. reports the false-alert rate at 10 % miss read from the lower convex hull for every arm, with
     paired differences computed on the hull of the original sample and 95 % intervals from a
     scene-cluster bootstrap (1,000 resamples of coarse scene clusters, hull recomputed in every
     resample, cross-fitted scores held fixed);
  2. with --intervention, adds the confidence-region arms of ablation_cg.py and an automatic-acceptance
     cascade that alerts on every frame with S >= 0.6 and applies the uncertain-only classifier below 0.6;
  3. unless --no-rc, repeats the calibration of alarm_verifiers.py with the development and testing
     subsets of the calibration part separated by scene cluster, and runs the population-truth check
     with the same cluster-level split. Results are kept per target pair.
"""
import os, sys, hashlib
import numpy as np, pandas as pd
from scipy.stats import binom

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = {a for a in sys.argv[1:] if a.startswith("--")}
root, ds, det, out = args[:4]; vers = args[4:]
here = os.path.dirname(os.path.abspath(__file__))
os.environ["AV_SKIP_RC"] = "1"; os.environ.pop("AV_SAVE_SCORES", None)
sys.argv = [f"{here}/alarm_verifiers.py", root, ds, det, out + "/_unused", *vers]
src = open(f"{here}/alarm_verifiers.py").read().split("S = {a: cf(Xm)")[0]
g = {"__name__": "__av__"}; exec(compile(src, "alarm_verifiers.py", "exec"), g)
F, H, X, top, f, s, c, fr = (g[k] for k in ["F", "H", "X", "top", "f", "s", "c", "fr"])
cf, top1, ARMS, CLS, hsh, mx = (g[k] for k in ["cf", "top1", "ARMS", "CLS", "hsh", "mx"])
HGB = g["HGB"]
os.makedirs(out, exist_ok=True)
pool = f"{ds}/{det}"

# ---- scores (cross-fitted) ---------------------------------------------------------------------------------
S = {a: cf(Xm) for a, Xm in ARMS.items()}
if "--intervention" in flags:
    ver = vers[0]; P1 = top1(ver); has = P1 >= 0
    St = np.zeros(F); St[f[top]] = s[top]
    CL = np.full(F, -1); CL[f[top]] = c.cls.values[top]
    rng = np.random.default_rng(0)
    Pperm = P1.copy(); key = np.where(has, np.floor(St / 0.05).astype(int) * 10 + CL, -1)
    for k in np.unique(key[has]):
        ix = np.flatnonzero(key == k); Pperm[ix] = P1[rng.permutation(ix)]
    def arm(mask, pv=P1):
        Xa = X.copy(); m = mask & has; Xa["v0"] = np.where(m, pv, -1.0); Xa["vavail"] = m.astype(int); return cf(Xa)
    nC = int(((St >= 0.6) & has).sum()); rm = np.zeros(F, bool); rm[rng.choice(np.flatnonzero(has), nC, replace=False)] = True
    S["uncertain 0.1<=S<0.6"] = arm((St >= 0.1) & (St < 0.6))
    S["confident S>=0.6"] = arm(St >= 0.6)
    S["random, confident budget"] = arm(rm)
    S["permuted top-1"] = arm(np.ones(F, bool), Pperm)
    # automatic acceptance: every frame with S >= 0.6 alerts; below 0.6 the uncertain-only classifier decides
    AUTO = mx >= 0.6
    S["auto-accept S>=0.6 + uncertain"] = np.where(AUTO, 2.0, S["uncertain 0.1<=S<0.6"])
    S["auto-accept S>=0.6 + detector-only"] = np.where(AUTO, 2.0, S["none"])

# ---- hull rates with a fixed threshold grid, aggregated by scene cluster ---------------------
cg = fr.coarse_group.astype(str).values
cl_id = pd.factorize(cg)[0]; C = cl_id.max() + 1
n0_c = np.bincount(cl_id, weights=(~H).astype(float), minlength=C)
n1_c = np.bincount(cl_id, weights=H.astype(float), minlength=C)
def grid(sc, auto=False):
    th = np.unique(np.quantile(sc, np.linspace(0, 1, 600)))
    if auto:  # the cascade never rejects an automatically accepted frame
        th = th[th <= 2.0]
    return np.r_[th, np.inf] if not auto else th
def cluster_counts(sc, auto=False):
    th = grid(sc, auto); A = sc[:, None] >= th[None, :]
    a0 = np.zeros((C, len(th))); m1 = np.zeros((C, len(th)))
    np.add.at(a0, cl_id[~H], A[~H].astype(float)); np.add.at(m1, cl_id[H], (~A[H]).astype(float))
    return a0, m1, auto
def lower_hull(pts):
    pts = sorted(set(map(tuple, pts))); hull = []
    for p in pts:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) <= 0:
            hull.pop()
        hull.append(p)
    return np.array(hull)
def hull_at(fa, miss, auto, m=0.10):
    pts = np.c_[miss, fa]
    if not auto:
        pts = np.r_[pts, [[1.0, 0.0], [0.0, 1.0]]]
    else:
        pts = np.r_[pts, [[0.0, 1.0]]]  # alerting on everything stays available
    h = lower_hull(pts)
    if m > h[:, 0].max():  # target miss beyond the largest miss the cascade can reach
        return float(h[np.argmax(h[:, 0]), 1])
    return float(np.interp(m, h[:, 0], h[:, 1]))
def rate(cc, w):
    a0, m1, auto = cc
    fa = (w @ a0) / (w @ n0_c); miss = (w @ m1) / (w @ n1_c)
    return hull_at(fa, miss, auto)
CC = {a: cluster_counts(sc, a.startswith("auto-accept")) for a, sc in S.items()}
ones = np.ones(C)
rows = []
for a, sc in S.items():
    t10 = np.quantile(sc[H], 0.10)
    rows.append(dict(pool=pool, arm=a, FA10=round(100 * rate(CC[a], ones), 3),
                     FA_frames10=int((sc[~H] > t10).sum()), miss_at_count_threshold=round(float((sc[H] <= t10).mean()), 4),
                     neg_frames=int((~H).sum()), clusters=int(C)))
T = pd.DataFrame(rows); T.to_csv(f"{out}/hull_rates.csv", index=False); print(T.to_string(index=False))

rng = np.random.default_rng(1)
W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C).astype(float) for _ in range(1000)])
pairs = [("none", a) for a in S if a != "none"]
pairs += [(a, b) for a in S for b in S if a != b and a.startswith("qwen3vl-4b") and "+" not in a and b != "none"]
if "--intervention" in flags:
    pairs += [("confident S>=0.6", "random, confident budget"), ("uncertain 0.1<=S<0.6", "confident S>=0.6"),
              ("auto-accept S>=0.6 + uncertain", "qwen3vl-4b"), ("auto-accept S>=0.6 + uncertain", "uncertain 0.1<=S<0.6")]
pairs = list(dict.fromkeys(pairs))
boot = {a: np.array([rate(CC[a], w) for w in W]) for a in S}
pr = []
for a, b in pairs:
    d0 = 100 * (rate(CC[a], ones) - rate(CC[b], ones)); d = 100 * (boot[a] - boot[b])
    pr.append(dict(pool=pool, a=a, b=b, diff_pp=round(d0, 3), ci_lo=round(float(np.percentile(d, 2.5)), 3), ci_hi=round(float(np.percentile(d, 97.5)), 3)))
P = pd.DataFrame(pr); P.to_csv(f"{out}/hull_paired.csv", index=False); print(P.to_string(index=False))
np.savez(f"{out}/scores.npz", H=H, hsh=hsh, cl_id=cl_id, frame_idx=fr.frame_idx.values,
         **{k.replace("+", "__").replace(" ", "_").replace(">=", "ge").replace("<=", "le").replace(",", ""): v for k, v in S.items()},
         **{"cls_" + k: v for k, v in CLS.items()})
if "--no-rc" in flags:
    sys.exit(0)

# ---- calibration with a cluster-level development split ---------------------------------------
def pval(k, n, target):
    return 1.0 if n == 0 else float(binom.cdf(k, n, target))
ALS = [0.005, 0.01, 0.02, 0.03, 0.05]; BES = [0.05, 0.10, 0.15, 0.20]; DELTA = 0.05
hdev = np.array([int(hashlib.sha1(x.encode()).hexdigest(), 16) % 100000 for x in cg])
def stats(A, ix):
    a_ = A[ix]; hh = H[ix]; o = dict(n0=int((~hh).sum()), k0=a_[~hh].sum(0))
    o["cls"] = [(int(cm[ix].sum()), (~a_[cm[ix]]).sum(0)) for cm in CLS.values()]
    return o
def select(Sd, Sa, al, be):
    rd = np.maximum(Sd["k0"] / max(Sd["n0"], 1) / al, np.max([m / max(n, 1) / be for n, m in Sd["cls"]], 0))
    seq = np.argsort(rd, kind="stable")
    p = binom.cdf(Sa["k0"][seq], Sa["n0"], al) if Sa["n0"] > 0 else np.ones(len(seq))
    for n, m in Sa["cls"]:
        p = np.maximum(p, binom.cdf(m[seq], n, be) if n > 0 else 1.0)
    fail = p > DELTA; first = int(np.argmax(fail)) if fail.any() else len(seq)
    ok = seq[:first]
    return (int(ok[np.argmin(Sa["k0"][ok])]) if len(ok) else None), Sa["n0"]
rc_arms = [("detector_max", None)] + [(a, Xm) for a, Xm in ARMS.items()]
res = []
for rep in range(50):
    u = ((hsh + rep * 7919) % 1000) / 1000.0
    tr, ca, te = u < 0.4, (u >= 0.4) & (u < 0.8), u >= 0.8
    dv = ((hdev + rep * 104729) % 10) < 3
    idd, ida = np.flatnonzero(ca & dv), np.flatnonzero(ca & ~dv)
    for a, Xm in rc_arms:
        sc = mx if Xm is None else HGB(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=rep).fit(Xm[tr], H[tr]).predict_proba(Xm)[:, 1]
        th = np.r_[np.unique(np.quantile(sc[tr], np.linspace(0, 1, 200))), np.inf]
        A = sc[:, None] >= th[None, :]; Sd, Sa = stats(A, idd), stats(A, ida)
        for al in ALS:
            for be in BES:
                j, n0 = select(Sd, Sa, al, be)
                r = dict(rep=rep, arm=a, alpha=al, beta=be, returned=j is not None, n0_test_subset=n0)
                if j is not None:
                    at = A[te][:, j]; ht = H[te]
                    r["test_fa"] = float(at[~ht].mean())
                    r["test_miss_worst"] = float(max((~at[CLS[cn][te]]).mean() for cn in CLS))
                    r["viol"] = bool(r["test_fa"] > al or r["test_miss_worst"] > be)
                res.append(r)
D = pd.DataFrame(res); D.to_csv(f"{out}/risk_control_clusterdev.csv", index=False)
def summ(Dx):
    return Dx.groupby("arm").agg(returned=("returned", "mean"),
                                 viol_all=("viol", lambda x: x.fillna(False).astype(float).mean()),
                                 viol_given_return=("viol", lambda x: x.dropna().astype(float).mean() if x.notna().any() else np.nan),
                                 median_test_fa=("test_fa", "median")).round(4)
gS = summ(D); gS.to_csv(f"{out}/risk_control_clusterdev_summary.csv"); print(gS.to_string())
gT = D.groupby(["arm", "alpha"]).agg(returned=("returned", "mean")).round(4).reset_index()
gT.to_csv(f"{out}/risk_control_clusterdev_by_alpha.csv", index=False)

# ---- population-truth check with the same cluster-level split ---------------------------------
prow = []
for a in ["none"] + [k for k in S if k.startswith("qwen3vl-4b") and k in ARMS]:
    sc = S[a]; th = np.r_[np.unique(np.quantile(sc, np.linspace(0, 1, 200))), np.inf]; A = sc[:, None] >= th[None, :]
    popfa = A[~H].mean(0); popm = {cn: (~A[m]).mean(0) for cn, m in CLS.items()}
    for rep in range(200):
        u = ((hsh + rep * 104729) % 1000) / 1000.0; cal = u < 0.4
        dv = ((hdev + rep * 7919) % 10) < 3
        idd, ida = np.flatnonzero(cal & dv), np.flatnonzero(cal & ~dv); Sd, Sa = stats(A, idd), stats(A, ida)
        for al in ALS:
            for be in BES:
                j, _ = select(Sd, Sa, al, be)
                r = dict(arm=a, alpha=al, beta=be, returned=j is not None)
                if j is not None:
                    r["pop_viol"] = bool(popfa[j] > al or max(popm[cn][j] for cn in CLS) > be)
                prow.append(r)
R = pd.DataFrame(prow); R.to_csv(f"{out}/population_check_clusterdev_all.csv", index=False)
gp = R.groupby("arm").agg(n_trials=("returned", "size"), n_returned=("returned", "sum"),
                          n_viol=("pop_viol", lambda x: int(x.fillna(False).sum())))
gp["viol_given_return"] = (gp.n_viol / gp.n_returned).round(4); gp["viol_all"] = (gp.n_viol / gp.n_trials).round(4)
gpt = R.groupby(["arm", "alpha", "beta"]).agg(n_returned=("returned", "sum"), n_viol=("pop_viol", lambda x: int(x.fillna(False).sum())))
gpt["viol_all"] = gpt.n_viol / 200
gp["max_viol_all_per_target"] = gpt.groupby("arm").viol_all.max().round(4)
gp.to_csv(f"{out}/population_check_clusterdev.csv"); print(gp.to_string())
print("DONE")
