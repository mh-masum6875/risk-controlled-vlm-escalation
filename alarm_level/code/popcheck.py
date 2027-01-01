"""Population-truth check of the exact-binomial fixed-sequence procedure with class-wise miss control.
Scores are fixed (cross-fitted); the pool is the population. Each repetition draws a scene-clustered 40 %
calibration sample, selects a threshold, and checks the population false-alarm and class miss rates."""
import sys, numpy as np, pandas as pd
from scipy.stats import binom
z = np.load(sys.argv[1]); H = z["H"]; hsh = z["hsh"]
CLS = {k[4:]: z[k] for k in z.files if k.startswith("cls_")}
arms = [k for k in z.files if k not in ("H", "hsh") and not k.startswith("cls_")]
ALS = [0.005, 0.01, 0.02, 0.03, 0.05]; BES = [0.05, 0.10, 0.15, 0.20]; D = 0.05; rows = []
def pv(k, n, t): return 1.0 if n == 0 else float(binom.cdf(k, n, t))
for a in arms:
    sc = z[a]; th = np.r_[np.unique(np.quantile(sc, np.linspace(0, 1, 200))), np.inf]; A = sc[:, None] >= th[None, :]
    popfa = A[~H].mean(0); popm = {c: (~A[m]).mean(0) for c, m in CLS.items()}
    for rep in range(200):
        u = ((hsh + rep * 104729) % 1000) / 1000.0; cal = np.flatnonzero(u < 0.4)
        r = np.random.default_rng(rep); r.shuffle(cal); nd = int(0.3 * len(cal)); idd, ida = cal[:nd], cal[nd:]
        def st(ix):
            a_ = A[ix]; hh = H[ix]; o = dict(n0=int((~hh).sum()), k0=a_[~hh].sum(0))
            for c, m in CLS.items():
                cc = m[ix]; o[c] = (int(cc.sum()), (~a_[cc]).sum(0))
            return o
        Sd, Sa = st(idd), st(ida)
        for al in ALS:
            for be in BES:
                rd = np.maximum(Sd["k0"] / max(Sd["n0"], 1) / al, np.max([Sd[c][1] / max(Sd[c][0], 1) / be for c in CLS], 0))
                ok = []
                for j in np.argsort(rd, kind="stable"):
                    if max([pv(Sa["k0"][j], Sa["n0"], al)] + [pv(Sa[c][1][j], Sa[c][0], be) for c in CLS]) > D: break
                    ok.append(j)
                res = dict(arm=a, alpha=al, beta=be, returned=bool(ok))
                if ok:
                    j = min(ok, key=lambda jj: Sa["k0"][jj])
                    res["pop_viol"] = bool(popfa[j] > al or max(popm[c][j] for c in CLS) > be)
                rows.append(res)
R = pd.DataFrame(rows)
g = R.groupby("arm").agg(returned=("returned", "mean"), pop_viol_all=("pop_viol", lambda x: x.fillna(False).astype(float).mean()),
                         pop_viol_given_return=("pop_viol", lambda x: x.dropna().astype(float).mean()), n_returned=("pop_viol", lambda x: int(x.notna().sum())), n_viol=("pop_viol", lambda x: int(x.fillna(False).sum())))
print(sys.argv[1]); print(g.round(4).to_string()); g.to_csv(sys.argv[1].replace("scores.npz", "population_check.csv"))
