"""Supplementary Tables S6 to S8: spread of the realised risk, object-level misses and lower prevalence.
usage: python -I supplement_tables.py <code_src> <work_root> <experiment.yaml> <out_dir> [dataset ...]

<work_root> holds candidates/, vlm_scores/ and datasets/<dataset>/manifest.jsonl for the cross-fitted pools.
With no dataset named, runs D-Fire and CCTV-Gun (the pools of Tables S6 to S8); sh17_cvall can be added.
Writes tableIV_pairs_splits.parquet, object_breakdown.csv, dfire_per_class_risk.csv, prevalence_splits.parquet,
prevalence_summary.csv and supplement_tables.md (the three tables in the layout of the Supplementary Material)."""
import json, os, sys, time
src, work, expf, out = sys.argv[1:5]
only = sys.argv[5:]
sys.path.insert(0, src)
os.environ["WORK_ROOT"] = work
import numpy as np, pandas as pd
from rccascade.utils import dataset_config, experiment_config, setup_logging
from rccascade.eval import methods as M
from rccascade.eval import run as R
from rccascade.calib.ltt import cheapest
import rccascade.vlm.score as _S, rccascade.calib.fusion as _F
_S.check_scores_hash = lambda *a, **k: None  # prompts_frozen.json not copied; scores are the frozen-run scores
_F.fit_fusion = lambda *a, **k: None         # the fused score is not used in these tables
setup_logging(40)
orig = M.choose
def choose(method, ctx, alpha, beta, delta):   # detector-only Pareto testing, as in det_pt.py
    if method == "det_pt":
        t = ctx.t
        order = ctx.order(t, alpha, beta, t.grid.is_detector_only, "det")
        return M._one(t, cheapest(M._sequence(order, ctx.p_pt(t, alpha, beta), delta), ctx.est(t)))
    return orig(method, ctx, alpha, beta, delta)
R.choose = choose
M.GUARANTEED.add("det_pt")
EXP = experiment_config(expf)
os.makedirs(out, exist_ok=True)

# target pairs of Table IV, at the largest calibration size of each pool
ROWS = [("dfire_cvall", "yolo26s", 2000, [(0.1, 0.4), (0.2, 0.2), (0.2, 0.3), (0.3, 0.2), (0.4, 0.2)]),
        ("dfire_cvall", "rfdetr-s", 2000, [(0.1, 0.3), (0.1, 0.4), (0.2, 0.2)]),
        ("cctv_gun_cvall", "rfdetr-s", 250, [(0.2, 0.5), (0.3, 0.4), (0.3, 0.5), (0.4, 0.4), (0.4, 0.5)]),
        ("sh17_cvall", "yolo26s", 1000, [(0.05, 0.2), (0.05, 0.3), (0.1, 0.1), (0.2, 0.1)])]
# prevalence study at n = 1,000 (CCTV-Gun is too small at that size)
PREV = [("dfire_cvall", "yolo26s", 1000, [(0.1, 0.4)]), ("dfire_cvall", "rfdetr-s", 1000, [(0.1, 0.4), (0.2, 0.2)]),
        ("sh17_cvall", "yolo26s", 1000, [(0.05, 0.2), (0.2, 0.1)])]
wanted = set(only) if only else {"dfire_cvall", "cctv_gun_cvall"}
ROWS = [r for r in ROWS if r[0] in wanted]; PREV = [r for r in PREV if r[0] in wanted]

TABLES = {}
def tables(ds, det):
    if (ds, det) not in TABLES:
        TABLES[(ds, det)] = R.load_tables(dataset_config(ds), det, "qwen3vl-4b", "crop", EXP)
    return TABLES[(ds, det)]

def run_pair(t, alpha, beta, n, methods, tag):
    e = dict(EXP); e["targets"] = {"alpha": [alpha], "beta": [beta], "delta": [0.1]}
    e["calibration_sizes"] = [n]; e["feasibility"] = False
    return R.evaluate_tables(t, e, list(methods), tag)

# 1. Table IV pairs with every draw kept (Table S6: spread of the realised risk)
t0 = time.time(); parts = []
for ds, det, n, pairs in ROWS:
    for a, b in pairs:
        df = run_pair(tables(ds, det), a, b, n, ("det_ltt", "det_pt", "ours_bonf", "ours_pt"), {"dataset": ds, "detector": det})
        parts.append(df)
        print(ds, det, a, b, df.groupby("method").infeasible.apply(lambda x: round(100 * (1 - x.mean()), 1)).to_dict(), round(time.time() - t0), "s", flush=True)
runs = pd.concat(parts, ignore_index=True)
runs.to_parquet(f"{out}/tableIV_pairs_splits.parquet")
ok = runs[~runs.infeasible & runs.method.isin(["det_pt", "ours_pt"])]
spread = (ok.groupby(["dataset", "detector", "alpha", "beta", "method"])
            .agg(returned=("draw", "size"),
                 RFA_mean=("R_FA", "mean"), RFA_p025=("R_FA", lambda x: x.quantile(.025)), RFA_p975=("R_FA", lambda x: x.quantile(.975)),
                 Rmiss_mean=("R_miss", "mean"), Rmiss_p025=("R_miss", lambda x: x.quantile(.025)), Rmiss_p975=("R_miss", lambda x: x.quantile(.975)))
            .reset_index())
s20 = spread[spread.returned >= 20]
print("largest 97.5th percentile / target: false alerts", round((s20.RFA_p975 / s20.alpha).max(), 3),
      "misses", round((s20.Rmiss_p975 / s20.beta).max(), 3))

# 2. object-level misses by size tertile and class at the setting each method returned most often (Table S7)
def gt_objects(ds, det):
    f = pd.read_parquet(f"{work}/candidates/{ds}/{det}/frames.parquet"); f = f[f.split == "pool"]
    cfg = dataset_config(ds); alert = [cfg["classes"].index(x) for x in cfg["alert_classes"]]
    man = {}
    with open(f"{work}/datasets/{ds}/manifest.jsonl") as fh:
        for line in fh:
            r = json.loads(line); man[r["frame_id"]] = r
    rows = [(fi, gi, int(b[4]), (b[2] - b[0]) * (b[3] - b[1]) / (w * h))
            for fi, fid, w, h in f[["frame_idx", "frame_id", "width", "height"]].itertuples(index=False)
            for gi, b in enumerate(man[fid]["boxes"]) if int(b[4]) in alert]
    return pd.DataFrame(rows, columns=["frame_idx", "gt_idx", "cls", "rel_area"]), cfg["classes"]

def alerted(c, p, lo, hi, v):
    s = c.score.to_numpy(); a = s >= hi
    if not np.isnan(v):
        a |= (s >= lo) & (s < hi) & (p >= v)
    return a

def modal(df, method):
    d = df[(df.method == method) & ~df.infeasible]
    if len(d) == 0:
        return None
    sizes = d.groupby(["tau_lo", "tau_hi", "tau_v"], dropna=False).size()
    return sizes.idxmax(), int(sizes.max()), len(d)

obj_rows = []
for ds, det, n, pairs in ROWS:
    c = pd.read_parquet(f"{work}/candidates/{ds}/{det}/candidates.parquet")
    sc = pd.read_parquet(f"{work}/vlm_scores/{ds}/{det}/qwen3vl-4b/crop/scores.parquet").set_index("cand_id")
    fr = pd.read_parquet(f"{work}/candidates/{ds}/{det}/frames.parquet"); fr = fr[fr.split == "pool"]
    cfg = dataset_config(ds); alert = [cfg["classes"].index(x) for x in cfg["alert_classes"]]
    c = c[c.frame_idx.isin(fr.frame_idx) & c.cls.isin(alert)].reset_index(drop=True)
    p = c.cand_id.map(sc.p_yes).fillna(0.5).to_numpy()
    g, classes = gt_objects(ds, det)
    edges = np.quantile(g.rel_area, [1 / 3, 2 / 3])
    g["size"] = np.select([g.rel_area < edges[0], g.rel_area < edges[1]], ["small", "medium"], "large")
    matched = c[c.is_true].groupby(["frame_idx", "gt_idx"]).size()
    g["covered"] = [(fi, gi) in matched.index for fi, gi in zip(g.frame_idx, g.gt_idx)]
    sub = runs[(runs.dataset == ds) & (runs.detector == det)]
    for a, b in pairs:
        d = sub[(sub.alpha == a) & (sub.beta == b)]
        for meth in ["det_pt", "ours_pt"]:
            mm = modal(d, meth)
            if mm is None or mm[2] < 20:
                continue
            (lo, hi, v), cnt, nret = mm
            hit = c[alerted(c, p, lo, hi, v) & c.is_true.to_numpy()].groupby(["frame_idx", "gt_idx"]).size()
            gg = g.copy(); gg["found"] = [(fi, gi) in hit.index for fi, gi in zip(gg.frame_idx, gg.gt_idx)]
            for key, grp in list(gg.groupby("size")) + [(classes[k], grp) for k, grp in gg.groupby("cls")] + [("all", gg)]:
                obj_rows.append(dict(dataset=ds, detector=det, alpha=a, beta=b, method=meth, setting=f"{lo}/{hi}/{v}",
                                     modal_share=round(cnt / nret, 2), group=key, objects=len(grp),
                                     missed=round(1 - grp.found.mean(), 3), not_covered=round(1 - grp.covered.mean(), 3)))
obj = pd.DataFrame(obj_rows); obj.to_csv(f"{out}/object_breakdown.csv", index=False)

# per-class risk on D-Fire under the shared target (text of Section VI-G)
dk = ok[ok.dataset == "dfire_cvall"]
cls_rows = [dict(detector=det, alpha=a, beta=b, method=m, returned=len(d),
                 Rmiss_fire=d.R_miss_c0.mean(), Rmiss_smoke=d.R_miss_c1.mean(),
                 fire_miss_over_beta=(d.R_miss_c0 > b).mean(), smoke_miss_over_beta=(d.R_miss_c1 > b).mean())
            for (det, a, b, m), d in dk.groupby(["detector", "alpha", "beta", "method"]) if len(d) >= 20]
pd.DataFrame(cls_rows).to_csv(f"{out}/dfire_per_class_risk.csv", index=False)

# 3. lower prevalence: keep every frame without objects and a random share of frames with objects (Table S8)
prev_parts = []
for ds, det, n, pairs in PREV:
    t = tables(ds, det)
    rng = np.random.default_rng([0, 4242])
    pos = np.flatnonzero(t.n_gt > 0); neg = np.flatnonzero(t.n_gt == 0); order = rng.permutation(pos)
    for f in [1.0, 0.5, 0.25, 0.1]:
        keep = order[:max(1, int(round(f * len(pos))))]
        tf = t.subset(np.sort(np.concatenate([neg, keep])))
        for a, b in pairs:
            df = run_pair(tf, a, b, n, ("det_pt", "ours_pt"), {"dataset": ds, "detector": det})
            df["fraction"] = f; df["pos_share"] = len(keep) / (len(keep) + len(neg))
            prev_parts.append(df)
prev = pd.concat(prev_parts, ignore_index=True); prev.to_parquet(f"{out}/prevalence_splits.parquet")
ps = (prev.groupby(["dataset", "detector", "alpha", "beta", "fraction", "method"])
        .agg(pos_share=("pos_share", "first"), ret=("infeasible", lambda x: round(100 * (1 - x.mean()), 1)),
             exc=("violation", "sum"), calls=("calls_per_1k", "mean")).reset_index())
ps.to_csv(f"{out}/prevalence_summary.csv", index=False)

# the three tables in the layout of the Supplementary Material
lab = {"dfire_cvall": "D-Fire", "cctv_gun_cvall": "CCTV-Gun", "sh17_cvall": "SH17"}
dl = {"yolo26s": "Y", "rfdetr-s": "R"}; ml = {"det_pt": "Det. + PLTT", "ours_pt": "Casc. + PLTT"}
f3 = lambda x: f"{x:.3f}"
L = ["| Pool | α, β | Method | Returned | R_FA mean [2.5%, 97.5%] | R_miss mean [2.5%, 97.5%] |", "| --- | --- | --- | --- | --- | --- |"]
for r in s20.sort_values(["dataset", "detector", "alpha", "beta", "method"], ascending=[False, False, True, True, True]).itertuples():
    L.append(f"| {lab[r.dataset]} {dl[r.detector]} | {r.alpha:g}, {r.beta:g} | {ml[r.method]} | {r.returned} | "
             f"{f3(r.RFA_mean)} [{f3(r.RFA_p025)}, {f3(r.RFA_p975)}] | {f3(r.Rmiss_mean)} [{f3(r.Rmiss_p025)}, {f3(r.Rmiss_p975)}] |")
S6 = "\n".join(L)
L = ["| Pool | α, β | Method | Setting | All | Small | Medium | Large | Fire | Smoke |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for (ds, det, a, b, m, st), d in obj.groupby(["dataset", "detector", "alpha", "beta", "method", "setting"], sort=False):
    g = d.set_index("group").missed
    lo, hi, v = st.split("/"); sett = f"τ = {lo}" if v == "nan" else f"({lo}, {hi}, {v})"
    pc = lambda k: f"{100 * g[k]:.1f}" if k in g else "–"
    L.append(f"| {lab[ds]} {dl[det]} | {a:g}, {b:g} | {ml[m]} | {sett} | {pc('all')} | {pc('small')} | {pc('medium')} | {pc('large')} | {pc('fire')} | {pc('smoke')} |")
cov = obj[obj.method == "det_pt"].drop_duplicates(["dataset", "detector", "group"]).set_index(["dataset", "detector", "group"]).not_covered
for ds, det in sorted({(r[0], r[1]) for r in ROWS}, reverse=True):
    pc = lambda k: f"{100 * cov[(ds, det, k)]:.1f}" if (ds, det, k) in cov.index else "–"
    L.append(f"| {lab[ds]} {dl[det]} | | No candidate (ceiling) | | {pc('all')} | {pc('small')} | {pc('medium')} | {pc('large')} | {pc('fire')} | {pc('smoke')} |")
S7 = "\n".join(L)
L = ["| Pool | α, β | Kept share of frames with objects | Share in pool | Det. + PLTT return (%) | Casc. + PLTT return (%) | Casc. calls / 1k |", "| --- | --- | --- | --- | --- | --- | --- |"]
for (ds, det, a, b, fr_), d in ps.groupby(["dataset", "detector", "alpha", "beta", "fraction"], sort=False):
    d = d.set_index("method")
    L.append(f"| {lab[ds]} {dl[det]} | {a:g}, {b:g} | {int(fr_ * 100)}% | {100 * d.pos_share.iloc[0]:.0f}% | "
             f"{d.loc['det_pt', 'ret']:.1f} | {d.loc['ours_pt', 'ret']:.1f} | {d.loc['ours_pt', 'calls']:.0f} |")
S8 = "\n".join(L)
open(f"{out}/supplement_tables.md", "w").write(f"### Table S6\n\n{S6}\n\n### Table S7\n\n{S7}\n\n### Table S8\n\n{S8}\n")
print("done", round(time.time() - t0), "s")
