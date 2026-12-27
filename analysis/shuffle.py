"""Negative control: VLM scores permuted within (class, fold, detector-score bin of width 0.05), then Cascade + Pareto LTT
on the same partitions and draws. usage: python -I shuffle.py <code_src> <work_root> <dataset> <det> <experiment.yaml> <out_dir> <seed>"""
import sys, os, time
src, work, ds, det, expf, out, seed = sys.argv[1:8]
sys.path.insert(0, src); os.environ["WORK_ROOT"] = work
import numpy as np, pandas as pd
from rccascade.utils import dataset_config, experiment_config, setup_logging
from rccascade.eval import run as R
import rccascade.vlm.score as S
S.check_scores_hash = lambda *a, **k: None
orig = S.load_scores
info = {}
def shuffled(ds_, det_, vlm, view, *a, **k):
    sc = orig(ds_, det_, vlm, view, *a, **k).copy()
    c = pd.read_parquet(f"{work}/candidates/{ds_}/{det_}/candidates.parquet", columns=["cand_id", "cls", "fold", "score"])
    m = sc.merge(c, on="cand_id", how="left")
    m["bin"] = np.minimum((m.score.values / 0.05).astype(int), 19)
    rng = np.random.default_rng(int(seed))
    p = m.p_yes.values.copy(); newp = p.copy(); sizes = []
    for _, idx in m.groupby(["cls", "fold", "bin"]).indices.items():
        sizes.append(len(idx))
        newp[idx] = p[rng.permutation(idx)]
    sc["p_yes"] = newp
    sz = np.array(sizes)
    info.update(bins=len(sz), median_bin=int(np.median(sz)), share_movable=float(sz[sz > 1].sum() / sz.sum()),
                changed=float(np.mean(newp != p)))
    return sc
S.load_scores = shuffled
setup_logging()
exp = experiment_config(expf)
t = R.load_tables(dataset_config(ds), det, "qwen3vl-4b", "crop", exp)
print("SHUFFLE", ds, det, info, "auroc_p", t.meta["diagnostics"]["auroc_p"], flush=True)
t0 = time.time()
df = R.evaluate_tables(t, exp, ["ours_pt"], {"dataset": ds, "detector": det})
os.makedirs(out, exist_ok=True)
df.to_parquet(f"{out}/{ds}_{det}_s{seed}.parquet")
print("done", len(df), round(time.time() - t0), "s")
