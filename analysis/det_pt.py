"""Detector-only Pareto testing (det_pt) on the same partitions, draws and 30/70 parts as ours_pt.
usage: python -I det_pt.py <code_src> <work_root> <dataset> <det> <experiment.yaml> <out_dir> [n_cal...]"""
import sys, os, time
src, work, ds, det, expf, out = sys.argv[1:7]
sizes = [int(x) for x in sys.argv[7:]]
sys.path.insert(0, src)
os.environ["WORK_ROOT"] = work
import numpy as np, pandas as pd
from rccascade.utils import dataset_config, experiment_config, setup_logging
from rccascade.eval import methods as M
from rccascade.eval import run as R
from rccascade.calib.ltt import cheapest
import rccascade.vlm.score as _S
_S.check_scores_hash = lambda *a, **k: None  # prompts_frozen.json not copied; scores are the frozen-run scores
setup_logging()
orig = M.choose
def choose(method, ctx, alpha, beta, delta):
    if method == "det_pt":
        t = ctx.t; g = t.grid
        order = ctx.order(t, alpha, beta, g.is_detector_only, "det")
        valid = M._sequence(order, ctx.p_pt(t, alpha, beta), delta)
        return M._one(t, cheapest(valid, ctx.est(t)))
    return orig(method, ctx, alpha, beta, delta)
R.choose = choose
M.GUARANTEED.add("det_pt")
exp = experiment_config(expf)
if sizes: exp["calibration_sizes"] = sizes
dcfg = dataset_config(ds)
t = R.load_tables(dcfg, det, "qwen3vl-4b", "crop", exp)
t0 = time.time()
df = R.evaluate_tables(t, exp, ["det_ltt", "ours_pt", "det_pt"], {"dataset": ds, "detector": det})
os.makedirs(out, exist_ok=True)
df.to_parquet(f"{out}/{ds}_{det}.parquet")
print("done", ds, det, len(df), round(time.time()-t0), "s")
