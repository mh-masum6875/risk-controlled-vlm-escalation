"""Cross-dataset test: D-Fire-trained detector, fusion and calibration applied unchanged to Pyro-SDIS (wildfire smoke,
fixed cameras; its hazard-free images are false positives of a deployed detection system).
Stages (run in order):
  prepare  parquet -> JPEG files + frames table                  (any env with pyarrow)
  detect   frozen D-Fire YOLO26-S on every image -> candidates   (detectors env, GPU)
  vlm      Qwen3-VL-4B on the top-1 candidate of each frame, D-Fire prompt, crop view (vlm env, GPU)
  eval     D-Fire-fitted classifier and D-Fire-calibrated thresholds evaluated on Pyro-SDIS (CPU)
usage: python crossdata.py <stage> <project_root>"""
import os, sys, glob, json, io
import numpy as np, pandas as pd
stage, R = sys.argv[1:3]
W = f"{R}/outputs"; D = f"{R}/data/pyro_sdis"; C = f"{W}/candidates/pyro_sdis/yolo26s"
os.makedirs(C, exist_ok=True)
sys.path.insert(0, f"{R}/code/src")

if stage == "prepare":
    import pyarrow.parquet as pq
    from PIL import Image
    os.makedirs(f"{D}/images", exist_ok=True); rows = []
    for f in sorted(glob.glob(f"{D}/raw/data/*.parquet")):
        t = pq.read_table(f).to_pylist()
        for r in t:
            p = f"{D}/images/{r['image_name']}"
            if not os.path.exists(p):
                open(p, "wb").write(r["image"]["bytes"])
            w, h = Image.open(io.BytesIO(r["image"]["bytes"])).size
            n = sum(1 for l in (r["annotations"] or "").strip().splitlines() if l.strip())
            rows.append(dict(frame_id=r["image_name"], image=p, width=w, height=h, n_gt=n, n_gt_c0=0, n_gt_c1=n,
                             camera=r["camera"], partner=r["partner"], src_split="val" if "val-" in f else "train"))
    fr = pd.DataFrame(rows).drop_duplicates("frame_id").reset_index(drop=True)
    fr.insert(0, "frame_idx", np.arange(len(fr))); fr["split"] = "pool"; fr["coarse_group"] = fr.camera
    fr.to_parquet(f"{C}/frames.parquet", index=False)
    print("frames", len(fr), "hazard-free", int((fr.n_gt == 0).sum()), "cameras", fr.camera.nunique())

elif stage == "detect":
    from ultralytics import YOLO
    from rccascade.detect.extract import candidates_from_pred
    fr = pd.read_parquet(f"{C}/frames.parquet"); m = YOLO(f"{W}/detectors/dfire/yolo26s/best.pt"); rows = []; cid = 0
    for i in range(0, len(fr), 64):
        sub = fr.iloc[i:i + 64]
        res = m.predict(sub.image.tolist(), conf=0.05, iou=0.7, max_det=100, imgsz=640, half=True, verbose=False)
        for (_, f), r in zip(sub.iterrows(), res):
            b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy().astype(int)
            b, s, c = candidates_from_pred(b, s, c, [0, 1], 0.05, 0.7, 30)
            for bb, ss, cc in zip(b, s, c):
                rows.append(dict(cand_id=cid, frame_idx=int(f.frame_idx), frame_id=f.frame_id, split="pool", cls=int(cc), score=float(ss),
                                 x1=float(bb[0]), y1=float(bb[1]), x2=float(bb[2]), y2=float(bb[3]))); cid += 1
    pd.DataFrame(rows).to_parquet(f"{C}/candidates.parquet", index=False); print("candidates", len(rows))

elif stage == "vlm":
    from rccascade.utils import vlm_config, dataset_config
    from rccascade.vlm.score import make_backend, score_rows
    from rccascade.vlm.diagnostics import _texts
    vcfg = vlm_config(); ds = dataset_config("dfire"); mcfg = vcfg["models"]["qwen3vl-4b"]
    c = pd.read_parquet(f"{C}/candidates.parquet"); fr = pd.read_parquet(f"{C}/frames.parquet")
    top = c.sort_values(["frame_idx", "score"], ascending=[True, False]).drop_duplicates("frame_idx")
    backend = make_backend("vllm", mcfg, seed=0)
    sc = score_rows(backend, top.to_dict("records"), fr.set_index("frame_idx").image.to_dict(), _texts(ds, "crop"), "crop",
                    vcfg.get("crop", {}), vcfg.get("scene", {}), int(mcfg.get("batch_size", 64)))
    out = f"{W}/vlm_scores/pyro_sdis/yolo26s/qwen3vl-4b/crop"; os.makedirs(out, exist_ok=True)
    sc.to_parquet(f"{out}/scores.parquet", index=False); print("scored", len(sc), "nan", int(sc.p_yes.isna().sum()))

elif stage == "eval":
    from scipy.stats import binom
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    def feats(ds):
        cdir = f"{W}/candidates/{ds}/yolo26s"
        c = pd.read_parquet(f"{cdir}/candidates.parquet"); fr = pd.read_parquet(f"{cdir}/frames.parquet")
        fr = fr[fr.split == "pool"].reset_index(drop=True); pos = pd.Series(np.arange(len(fr)), index=fr.frame_idx.values)
        c = c[c.frame_idx.isin(fr.frame_idx)].reset_index(drop=True); F = len(fr); f = pos[c.frame_idx.values].values; s = c.score.values
        fi = fr.set_index("frame_idx")
        area = (c.x2 - c.x1).clip(lower=1).values * (c.y2 - c.y1).clip(lower=1).values / (c.frame_idx.map(fi.width).values * c.frame_idx.map(fi.height).values)
        order = np.lexsort((-s, f)); rank = np.empty(len(s), int); st = np.r_[0, np.flatnonzero(np.diff(f[order])) + 1]
        for a, b in zip(st, np.r_[st[1:], len(order)]):
            rank[order[a:b]] = np.arange(b - a)
        X = pd.DataFrame(index=range(F)); mx = np.zeros(F); np.maximum.at(mx, f, s); X["mx"] = mx
        t3 = rank < 3; X["nor"] = 1 - np.exp(np.bincount(f[t3], weights=np.log(1 - np.clip(s[t3], 0, 0.999999)), minlength=F))
        for k in range(5):
            v = np.zeros(F); sel = rank == k; v[f[sel]] = s[sel]; X[f"top{k}"] = v
        for t in [0.1, 0.25, 0.5]:
            X[f"n{t}"] = np.bincount(f[s >= t], minlength=F)
        for cl in [0, 1]:
            v = np.zeros(F); sel = c.cls.values == cl; np.maximum.at(v, f[sel], s[sel]); X[f"maxc{cl}"] = v
        ma = np.zeros(F); np.maximum.at(ma, f, area); X["maxarea"] = ma
        am = np.zeros(F); m_ = area >= 0.001; np.maximum.at(am, f[m_], s[m_]); X["amax"] = am
        p = pd.read_parquet(f"{W}/vlm_scores/{ds}/yolo26s/qwen3vl-4b/crop/scores.parquet").set_index("cand_id").p_yes
        top = rank == 0; v = np.full(F, -1.0); pv = p.reindex(c.cand_id.values[top]).values; ok = ~np.isnan(pv)
        v[f[top][ok]] = pv[ok]; Xq = X.copy(); Xq["v0"] = v; Xq["vavail"] = (v >= 0).astype(int)
        H = fr.n_gt.values > 0; smoke = fr.n_gt_c1.values > 0
        return X, Xq, H, smoke, mx, 1000 * (v >= 0).mean()
    import hashlib
    Xd, Xdq, Hd, Sd_, mxd, _ = feats("dfire")
    cgd = pd.read_parquet(f"{W}/candidates/dfire/yolo26s/frames.parquet").query("split=='pool'").coarse_group.astype(str).values
    foldd = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 5 for x in cgd]); Xp, Xpq, Hp, Sp, mxp, calls = feats("pyro_sdis")
    def hull_fa(sc, H, pos, m):
        pts = [(1.0, 0.0), (0.0, 1.0)]
        for t in np.unique(np.quantile(sc, np.linspace(0, 1, 600))):
            a = sc >= t; pts.append(((~a[pos]).mean(), a[~H].mean()))
        pts = sorted(set(pts)); hull = []
        for q in pts:
            while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) <= 0:
                hull.pop()
            hull.append(q)
        h = np.array(hull); return 100 * float(np.interp(m, h[:, 0], h[:, 1]))
    models = {"detector max": (mxd, mxp)}
    for name, (A, B) in {"frame classifier": (Xd, Xp), "+ Qwen": (Xdq, Xpq)}.items():
        # D-Fire scores are cross-fitted on scene-clustered folds (used for calibration); the Pyro-SDIS scores come
        # from one model fitted on all D-Fire frames, with no Pyro-SDIS data seen
        sd = np.zeros(len(Hd))
        for k in range(5):
            tr = foldd != k
            sd[~tr] = HGB(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0).fit(A[tr], Hd[tr]).predict_proba(A[~tr])[:, 1]
        mdl = HGB(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0).fit(A, Hd)
        models[name] = (sd, mdl.predict_proba(B)[:, 1])
    rows = []
    for name, (sd, sp) in models.items():
        r = dict(arm=name, pyro_FA_at_smoke_miss10=round(hull_fa(sp, Hp, Sp, 0.10), 2), pyro_FA_at_smoke_miss20=round(hull_fa(sp, Hp, Sp, 0.20), 2))
        # thresholds calibrated on D-Fire only (exact binomial, fixed sequence, fire and smoke miss), applied to Pyro-SDIS
        th = np.r_[np.unique(np.quantile(sd, np.linspace(0, 1, 300))), np.inf]; A = sd[:, None] >= th[None, :]
        fire = pd.read_parquet(f"{W}/candidates/dfire/yolo26s/frames.parquet").query("split=='pool'").n_gt_c0.values > 0
        rng = np.random.default_rng(0); idx = rng.permutation(len(sd)); nd = int(0.3 * len(sd)); dv, ca = idx[:nd], idx[nd:]
        for al, be in [(0.01, 0.10), (0.02, 0.10), (0.05, 0.20)]:
            def risk(ix):
                a = A[ix]; return (a[~Hd[ix]].sum(0), int((~Hd[ix]).sum()), [((~a[m[ix]]).sum(0), int(m[ix].sum())) for m in (fire, Sd_)])
            k0, n0, ms = risk(dv); rd = np.maximum(k0 / n0 / al, np.max([k / n / be for k, n in ms], 0))
            k0, n0, ms = risk(ca); ok = []
            for j in np.argsort(rd, kind="stable"):
                p = max([binom.cdf(k0[j], n0, al)] + [binom.cdf(k[j], n, be) for k, n in ms])
                if p > 0.05: break
                ok.append(j)
            if ok:
                j = min(ok, key=lambda jj: k0[jj]); ap = sp >= th[j]
                r[f"a{al}_b{be}"] = f"pyro FA {100*ap[~Hp].mean():.1f}% smoke miss {100*(~ap[Sp]).mean():.1f}%"
            else:
                r[f"a{al}_b{be}"] = "abstained"
        rows.append(r)
    T = pd.DataFrame(rows); print(T.to_string(index=False))
    fl = {h: round(100 * float((mxp[~Hp] >= h).mean()), 2) for h in [0.3, 0.5, 0.6, 0.7, 0.8]}
    print("Pyro-SDIS frames", len(Hp), "hazard-free", int((~Hp).sum()), "VLM calls per 1k", round(calls), "floor", fl)
    T.to_csv(f"{R}/certify/crossdata_pyro_sdis.csv", index=False); json.dump(fl, open(f"{R}/certify/crossdata_floor.json", "w"))
