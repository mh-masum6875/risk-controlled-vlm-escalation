"""Lightweight supervised crop verifier, cross-fitted by fold.

Stage "export" (env with pyarrow): candidates + image paths -> cands.csv
Stage "embed"  (env with torch + ultralytics): frozen YOLO backbone embedding of each padded crop,
               then a logistic-regression verifier on [embedding, logit(score), class] trained on the
               other folds and applied to the held-out fold -> sup_scores.csv
Stage "save"   (env with pyarrow): sup_scores.csv -> vlm_scores/<ds>/<det>/<name>/crop/scores.parquet
usage: python sup_verifier.py <stage> <work_root> <ds> <det> <out_dir> [weights|siglip_model] [name] [scores_csv]
Stage "siglip" (env with torch + transformers): zero-shot SigLIP crop score and a cross-fitted SigLIP linear probe.
Folds: scene-clustered, hashed on coarse_group.
"""
import os, sys, time
import numpy as np, pandas as pd


def crop_view(img, box, pad=1.5, min_side=32, max_side=448, min_long_side=224):
    from PIL import Image
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max((x2 - x1) * pad, min_side); h = max((y2 - y1) * pad, min_side)
    l, t = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
    r, b = min(img.width, int(round(cx + w / 2))), min(img.height, int(round(cy + h / 2)))
    if r <= l or b <= t:
        l, t, r, b = 0, 0, img.width, img.height
    crop = img.crop((l, t, r, b)); long_side = max(crop.size)
    target = min(max(long_side, min_long_side), max_side)
    if target != long_side:
        sc = target / long_side
        crop = crop.resize((max(1, round(crop.width * sc)), max(1, round(crop.height * sc))), Image.BICUBIC)
    return crop

stage, root, ds, det, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
OLD = os.environ.get("RCC_OLD_ROOT", "/scr/user/mhmasum6875/RiskControlledCascade")  # root stored in candidate files
NEW = os.path.dirname(os.path.abspath(root))

if stage == "export":
    c = pd.read_parquet(f"{root}/candidates/{ds}/{det}/candidates.parquet")
    f = pd.read_parquet(f"{root}/candidates/{ds}/{det}/frames.parquet")
    f = f[f.split == "pool"]
    c = c[c.frame_idx.isin(f.frame_idx)].copy()
    c = c.sort_values(["frame_idx", "score"], ascending=[True, False]).drop_duplicates("frame_idx")   # top-1 candidate per frame
    img = f.set_index("frame_idx").image
    c["image"] = c.frame_idx.map(img).astype(str)
    if not os.path.exists(c.image.iloc[0]):
        c["image"] = c.image.str.replace(OLD, NEW, regex=False)
    import hashlib
    cg = c.frame_idx.map(f.set_index("frame_idx").coarse_group).astype(str)
    c["fold"] = [int(hashlib.md5(v.encode()).hexdigest(), 16) % 5 for v in cg]   # scene-clustered folds
    print("candidates", len(c), "exists", os.path.exists(c.image.iloc[0]), c.image.iloc[0])
    c[["cand_id", "frame_idx", "cls", "score", "x1", "y1", "x2", "y2", "is_true", "fold", "image"]].to_csv(f"{out}/cands.csv", index=False)

elif stage == "embed":
    import torch
    from PIL import Image
    from ultralytics import YOLO
    w = sys.argv[6]
    c = pd.read_csv(f"{out}/cands.csv")
    m = YOLO(w)
    E = None; t0 = time.time(); cache = {}
    order = np.argsort(c.image.values, kind="stable")
    bs = 256
    feats = [None] * len(c)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; ims = []
        for k in idx:
            p = c.image.iat[k]
            if p not in cache:
                cache.clear(); cache[p] = Image.open(p).convert("RGB")
            box = (c.x1.iat[k], c.y1.iat[k], c.x2.iat[k], c.y2.iat[k])
            ims.append(np.array(crop_view(cache[p], box).resize((224, 224)))[:, :, ::-1].copy())
        emb = m.embed(ims, imgsz=224, verbose=False, batch=len(ims))
        for k, e in zip(idx, emb):
            feats[k] = e.detach().float().cpu().numpy()
        if i % (bs * 40) == 0:
            print(f"embedded {i + len(idx)}/{len(c)} {time.time() - t0:.0f}s", flush=True)
    X = np.stack(feats).astype(np.float32)
    np.save(f"{out}/emb.npy", X)
    s = np.clip(c.score.values, 1e-4, 1 - 1e-4)
    cls = pd.get_dummies(c.cls.astype(int)).values.astype(np.float32)
    y = c.is_true.values.astype(np.float32)
    fold = c.fold.values
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p_out = np.zeros(len(c))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = np.hstack([(X - mu) / sd, np.log(s / (1 - s))[:, None], cls]).astype(np.float32)
        Zt, yt = torch.tensor(Z[tr], device=dev), torch.tensor(y[tr], device=dev)
        lin = torch.nn.Linear(Z.shape[1], 1).to(dev)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
        for ep in range(400):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Zt).squeeze(1), yt)
            loss.backward(); opt.step()
        with torch.no_grad():
            p_out[te] = torch.sigmoid(lin(torch.tensor(Z[te], device=dev)).squeeze(1)).cpu().numpy()
        print("fold", k, "train", int(tr.sum()), "test", int(te.sum()), "loss", round(float(loss), 4), flush=True)
    def roc_auc_score(yy, xx):
        yy = yy.astype(bool); r = np.empty(len(xx)); r[np.argsort(xx, kind="stable")] = np.arange(1, len(xx) + 1)
        n1 = yy.sum(); n0 = len(yy) - n1
        return (r[yy].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
    band = (s >= 0.2) & (s < 0.6)
    print("AUROC all sup %.3f det %.3f | band sup %.3f det %.3f" % (roc_auc_score(y, p_out), roc_auc_score(y, s),
          roc_auc_score(y[band], p_out[band]), roc_auc_score(y[band], s[band])))
    pd.DataFrame({"cand_id": c.cand_id, "p_yes": p_out}).to_csv(f"{out}/sup_scores.csv", index=False)

elif stage == "siglip":
    # zero-shot SigLIP crop score plus a cross-fitted linear probe on SigLIP image embeddings
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModel
    mid = sys.argv[6] if len(sys.argv) > 6 else "google/siglip-base-patch16-224"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(mid); model = AutoModel.from_pretrained(mid).to(dev).eval()
    c = pd.read_csv(f"{out}/cands.csv")
    names = {0: "fire", 1: "smoke"} if ds.startswith("dfire") else {0: "a gun", 1: "a knife"}
    texts = [f"a photo of {names[0]}", f"a photo of {names[1]}", "a photo of an ordinary scene with nothing dangerous",
             "a photo of a bright light or sunset", "a photo of clouds, fog or steam"]
    with torch.no_grad():
        ti = proc(text=texts, padding="max_length", return_tensors="pt").to(dev)
        T = model.get_text_features(**ti); T = T / T.norm(dim=-1, keepdim=True)
    order = np.argsort(c.image.values, kind="stable"); cache = {}; feats = [None] * len(c); zs = np.zeros(len(c)); t0 = time.time()
    for i in range(0, len(order), 256):
        idx = order[i:i + 256]; ims = []
        for k in idx:
            p = c.image.iat[k]
            if p not in cache:
                cache.clear(); cache[p] = Image.open(p).convert("RGB")
            ims.append(crop_view(cache[p], (c.x1.iat[k], c.y1.iat[k], c.x2.iat[k], c.y2.iat[k])))
        with torch.no_grad():
            ii = proc(images=ims, return_tensors="pt").to(dev)
            V = model.get_image_features(**ii); V = V / V.norm(dim=-1, keepdim=True)
            logits = (V @ T.T) * model.logit_scale.exp() + model.logit_bias
            pr = torch.softmax(logits, dim=-1).cpu().numpy()
        for j, k in enumerate(idx):
            feats[k] = V[j].float().cpu().numpy(); zs[k] = pr[j, int(c.cls.iat[k])]
        if i % (256 * 40) == 0:
            print(f"siglip {i + len(idx)}/{len(c)} {time.time() - t0:.0f}s", flush=True)
    X = np.stack(feats).astype(np.float32); np.save(f"{out}/siglip_emb.npy", X)
    s = np.clip(c.score.values, 1e-4, 1 - 1e-4); y = c.is_true.values.astype(np.float32); fold = c.fold.values
    cls = pd.get_dummies(c.cls.astype(int)).values.astype(np.float32); p_out = np.zeros(len(c))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = np.hstack([(X - mu) / sd, np.log(s / (1 - s))[:, None], cls]).astype(np.float32)
        Zt, yt = torch.tensor(Z[tr], device=dev), torch.tensor(y[tr], device=dev)
        lin = torch.nn.Linear(Z.shape[1], 1).to(dev); opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
        for ep in range(400):
            opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Zt).squeeze(1), yt); loss.backward(); opt.step()
        with torch.no_grad():
            p_out[te] = torch.sigmoid(lin(torch.tensor(Z[te], device=dev)).squeeze(1)).cpu().numpy()
    pd.DataFrame({"cand_id": c.cand_id, "p_yes": zs}).to_csv(f"{out}/siglip_zs_scores.csv", index=False)
    pd.DataFrame({"cand_id": c.cand_id, "p_yes": p_out}).to_csv(f"{out}/siglip_probe_scores.csv", index=False)
    print("done siglip", len(c), f"{time.time() - t0:.0f}s")

elif stage == "save":
    name = sys.argv[7] if len(sys.argv) > 7 else "sup-yolofeat"
    d = f"{root}/vlm_scores/{ds}/{det}/{name}/crop"
    os.makedirs(d, exist_ok=True)
    src = sys.argv[8] if len(sys.argv) > 8 else "sup_scores.csv"
    pd.read_csv(f"{out}/{src}").to_parquet(f"{d}/scores.parquet", index=False)
    print("saved", d)
