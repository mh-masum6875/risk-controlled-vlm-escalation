"""Fig. 6: candidate crops from the escalation band, as shown to the verifier.
usage: python -I verifier_examples.py <work_root> <out_dir> [select | draw] [old_prefix=new_prefix]

select   lists, for the RF-DETR-S pools of CCTV-Gun and D-Fire, the candidates inside the escalation band
         (0.15 < s < 0.6) with a valid VLM answer and a box of at least 48 px on each side, in four groups
         (true with p >= 0.9, false with p <= 0.1, false with p >= 0.9, true with p <= 0.1), and samples five
         per group with a fixed seed (examples.csv). The six panels of the figure were selected from this list by inspection.
draw     crops the six candidates of the figure (padded to 1.5 times the box, at least 32 px, as in the
         verifier's crop view) and draws the 2 x 3 grid (verifier_examples.png, 1200 dpi).
The frames table stores absolute image paths; old_prefix=new_prefix rewrites them for another machine.
Dataset classes: D-Fire 0 = fire, 1 = smoke; CCTV-Gun 0 = handgun."""
import os, sys
import numpy as np, pandas as pd
from PIL import Image
work, out = sys.argv[1:3]
mode = sys.argv[3] if len(sys.argv) > 3 else "draw"
remap = sys.argv[4].split("=", 1) if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)
DET = "rfdetr-s"

def load(pool):
    fr = pd.read_parquet(f"{work}/candidates/{pool}/{DET}/frames.parquet")[["frame_idx", "image"]]
    ca = pd.read_parquet(f"{work}/candidates/{pool}/{DET}/candidates.parquet")
    sc = pd.read_parquet(f"{work}/vlm_scores/{pool}/{DET}/qwen3vl-4b/crop/scores.parquet")[["cand_id", "p_yes", "no_answer"]]
    d = ca.merge(sc, on="cand_id").merge(fr, on="frame_idx")
    d["bw"] = d.x2 - d.x1; d["bh"] = d.y2 - d.y1
    return d

if mode == "select":
    sel = []
    for pool in ["cctv_gun_cvall", "dfire_cvall"]:
        d = load(pool)
        band = d[(d.score > 0.15) & (d.score < 0.6) & (~d.no_answer.astype(bool)) & (d.bw >= 48) & (d.bh >= 48)]
        groups = {"true_accepted": band[(band.is_true == 1) & (band.p_yes >= 0.9)],
                  "false_rejected": band[(band.is_true == 0) & (band.p_yes <= 0.1)],
                  "false_accepted": band[(band.is_true == 0) & (band.p_yes >= 0.9)],
                  "true_rejected": band[(band.is_true == 1) & (band.p_yes <= 0.1)]}
        for k, v in groups.items():
            v = v.sort_values("cand_id").drop_duplicates("frame_idx")
            sel.append(v.sample(min(5, len(v)), random_state=0).assign(pool=pool, group=k))
            print(pool, k, len(v))
    pd.concat(sel)[["pool", "group", "cand_id", "cls", "score", "p_yes", "image", "x1", "y1", "x2", "y2"]].to_csv(f"{out}/examples.csv", index=False)
    sys.exit()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
PANELS = [[("cctv_gun_cvall", 1694), ("cctv_gun_cvall", 2311), ("cctv_gun_cvall", 459)],
          [("dfire_cvall", 68782), ("dfire_cvall", 73840), ("dfire_cvall", 36481)]]
OUTCOME = ["Alerted (correct)", "Discarded (correct)", "Missed (error)"]
COLS = ["True object, VLM: yes", "Look-alike, VLM: no", "True object, VLM: no"]
ROWS = ["CCTV-Gun (handgun)", "D-Fire (fire)"]

def crop(r):
    path = r.image if remap is None else r.image.replace(remap[0], remap[1], 1)
    im = Image.open(path).convert("RGB"); W, H = im.size
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    w, h = max((r.x2 - r.x1) * 1.5, 32), max((r.y2 - r.y1) * 1.5, 32)
    c = im.crop((max(0, cx - w / 2), max(0, cy - h / 2), min(W, cx + w / 2), min(H, cy + h / 2)))
    c.thumbnail((400, 300), Image.LANCZOS)
    box = Image.new("RGB", (400, 300), (242, 242, 242)); box.paste(c, ((400 - c.width) // 2, (300 - c.height) // 2))
    return box

def fmt_p(p):
    return "p < 0.01" if p < 0.01 else f"p = {p:.2f}"

tabs = {pool: load(pool).set_index("cand_id") for pool in ["cctv_gun_cvall", "dfire_cvall"]}
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9})
fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.0), layout="constrained")
for i in range(2):
    for j in range(3):
        pool, cid = PANELS[i][j]; r = tabs[pool].loc[cid]; ax = axs[i, j]
        ax.imshow(crop(r), interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6); s.set_color("#6B6B6B")
        ax.set_xlabel(f"s = {r.score:.2f}, {fmt_p(r.p_yes)}\n{OUTCOME[j]}")
        if i == 0:
            ax.set_title(COLS[j], fontweight="bold")
        if j == 0:
            ax.set_ylabel(ROWS[i])
fig.savefig(f"{out}/verifier_examples.png", dpi=1200, bbox_inches="tight", facecolor="white")
print("wrote", f"{out}/verifier_examples.png")
