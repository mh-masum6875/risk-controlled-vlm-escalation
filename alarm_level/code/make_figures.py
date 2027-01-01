"""Draw Figs. 1-4 of the manuscript from the result tables in ../results and the crops written by fig4_export.py.
usage: python make_figures.py [crop_dir]   (crop_dir defaults to ../results/fig4_crops)"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out"})

# Fig. 1: pipeline schematic
fig = plt.figure(figsize=(7.2, 2.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 30.5); ax.axis("off")
Y, H = 11, 18.5
boxes = [(1.0, 11.5, "Camera frame", "one image\nper decision"),
         (15.5, 14.0, "Detector", "YOLO26-S or\nRF-DETR-S;\ncandidates at\nconfidence ≥ 0.05"),
         (32.5, 14.5, "Top-ranked crop", "highest-scoring\ncandidate, padded\n1.5×; ≤ 1 verifier\ncall per frame"),
         (50.0, 13.5, "Verifier", "Qwen3-VL-4B;\nP(yes) from\nyes/no log-\nprobabilities"),
         (66.5, 14.0, "Frame score", "gradient-boosted\nfusion of detector\nsummaries and\nverifier score"),
         (83.5, 15.5, "Alert rule", "threshold set by\nexact binomial tests\n(δ = 0.05) for false-\nalert rate and\nper-class miss rate")]
for i, (x, w, t, b) in enumerate(boxes):
    fc, ec = ("#fbeee4", "#c55a11") if i == 5 else ("#eef3f8", "#1f4e79")
    ax.add_patch(FancyBboxPatch((x, Y), w, H, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, Y + H - 1.6, t, ha="center", va="top", fontsize=8, weight="bold")
    ax.text(x + w / 2, Y + H - 5.8, b, ha="center", va="top", fontsize=7, linespacing=1.3)
for (x, w, *_), (x2, *_) in zip(boxes[:-1], boxes[1:]):
    ax.add_patch(FancyArrowPatch((x + w + 0.9, Y + H / 2), (x2 - 0.9, Y + H / 2), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#333333"))
ax.add_patch(FancyArrowPatch((22.5, Y - 0.5), (73.5, Y - 0.5), connectionstyle="arc3,rad=0.2", arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#6B6B6B", ls="--"))
ax.text(48, 2.2, "Detector score summaries (maximum, noisy-OR, top five, threshold counts, per-class maxima) also enter the fusion step", ha="center", fontsize=7, color="#444444")
fig.savefig(f"{OUT}/fig1_pipeline.png", dpi=1200); plt.close(fig)

# Fig. 2: false-alert floor
FL = pd.read_csv(f"{RES}/false_alert_floor_curves.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.7))
styles = {"Merged YOLO26-S": ("#1f4e79", "-"), "Merged RF-DETR-S": ("#1f4e79", "--"), "Frozen YOLO26-S": ("#c55a11", "-"), "Frozen RF-DETR-S": ("#c55a11", "--")}
for name, (col, ls) in styles.items():
    d = FL[FL.pool == name]
    ax.fill_between(d.h, d.lo, d.hi, color=col, alpha=0.10, lw=0); ax.plot(d.h, d.floor, color=col, ls=ls, lw=1.4, label=name)
for a in [0.5, 1.0, 2.0]:
    ax.axhline(a, color="#6B6B6B", lw=0.7, ls=":", zorder=0)
ax.set_xlim(0.29, 0.96); ax.set_ylim(-0.1, 4.4)
ax.set_xlabel("Automatic-acceptance threshold $h$"); ax.set_ylabel("False-alert floor (%)")
h, l = ax.get_legend_handles_labels(); h.append(Line2D([], [], color="#6B6B6B", lw=0.7, ls=":")); l.append("Targets 0.5, 1, 2 %")
ax.legend(h, l, loc="upper right", handlelength=2.2)
fig.savefig(f"{OUT}/fig2_false_alert_floor.png", dpi=1200, bbox_inches="tight"); plt.close(fig)

# Fig. 3: intervention and verifier comparison
A = pd.concat([pd.read_csv(f"{RES}/intervention/{p}/ablation.csv") for p in ["dfire_cvall_yolo26s", "dfire_cvall_rfdetr-s", "dfire_yolo26s"]])
arms = ["none", "uncertain 0.1<=S<0.6", "confident S>=0.6", "random, confident budget", "all top-1", "permuted top-1", "strict veto"]
armlab = ["No verifier", "Uncertain only", "Confident only", "Random, same budget", "All top-ranked", "All, permuted", "Veto only"]
poolname = {"dfire_cvall/yolo26s": "Merged YOLO26-S", "dfire_cvall/rfdetr-s": "Merged RF-DETR-S", "dfire/yolo26s": "Frozen YOLO26-S"}
mk = {"Merged YOLO26-S": ("o", "#1f4e79"), "Merged RF-DETR-S": ("s", "#5b9bd5"), "Frozen YOLO26-S": ("^", "#c55a11"), "SH17 YOLO26-S": ("D", "#7f6000")}
vcols = ["none", "sup-yolofeat", "siglip-zeroshot", "siglip-probe", "qwen3vl-4b", "qwen3vl-4b+sup-yolofeat"]
V = {}
for n, p in [("Merged YOLO26-S", "dfire_cvall_yolo26s"), ("Merged RF-DETR-S", "dfire_cvall_rfdetr-s")]:
    fr = pd.read_csv(f"{RES}/verifier_comparison/{p}/frontier.csv").set_index("arm"); V[n] = fr.loc[vcols, "FA@all0.1"].values
V["SH17 YOLO26-S"] = [8.083, 5.932, np.nan, np.nan, 4.230, 3.467]  # SH17 run (frontier at 10 % miss)
vlab = ["No verifier", "Supervised head", "SigLIP zero-shot", "SigLIP probe", "Qwen3-VL-4B", "Qwen + supervised"]
fig = plt.figure(figsize=(7.2, 3.0)); a1 = fig.add_axes([0.17, 0.27, 0.31, 0.66]); a2 = fig.add_axes([0.66, 0.27, 0.31, 0.66])
off = {"Merged YOLO26-S": -0.22, "Merged RF-DETR-S": 0.0, "Frozen YOLO26-S": 0.22, "SH17 YOLO26-S": 0.22}
for pk, pn in poolname.items():
    d = A[A.pool == pk].set_index("arm").reindex(arms); m, c = mk[pn]
    a1.plot(d.FA10.values, np.arange(len(arms)) + off[pn], m, color=c, ms=4.5, mec="white", mew=0.4)
a1.set_yticks(range(len(arms))); a1.set_yticklabels(armlab); a1.invert_yaxis(); a1.set_xlabel("False alerts at 10 % miss (%)"); a1.set_xlim(-0.05, 1.5)
a1.xaxis.grid(True, color="#e6e6e6", lw=0.6); a1.set_axisbelow(True)
for pn, vals in V.items():
    m, c = mk[pn]; a2.plot(vals, np.arange(len(vlab)) + off[pn], m, color=c, ms=4.5, mec="white", mew=0.4)
a2.set_xscale("log"); a2.set_xticks([0.2, 0.5, 1, 2, 5, 10]); a2.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"]); a2.set_xlim(0.12, 14); a2.minorticks_off()
a2.set_yticks(range(len(vlab))); a2.set_yticklabels(vlab); a2.invert_yaxis(); a2.set_xlabel("False alerts at 10 % miss (%), log scale")
a2.xaxis.grid(True, color="#e6e6e6", lw=0.6); a2.set_axisbelow(True)
fig.legend([Line2D([], [], ls="", marker=mk[p][0], color=mk[p][1], ms=4.5, mec="white", mew=0.4) for p in mk], list(mk), loc="lower center", bbox_to_anchor=(0.55, 0.0), ncols=4)
for ax, L in [(a1, "a"), (a2, "b")]:
    ax.text(-0.5, 1.03, L, transform=ax.transAxes, fontsize=10, weight="bold")
fig.savefig(f"{OUT}/fig3_intervention_and_verifiers.png", dpi=1200); plt.close(fig)

# Fig. 4: example crops (written by fig4_export.py)
from PIL import Image
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "fig4_crops")
if os.path.exists(f"{d}/fig4_meta.csv"):
    M = pd.read_csv(f"{d}/fig4_meta.csv").set_index("key")
    order = ["a_fa_rejected", "b_fa_accepted", "c_weak_hazard_confirmed", "d_hazard_rejected"]
    head = ["Hazard-free frame:\nconfident box, low P(yes)", "Hazard-free frame:\nbenign flame, high P(yes)", "Annotated hazard:\nweak box, high P(yes)", "Annotated hazard:\nfire box, low P(yes)"]
    fmt = lambda p: "> 0.999" if p > 0.999 else ("< 0.001" if p < 0.001 else (f"{p:.3f}" if p > 0.99 else f"{p:.2f}"))
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.08, left=0.01, right=0.99, top=0.80, bottom=0.2))
    for ax, k, L, t in zip(axs, order, "abcd", head):
        r = M.loc[k]; im = Image.open(f"{d}/{k}.png"); w, h = im.size; ox, oy = (448 - w) / 2, (448 - h) / 2
        ax.imshow(im, extent=(ox, ox + w, oy + h, oy)); ax.set_xlim(0, 448); ax.set_ylim(448, 0); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.add_patch(Rectangle((ox + r.bx1, oy + r.by1), r.bx2 - r.bx1, r.by2 - r.by1, fill=False, lw=1.4, ec="#ffd400"))
        ax.set_title(r"$\bf{" + L + "}$  " + t, fontsize=8, loc="left")
        ax.text(0.5, -0.02, f"{['Fire', 'Smoke'][int(r.cls)]} box, score {r.score:.2f}\nQwen P(yes) {fmt(r.p_yes)}", transform=ax.transAxes, ha="center", va="top", fontsize=7)
    fig.savefig(f"{OUT}/fig4_qualitative_examples.png", dpi=1200); plt.close(fig)
print("figures written to", OUT)
