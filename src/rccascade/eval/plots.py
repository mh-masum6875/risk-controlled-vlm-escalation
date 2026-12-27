"""Paper figures from `splits.parquet` files. Saved as PDF (for LaTeX/Word) and PNG.

    fig_validity     realised false-alert rate across splits per method, with the target and the
                     share of splits that broke it (RQ1)
    fig_cost         VLM calls per 1,000 frames and infeasible share against the target α (RQ2)
    fig_ncal         VLM calls against calibration-set size (RQ2)
    fig_shift        violation share after a dataset shift and after recalibration (RQ4)

Colours: the first three colours of a CVD-validated categorical palette, each method also carrying
its own marker so the figures survive grayscale printing.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .design import main_delta  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SERIES = {"ours_bonf": "#2a78d6", "verify_all": "#1baf7a", "det_ltt": "#eb6834", "ours_pt": "#2a78d6",
          "ours_transfer": "#e87ba4"}  # transfer only appears beside the blue methods (validated pair)
MARKERS = {"ours_bonf": "o", "ours_pt": "D", "verify_all": "s", "det_ltt": "^", "ours_transfer": "v"}
LINESTYLES = {"ours_bonf": "-", "ours_pt": "--", "verify_all": "-", "det_ltt": "-", "ours_transfer": "-"}
NEUTRAL = "#9a9893"
LABELS = {
    "det_f1": "Detector, best F1", "det_empirical": "Detector, empirical", "det_ltt": "Detector + LTT",
    "verify_all": "Verify all + LTT", "fixed_band": "Fixed band", "cascade_empirical": "Cascade, empirical",
    "ours_bonf": "Cascade + LTT (ours)", "ours_pt": "Cascade + Pareto LTT (ours)",
    "ours_lo_only": "Ours, no direct alerts", "ours_hi_only": "Ours, verify all below τ_hi",
    "ours_transfer": "Old-domain shortlist (ours)",
}
DATASET_LABELS = {"sh17": "SH17 (no helmet)", "cctv_gun": "CCTV-Gun (handgun)", "dfire": "D-Fire (fire/smoke)",
                  "synthetic": "Synthetic pool"}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 300,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return paths


def _pick(df: pd.DataFrame, alpha=None, beta="any", n_cal=None) -> pd.DataFrame:
    d = df
    if alpha is not None:
        d = d[np.isclose(d.alpha, alpha)]
    if beta != "any":
        d = d[d.beta.isna()] if beta is None else d[np.isclose(d.beta.astype(float), beta)]
    if n_cal is not None:
        d = d[d.n_cal_target == n_cal]
    return d


def _ncal_for(d: pd.DataFrame, n_cal: int) -> int:
    """n_cal if this dataset has it, else its largest size below it (else its smallest): a small
    pool skips the larger calibration sizes, and its panel should still show something."""
    have = sorted(int(x) for x in d.n_cal_target.dropna().unique())
    if not have or n_cal in have:
        return n_cal
    below = [x for x in have if x <= n_cal]
    return below[-1] if below else have[0]


def _title(ds: str, n_used: int, n_cal: int) -> str:
    label = DATASET_LABELS.get(ds, ds)
    return label if n_used == n_cal else f"{label} (n = {n_used})"


def _hbox(ax, vals, y, col):
    kw = dict(positions=[y], widths=0.55, patch_artist=True, showfliers=False,
              medianprops=dict(color=INK, linewidth=1.2), whiskerprops=dict(color=col, linewidth=1),
              capprops=dict(color=col, linewidth=1), boxprops=dict(facecolor=col, alpha=0.18, edgecolor=col))
    try:
        ax.boxplot(vals, orientation="horizontal", **kw)
    except TypeError:  # matplotlib < 3.10
        ax.boxplot(vals, vert=False, **kw)


def fig_validity(df: pd.DataFrame, out: Path, alpha: float, beta: float | None, n_cal: int,
                 methods=("det_f1", "det_empirical", "fixed_band", "cascade_empirical", "det_ltt", "verify_all", "ours_bonf", "ours_pt"),
                 delta: float | None = None) -> list[Path]:
    """Methods as rows, realised false-alert rate along x, one panel per dataset.

    The column at the right of each panel is the share of all splits that broke a target (α or β);
    a split where the method returned no setting counts as safe (Proposition 1). Compare it with δ.
    """
    _style()
    from .methods import GUARANTEED
    datasets = list(dict.fromkeys(df.dataset))
    ms = [m for m in methods if m in set(df.method)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.9 * len(datasets) + 1.4, 0.32 * len(ms) + 1.3),
                             squeeze=False, sharey=True, gridspec_kw={"wspace": 0.45})
    ys = np.arange(len(ms))[::-1]
    for ax, ds in zip(axes[0], datasets):
        n_ds = _ncal_for(df[df.dataset == ds], n_cal)
        d = _pick(df[df.dataset == ds], alpha, beta, n_ds)
        for y, m in zip(ys, ms):
            sub = d[d.method == m]
            feas = sub[~sub.infeasible.astype(bool)]
            vals = feas.R_FA.dropna().values
            if len(vals) == 0:
                ax.annotate("no valid setting", (alpha, y), ha="right", va="center", fontsize=7, color=INK2,
                            xytext=(-4, 0), textcoords="offset points")
                txt = "–"
            else:
                _hbox(ax, vals, y, SERIES["ours_bonf"] if m in GUARANTEED else NEUTRAL)
                # share of ALL splits over a target; a split with no setting deploys nothing and
                # counts as safe, exactly as in Proposition 1
                txt = f"{100 * sub.violation.fillna(False).astype(bool).mean():.0f}%"
            ax.annotate(txt, (1.0, y), xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=7.5,
                        color=INK, xytext=(6, 0), textcoords="offset points")
        ax.annotate("over α\nor β", (1.0, 1.0), xycoords="axes fraction", ha="left", va="bottom", fontsize=7,
                    color=INK2, xytext=(6, 2), textcoords="offset points")
        ax.axvline(alpha, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"α = {alpha:g}", (alpha, 1.0), xycoords=("data", "axes fraction"), ha="right", va="bottom",
                    fontsize=7.5, color=INK2, xytext=(-3, 2), textcoords="offset points")
        ax.set_title(_title(ds, n_ds, n_cal), color=INK, pad=16, loc="left")
        ax.set_xlabel("Realised false-alert rate")
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, alpha * 0.9), max(hi, alpha * 1.05))
    axes[0][0].set_yticks(ys, [LABELS.get(m, m) for m in ms])
    axes[0][0].set_ylim(-0.6, len(ms) - 0.4)
    return _save(fig, out, "fig_validity")


def _line(ax, x, y, m, label=True):
    ax.plot(x, y, color=SERIES[m], marker=MARKERS[m], markersize=4.5, linestyle=LINESTYLES[m],
            markeredgecolor=SURFACE, markeredgewidth=1.0, label=LABELS[m] if label else None)


def fig_cost(df: pd.DataFrame, out: Path, beta: float | None, n_cal: int,
             methods=("ours_bonf", "verify_all", "det_ltt")) -> list[Path]:
    _style()
    datasets = list(dict.fromkeys(df.dataset))
    fig, axes = plt.subplots(2, len(datasets), figsize=(3.2 * len(datasets), 4.2), squeeze=False, sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, ds in enumerate(datasets):
        n_ds = _ncal_for(df[df.dataset == ds], n_cal)
        d = _pick(df[df.dataset == ds], None, beta, n_ds)
        for m in methods:
            s = d[d.method == m]
            if s.empty:
                continue
            g = s.groupby("alpha")
            calls = g.apply(lambda x: x.loc[~x.infeasible.astype(bool), "calls_per_1k"].mean(), include_groups=False)
            infeas = g.infeasible.apply(lambda x: x.astype(bool).mean())
            _line(axes[0][j], calls.index, calls.values, m)
            _line(axes[1][j], infeas.index, 100 * infeas.values, m, label=False)
        axes[0][j].set_ylim(bottom=0)
        axes[0][j].set_title(_title(ds, n_ds, n_cal), color=INK)
        axes[1][j].set_xlabel("Target false-alert rate α")
        axes[1][j].set_ylim(-5, 105)
    axes[0][0].set_ylabel("VLM calls per 1,000 frames")
    axes[1][0].set_ylabel("Splits with no\nvalid setting (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 1.04), ncol=len(methods), fontsize=8)
    fig.text(0.01, 1.07, f"VLM cost and feasibility against the target (n = {n_cal} calibration frames, β = {beta})",
             fontsize=9.5, color=INK, ha="left")
    fig.tight_layout()
    return _save(fig, out, "fig_cost")


def fig_ncal(df: pd.DataFrame, out: Path, alpha: float, beta: float | None,
             methods=("ours_bonf", "ours_pt", "verify_all")) -> list[Path]:
    _style()
    datasets = list(dict.fromkeys(df.dataset))
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.2 * len(datasets), 2.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = _pick(df[df.dataset == ds], alpha, beta, None)
        for m in methods:
            s = d[(d.method == m) & ~d.infeasible.astype(bool)]
            if s.empty:
                continue
            c = s.groupby("n_cal_target").calls_per_1k.mean()
            _line(ax, c.index, c.values, m)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ns = sorted(d.n_cal_target.unique())
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("Calibration frames")
        ax.set_title(DATASET_LABELS.get(ds, ds), color=INK)
    axes[0][0].set_ylabel("VLM calls per 1,000 frames")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 1.1), ncol=len(methods), fontsize=8)
    fig.text(0.01, 1.13, f"VLM calls against calibration-set size (α = {alpha:g}, β = {beta})",
             fontsize=10, color=INK, ha="left")
    fig.tight_layout()
    return _save(fig, out, "fig_ncal")


def _draw_shift(ax, ax2, d: pd.DataFrame, alpha, beta, delta, methods) -> None:
    rec = d[d.scenario == "target_recal"]
    ref = d[(d.scenario == "source_to_target") & (d.method == "ours_bonf")]
    for m in methods:
        s = rec[rec.method == m]
        if s.empty:
            continue
        g = s.groupby("k_target")
        viol = g.violation.apply(lambda x: x.fillna(False).astype(bool).mean())
        infeas = g.infeasible.apply(lambda x: x.astype(bool).mean())
        _line(ax, viol.index, 100 * viol.values, m)
        _line(ax2, infeas.index, 100 * infeas.values, m, label=False)
    if not ref.empty:
        rv = 100 * ref.violation.fillna(False).astype(bool).mean()
        ax.axhline(rv, color=INK2, linewidth=1, linestyle=(0, (2, 2)))
        ax.annotate(f"calibrated on the old domain only: {rv:.0f}%", (0.0, rv), xycoords=("axes fraction", "data"),
                    fontsize=7, color=INK2, va="bottom", xytext=(3, 2), textcoords="offset points")
    ax.axhline(100 * delta, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"allowed: δ = {100 * delta:.0f}%", (1.0, 100 * delta), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=7.5, color=INK2, xytext=(0, 2), textcoords="offset points")
    for a_ in (ax, ax2):
        a_.set_xscale("log")
        ks = sorted(rec.k_target.dropna().unique())
        if ks:
            a_.set_xticks(ks, [str(int(k)) for k in ks])
        a_.minorticks_off()
        a_.set_xlabel("Labelled frames from the new domain")
        a_.set_ylim(-4, 104)
    ax.set_ylabel("Splits over a target (%)")
    ax2.set_ylabel("Splits with no valid setting (%)")


def _rotation_label(ds: str) -> str:
    return "held-out source " + ds.replace("cctv_gun_shift_loso_", "").upper() if ds.startswith("cctv_gun_shift_loso_") else ds


def fig_shift(df: pd.DataFrame, out: Path, alpha: float, beta: float | None, delta: float,
              methods=("ours_transfer", "ours_pt", "ours_bonf")) -> list[Path]:
    """Left: share of all splits over a target (no setting counts as safe). Right: share with no valid setting.
    One row of panels per shift dataset (the three leave-one-source-out rotations are never pooled).

    The dashed line on the left is the violation share of ours_bonf calibrated on the source domain only.
    """
    _style()
    d = _pick(df, alpha, beta, None)
    dss = sorted(d.dataset.unique()) if "dataset" in d.columns and d.dataset.nunique() > 1 else [None]
    fig, axes = plt.subplots(len(dss), 2, figsize=(7.2, 2.9 * len(dss)), gridspec_kw={"wspace": 0.3, "hspace": 0.55}, squeeze=False)
    for i, ds in enumerate(dss):
        _draw_shift(axes[i][0], axes[i][1], d if ds is None else d[d.dataset == ds], alpha, beta, delta, methods)
        if ds is not None:
            axes[i][0].set_title(_rotation_label(ds), fontsize=8.5, loc="left", color=INK)
    fig.subplots_adjust(top=0.78 if len(dss) == 1 else 0.9)
    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.92 if len(dss) == 1 else 0.96), ncol=len(h), fontsize=7.5)
    fig.text(0.01, 0.99, f"Recalibrating after a dataset shift (α = {alpha:g}, β = {beta})", fontsize=9.5,
             color=INK, ha="left", va="top")
    return _save(fig, out, "fig_shift")


def _at_delta(df: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Keep the rows of one delta (results written before the delta sweep have no delta column)."""
    return df[np.isclose(df.delta.astype(float), delta)] if "delta" in df.columns else df


def make_all(splits: pd.DataFrame, out: Path, exp: dict, shift: pd.DataFrame | None = None) -> list[Path]:
    fig_cfg = exp.get("figures", {})
    alpha = fig_cfg.get("alpha", 0.1)
    beta = fig_cfg.get("beta", 0.2)
    n_cal = fig_cfg.get("n_cal", 1000)
    if n_cal not in set(splits.n_cal_target):
        n_cal = int(max(splits.n_cal_target))
    delta = main_delta(exp)
    splits = _at_delta(splits, delta)
    shift = None if shift is None else _at_delta(shift, delta)
    paths = []
    paths += fig_validity(splits, out, alpha, beta, n_cal, delta=delta)
    paths += fig_cost(splits, out, beta, n_cal)
    if splits.n_cal_target.nunique() > 1:
        paths += fig_ncal(splits, out, alpha, beta)
    if shift is not None and not shift.empty:
        paths += fig_shift(shift, out, alpha, beta, delta)
    return paths
