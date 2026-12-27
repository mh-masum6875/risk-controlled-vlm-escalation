"""Per-frame losses for every λ in the grid, computed once per (detector, VLM, view).

For frame i and setting λ:
    A_i   alerts raised          TP_i  alerts matched to a ground-truth object
    G_i   ground-truth objects   E_i   candidates sent to the VLM
    fa[i, λ]   = (A_i - TP_i) / max(1, A_i)              false-alert proportion (FDR-style)
    miss[i, λ] = (G_i - TP_i) / G_i  if G_i >= 1 else NaN  miss proportion
Both losses lie in [0, 1], which Learn then Test needs. Because candidates were matched one-to-one
to ground truth at extraction, an alerted duplicate of an already-matched object counts as a false
alert, the conservative choice.

Besides the main three-threshold table, `build_tables` attaches (all CPU-only, same row order):
    t.sig       (F, L) uint32 checksums of the alert set of every frame and setting; summed over a
                calibration set they identify settings with identical alert sets (effective hypotheses)
    t.extra     {"fused": table for the one-threshold fused-score policy (s * p >= theta)}
    t.by_class  {class id: table restricted to that alert class}, only when `frames` carries
                per-class ground-truth counts n_gt_c<k>
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .grid import Grid

FUSION = None  # set by the evaluator: learned fuse(s, p) fitted on det_val, else the product s * p

CAND_CAP = 30          # K in the pooled-precision loss (the extraction keeps at most 30 candidates per frame)
FUSED_THETAS = tuple(round(0.01 * i, 2) for i in range(1, 100))   # 99 thresholds on s * p
_MOD = 1 << 32


@dataclass
class PolicyGrid(Grid):
    """Grid of a one-parameter policy family (here: the fused score). `lo` holds the detector floor s_min,
    `hi` the threshold theta on s * p, `v` is unused."""
    kind: str = "fused"

    @property
    def is_detector_only(self) -> np.ndarray:
        return np.zeros(len(self.lo), bool)

    def describe(self, i: int) -> dict:
        return {"tau_lo": float(self.lo[i]), "tau_hi": float("nan"), "tau_v": float("nan"), "theta": float(self.hi[i])}


@dataclass
class LossTables:
    grid: Grid
    fa: np.ndarray        # (F, L) float32
    miss: np.ndarray      # (F, L) float32, NaN where n_gt == 0
    esc: np.ndarray       # (F, L) uint16  VLM calls
    alerts: np.ndarray    # (F, L) uint16
    tp: np.ndarray        # (F, L) uint16
    n_gt: np.ndarray      # (F,)
    groups: np.ndarray    # (F,) group labels
    domains: np.ndarray   # (F,)
    frame_ids: np.ndarray  # (F,)
    meta: dict = field(default_factory=dict)
    sig: np.ndarray | None = None                      # (F, L) uint32 alert-set checksums
    extra: dict = field(default_factory=dict)          # name -> LossTables (other policy families)
    by_class: dict = field(default_factory=dict)       # class id -> LossTables (same grid, one class)

    @property
    def n_frames(self) -> int:
        return len(self.n_gt)

    def subset(self, rows: np.ndarray) -> "LossTables":
        meta = dict(self.meta)
        if "frames_per_unit" in meta:
            meta["frames_per_unit"] = np.asarray(meta["frames_per_unit"])[rows]
        return LossTables(self.grid, self.fa[rows], self.miss[rows], self.esc[rows], self.alerts[rows],
                          self.tp[rows], self.n_gt[rows], self.groups[rows], self.domains[rows],
                          self.frame_ids[rows], meta,
                          None if self.sig is None else self.sig[rows],
                          {k: v.subset(rows) for k, v in self.extra.items()},
                          {k: v.subset(rows) for k, v in self.by_class.items()})


def _assemble(alerts, tp, esc, sig, n_gt, frames: pd.DataFrame, grid: Grid) -> LossTables:
    F = len(frames)
    A = alerts.astype(np.float32)
    TP = tp.astype(np.float32)
    fa = (A - TP) / np.maximum(A, 1.0)
    G = n_gt.astype(np.float32)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        miss = np.where(G > 0, (G - TP) / G, np.nan).astype(np.float32)
    return LossTables(grid, fa.astype(np.float32), miss, esc, alerts, tp, n_gt,
                      frames.group.astype(str).values,
                      frames.get("domain", pd.Series(["source"] * F)).astype(str).values,
                      frames.frame_id.astype(str).values, sig=sig)


def _weights(n: int) -> np.ndarray:
    """Fixed pseudo-random 32-bit weights, one per candidate (the same for every table of a pool)."""
    return np.random.default_rng(20261106).integers(1, _MOD, size=n, dtype=np.int64).astype(np.float64)


def _wsum(f: np.ndarray, w: np.ndarray, F: int) -> np.ndarray:
    return np.bincount(f, weights=w, minlength=F)


def build_tables(cands: pd.DataFrame, frames: pd.DataFrame, p_yes: np.ndarray, grid: Grid,
                 signatures: bool = True, extras: bool = True, by_class: bool = True) -> LossTables:
    """`frames` defines the row order; `cands.frame_idx` refers to frames.frame_idx; `p_yes` aligns with `cands`."""
    frames = frames.reset_index(drop=True)
    pos = pd.Series(np.arange(len(frames)), index=frames.frame_idx.values)
    keep = cands.frame_idx.isin(pos.index).values
    cands = cands[keep]
    p = np.asarray(p_yes, float)[keep]
    if np.isnan(p).any():
        p = np.where(np.isnan(p), 0.5, p)
    f = pos.loc[cands.frame_idx.values].values.astype(np.int64)
    s = cands.score.values.astype(np.float64)
    t = cands.is_true.values.astype(bool)
    F, L = len(frames), len(grid)
    n_gt = frames.n_gt.values.astype(np.int64)
    w = _weights(len(s)) if signatures else None

    alerts = np.zeros((F, L), np.uint16)
    tp = np.zeros((F, L), np.uint16)
    esc = np.zeros((F, L), np.uint16)
    sig = np.zeros((F, L), np.uint32) if signatures else None
    pairs: dict[tuple[float, float], list[int]] = {}
    for j in range(L):
        pairs.setdefault((grid.lo[j], grid.hi[j]), []).append(j)
    for (lo, hi), js in pairs.items():
        direct = s >= hi
        a_d = np.bincount(f[direct], minlength=F)
        tp_d = np.bincount(f[direct & t], minlength=F)
        sg_d = _wsum(f[direct], w[direct], F) if signatures else None
        band = (s >= lo) & (s < hi)
        e = np.bincount(f[band], minlength=F)
        for j in js:
            if np.isnan(grid.v[j]):
                alerts[:, j], tp[:, j] = a_d, tp_d
                if signatures:
                    sig[:, j] = np.mod(sg_d, _MOD).astype(np.uint32)
                continue
            acc = band & (p >= grid.v[j])
            alerts[:, j] = a_d + np.bincount(f[acc], minlength=F)
            tp[:, j] = tp_d + np.bincount(f[acc & t], minlength=F)
            esc[:, j] = e
            if signatures:
                sig[:, j] = np.mod(sg_d + _wsum(f[acc], w[acc], F), _MOD).astype(np.uint32)
    tab = _assemble(alerts, tp, esc, sig, n_gt, frames, grid)
    if extras:
        tab.extra["fused"] = build_fused_table(cands, frames, p, s_min=float(np.min(grid.lo)), signatures=signatures)
    if by_class and "cls" in cands.columns:
        ks = sorted(int(c[len("n_gt_c"):]) for c in frames.columns if c.startswith("n_gt_c") and c[len("n_gt_c"):].isdigit())
        if len(ks) > 1:
            cl = cands.cls.values.astype(int)
            for k in ks:
                sel = cl == k
                fr_k = frames.assign(n_gt=frames[f"n_gt_c{k}"].astype(int))
                tab.by_class[k] = build_tables(cands[sel], fr_k, p[sel], grid, signatures=False, extras=False,
                                               by_class=False)
    return tab


def build_fused_table(cands: pd.DataFrame, frames: pd.DataFrame, p: np.ndarray, s_min: float,
                      thetas=FUSED_THETAS, signatures: bool = True) -> LossTables:
    """One threshold on the fused score s * p. Every candidate with s >= s_min goes to the VLM (cost is
    constant in theta); a candidate raises an alert when s * p >= theta."""
    frames = frames.reset_index(drop=True)
    pos = pd.Series(np.arange(len(frames)), index=frames.frame_idx.values)
    f = pos.loc[cands.frame_idx.values].values.astype(np.int64)
    s = cands.score.values.astype(np.float64)
    t = cands.is_true.values.astype(bool)
    p = np.asarray(p, float)
    F, L = len(frames), len(thetas)
    w = _weights(len(s)) if signatures else None
    base = s >= s_min
    e = np.bincount(f[base], minlength=F)
    fused = FUSION(s, p) if FUSION is not None else s * p
    alerts = np.zeros((F, L), np.uint16)
    tp = np.zeros((F, L), np.uint16)
    esc = np.zeros((F, L), np.uint16)
    sig = np.zeros((F, L), np.uint32) if signatures else None
    for j, th in enumerate(thetas):
        acc = base & (fused >= th)
        alerts[:, j] = np.bincount(f[acc], minlength=F)
        tp[:, j] = np.bincount(f[acc & t], minlength=F)
        esc[:, j] = e
        if signatures:
            sig[:, j] = np.mod(_wsum(f[acc], w[acc], F), _MOD).astype(np.uint32)
    grid = PolicyGrid(np.full(L, s_min), np.array(thetas, float), np.full(L, np.nan), "fused")
    return _assemble(alerts, tp, esc, sig, frames.n_gt.values.astype(np.int64), frames, grid)


def aggregate_by_group(t: LossTables) -> LossTables:
    """Group-level units: average the losses inside each group (for correlated frames)."""
    groups, inv = np.unique(t.groups, return_inverse=True)
    n = len(groups)
    cnt = np.bincount(inv, minlength=n).astype(np.float32)

    def gmean(x):
        out = np.zeros((n, x.shape[1]), np.float32)
        np.add.at(out, inv, x.astype(np.float32))
        return out / cnt[:, None]

    miss_valid = ~np.isnan(t.miss)
    msum = np.zeros((n, t.miss.shape[1]), np.float32)
    np.add.at(msum, inv, np.nan_to_num(t.miss))
    mcnt = np.zeros((n, t.miss.shape[1]), np.float32)
    np.add.at(mcnt, inv, miss_valid.astype(np.float32))
    with np.errstate(invalid="ignore", divide="ignore"):
        miss = np.where(mcnt > 0, msum / np.maximum(mcnt, 1), np.nan).astype(np.float32)

    def gsum(x):
        out = np.zeros((n, x.shape[1]), np.float64)
        np.add.at(out, inv, x)
        return out

    dom = np.array([t.domains[inv == g][0] for g in range(n)])
    sig = None
    if t.sig is not None:
        sig = np.mod(gsum(t.sig.astype(np.float64)), _MOD).astype(np.uint32)
    out = LossTables(t.grid, gmean(t.fa), miss, gsum(t.esc) / cnt[:, None], gsum(t.alerts), gsum(t.tp),
                     np.bincount(inv, weights=t.n_gt, minlength=n), groups, dom, groups,
                     {**t.meta, "unit": "group", "frames_per_unit": cnt}, sig)
    out.extra = {k: aggregate_by_group(v) for k, v in t.extra.items()}
    out.by_class = {k: aggregate_by_group(v) for k, v in t.by_class.items()}
    return out


def frames_per_unit(t: LossTables) -> np.ndarray | None:
    v = t.meta.get("frames_per_unit")
    return None if v is None else np.asarray(v, float)
