"""The finite set Λ of threshold triples λ = (τ_lo, τ_hi, τ_v).

Decision for a candidate with detector score s and VLM probability p:
    alert    if s >= τ_hi
    verify   if τ_lo <= s < τ_hi, and alert only if p >= τ_v
    discard  if s < τ_lo
Detector-only settings have τ_lo == τ_hi (no verification band, τ_v = NaN).
τ_hi = +inf means "never alert without the VLM".
The grid is fixed before seeing calibration data, as Learn then Test requires.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    lo: np.ndarray
    hi: np.ndarray
    v: np.ndarray

    def __len__(self) -> int:
        return len(self.lo)

    @property
    def is_detector_only(self) -> np.ndarray:
        return self.lo == self.hi

    def find(self, lo: float, hi: float, v: float | None) -> int:
        m = np.isclose(self.lo, lo) & (np.isclose(self.hi, hi) | ((self.hi == np.inf) & (hi == np.inf)))
        if v is None or np.isnan(v):
            m &= np.isnan(self.v)
        else:
            m &= np.isclose(self.v, v)
        idx = np.flatnonzero(m)
        if len(idx) != 1:
            raise KeyError(f"λ=({lo}, {hi}, {v}) is not in the grid")
        return int(idx[0])

    def describe(self, i: int) -> dict:
        return {"tau_lo": float(self.lo[i]), "tau_hi": float(self.hi[i]),
                "tau_v": None if np.isnan(self.v[i]) else float(self.v[i])}


def build_grid(taus, tau_vs, include_never: bool = True) -> Grid:
    taus = sorted(float(t) for t in taus)
    tau_vs = sorted(float(v) for v in tau_vs)
    lo, hi, v = [], [], []
    for t in taus:  # detector only
        lo.append(t), hi.append(t), v.append(np.nan)
    his = taus + ([np.inf] if include_never else [])
    for a in taus:
        for b in his:
            if b <= a:
                continue
            for c in tau_vs:
                lo.append(a), hi.append(b), v.append(c)
    return Grid(np.array(lo), np.array(hi), np.array(v))


def default_taus(step: float = 0.05, start: float = 0.05, stop: float = 0.95) -> list[float]:
    n = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 4) for i in range(n)]
