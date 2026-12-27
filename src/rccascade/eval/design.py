"""Evaluation design: reservoir partitions.

For each partition r = 1..P the pool is split at random, whole groups at a time, into a calibration reservoir
(`reservoir_fraction`, 50%) and a test reservoir. Calibration sets of exactly n units (whole groups until the cumulative size reaches n, then random units of the
last group are dropped) are drawn without replacement from the
calibration reservoir only (`draws_per_partition` draws per n and partition, 10 by default, so 200 splits per n for
P = 20). Violation is judged on the WHOLE test reservoir.

Config keys (configs/experiment.yaml): partitions, draws_per_partition, reservoir_fraction, max_cal_fraction (n is
at most this share of the calibration reservoir; 0.5 in the protocol), min_cal_units (250 in the protocol),
min_test_units, calibration_sizes, test_subsample (descriptive random test subsample, 300).
`n_splits` (splits per n) overrides `partitions`: partitions = ceil(n_splits / draws_per_partition).
Code defaults are permissive (max_cal_fraction 1, min_cal_units 0) so that tiny test pools still run.
"""
from __future__ import annotations

import math

import numpy as np


def deltas(exp: dict) -> list[float]:
    d = exp["targets"].get("delta", 0.1)
    return [float(x) for x in (d if isinstance(d, (list, tuple)) else [d])]


def main_delta(exp: dict) -> float:
    v = exp.get("figures", {}).get("delta")
    return float(v) if v is not None else deltas(exp)[0]


def design(exp: dict) -> dict:
    D = int(exp.get("draws_per_partition", 10))
    if "n_splits" in exp and exp["n_splits"]:
        n_splits = int(exp["n_splits"])
        D = max(1, min(D, n_splits))
        P = math.ceil(n_splits / D)
    else:
        P = int(exp.get("partitions", 20))
    return {"partitions": P, "draws": D, "reservoir_fraction": float(exp.get("reservoir_fraction", 0.5)),
            "max_cal_fraction": float(exp.get("max_cal_fraction", 1.0)), "min_cal_units": int(exp.get("min_cal_units", 0)),
            "min_test_units": int(exp.get("min_test_units", 300)), "test_subsample": int(exp.get("test_subsample", 300)),
            "seed": int(exp.get("seed", 0))}


def group_split(groups: np.ndarray, n_cal: int, rng: np.random.Generator,
                exact: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Random calibration rows made of whole groups; the rest is test.

    Whole groups are drawn in random order until the cumulative size reaches `n_cal`. With `exact=False` (used for
    the reservoir partition, where only "about half" is wanted) all rows of those groups are returned. With
    `exact=True` (calibration sets) the last group added is trimmed: random rows of that group are
    dropped so that the calibration set holds exactly `n_cal` rows (or all rows if the pool has fewer). Dropped rows
    are returned on the test side. Because the groups are chosen before the size is known, the stopping rule
    depends on the group sizes, but the realised size is `n_cal` in every split.
    """
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = rng.permutation(len(uniq))
    cum = np.cumsum(counts[order])
    k = min(int(np.searchsorted(cum, n_cal)) + 1, len(uniq))
    chosen = np.zeros(len(uniq), bool)
    chosen[order[:k]] = True
    cal = np.flatnonzero(chosen[inv])
    if exact and len(cal) > n_cal:
        last = order[k - 1]
        last_rows = np.flatnonzero(inv == last)
        drop = rng.choice(last_rows, size=len(cal) - int(n_cal), replace=False)
        cal = np.setdiff1d(cal, drop, assume_unique=True)
    test = np.setdiff1d(np.arange(len(groups)), cal, assume_unique=True)
    return cal, test


def partition_groups(groups: np.ndarray, fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, bool]:
    """Split positions 0..len(groups)-1 into two parts of whole groups.

    The first part holds about `fraction` of the rows: groups are taken in random order and the crossing group is
    included or left out, whichever lands closer to the target size. Both parts are non-empty. Rows inside a part
    are returned in random order (the betting p-values bet along this order). Returns (first, second,
    group_level). With fewer than two groups no group-level split exists and a split over rows is returned with
    group_level False (the independence between the parts then holds only approximately).
    """
    n = len(groups)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(uniq) < 2:
        perm = rng.permutation(n)
        n1 = min(max(1, int(round(fraction * n))), max(1, n - 1)) if n > 1 else n
        return perm[:n1], perm[n1:], False
    order = rng.permutation(len(uniq))
    cum = np.cumsum(counts[order])
    target = fraction * n
    k = int(np.searchsorted(cum, target))            # first index with cum >= target
    take = k + 1
    if k > 0 and abs(cum[k - 1] - target) <= abs(cum[k] - target):
        take = k                                    # leaving the crossing group out is closer
    take = int(min(max(take, 1), len(uniq) - 1))
    first_g = np.zeros(len(uniq), bool)
    first_g[order[:take]] = True
    first = np.flatnonzero(first_g[inv])
    second = np.flatnonzero(~first_g[inv])
    return rng.permutation(first), rng.permutation(second), True


def allowed_sizes(sizes, n_reservoir: int, dz: dict) -> list[int]:
    return [int(n) for n in sizes if dz["min_cal_units"] <= n <= dz["max_cal_fraction"] * n_reservoir]
