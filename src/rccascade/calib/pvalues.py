"""Valid p-values for H0: R(λ) > α from n i.i.d. losses in [0, 1] with empirical mean R̂.

Hoeffding:  p = exp(-n · h(min(R̂, α), α)),  h(a, b) = a log(a/b) + (1-a) log((1-a)/(1-b))
Bentkus:    p = e · P(Binomial(n, α) <= ceil(n R̂))
Hoeffding–Bentkus (Bates et al. 2021; Angelopoulos et al., Learn then Test): the minimum of the two.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def _kl_bernoulli(a: np.ndarray, b: float) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(a > 0, a * np.log(a / b), 0.0)
        t2 = np.where(a < 1, (1 - a) * np.log((1 - a) / (1 - b)), 0.0)
    return t1 + t2


def hoeffding_pvalue(rhat, n: int, alpha: float) -> np.ndarray:
    rhat = np.asarray(rhat, float)
    if n <= 0:
        return np.ones_like(rhat)
    return np.exp(-n * _kl_bernoulli(np.minimum(rhat, alpha), alpha))


def bentkus_pvalue(rhat, n: int, alpha: float) -> np.ndarray:
    rhat = np.asarray(rhat, float)
    if n <= 0:
        return np.ones_like(rhat)
    k = np.ceil(n * rhat - 1e-9)
    return np.e * binom.cdf(k, n, alpha)


def hb_pvalue(rhat, n: int, alpha: float) -> np.ndarray:
    rhat = np.asarray(rhat, float)
    p = np.minimum(hoeffding_pvalue(rhat, n, alpha), bentkus_pvalue(rhat, n, alpha))
    p = np.where(np.isnan(rhat), 1.0, p)
    return np.clip(p, 0.0, 1.0)


PVALUES = {"hb": hb_pvalue, "hoeffding": hoeffding_pvalue, "bentkus": lambda r, n, a: np.minimum(1.0, bentkus_pvalue(r, n, a))}


def required_n(alpha: float, rhat: float, delta: float, m: int = 1, method: str = "hb", n_max: int = 20000) -> int | None:
    """Smallest n at which the p-value for empirical risk `rhat` reaches delta / m (Bonferroni over m settings).

    The Bentkus term is not monotone in n (the ceiling), so this is the first n that reaches the level.
    Returns None when no n <= n_max does. Used for the required-calibration-size data.
    """
    if rhat >= alpha:
        return None
    n = np.arange(1, n_max + 1)
    kl = _kl_bernoulli(np.full(n.shape, min(rhat, alpha)), alpha)
    hoeff = np.exp(-n * kl)
    bent = np.e * binom.cdf(np.ceil(n * rhat - 1e-9), n, alpha)
    pv = {"hb": np.minimum(hoeff, bent), "hoeffding": hoeff, "bentkus": bent}[method]
    ok = np.flatnonzero(pv <= delta / max(1, m))
    return int(n[ok[0]]) if len(ok) else None
