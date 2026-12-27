"""Variance-adaptive betting p-values with hedged capital (Waudby-Smith and Ramdas, JRSSB 2024).

Null hypothesis H0: E[X] >= alpha for losses X_1..X_n in [0, 1] (the Learn then Test null R(lambda) > alpha;
at the boundary R = alpha the test is exact in level, inside the null it is conservative).

Capital process of a bettor who bets that the mean is BELOW alpha:
    K_t = prod_{i<=t} (1 + lam_i (alpha - X_i)),   0 <= lam_i <= c < 1,
with lam_i predictable (a function of X_1..X_{i-1} only). Because 1 + lam (alpha - X) >= 1 - c > 0 and
E[1 + lam (alpha - X)] <= 1 under H0, K_n is a nonnegative supermartingale with E[K_n] <= 1, so
p = min(1, 1 / K_n) is a valid p-value (Markov; Ville for the running maximum).

Hedged capital: a convex combination of two capital processes is again a capital process, so
    K_n = theta K_n^adaptive + (1 - theta) K_n^constant,      theta = 0.5,
is valid. `adaptive` is the PrPl-EB bet of the paper,
    lam_t = min(c, sqrt(2 log(2/level) / (sigma2_{t-1} t log(1+t)))),
    mu_t = (1/2 + sum_{i<=t} X_i)/(t+1),  sigma2_t = (1/4 + sum_{i<=t} (X_i - mu_i)^2)/(t+1),
`constant` bets lam = min(c, sqrt(2 log(2/level) / (n alpha (1 - alpha)))) at every step. `level` only tunes the
bets; it is not the test level, and the p-value is valid for every level in (0, 1).

The caps do not depend on alpha, so for fixed data the p-value is non-increasing in alpha.
The order of the losses matters for the bets, not for validity: callers pass the calibration rows in the
(random) order in which they were drawn.
"""
from __future__ import annotations

import numpy as np

C_CAP = 0.9
LEVEL = 1e-4   # bets are tuned to the size of a Bonferroni-corrected level (0.1 / 1729 is about 6e-5)
THETA = 0.5
_BLOCK = 128


def _log_capital_block(X: np.ndarray, alpha: float, c: float, level: float, theta: float) -> np.ndarray:
    n, L = X.shape
    t = np.arange(1, n + 1, dtype=np.float64)[:, None]
    mu = (0.5 + np.cumsum(X, 0)) / (t + 1.0)
    sig2 = (0.25 + np.cumsum((X - mu) ** 2, 0)) / (t + 1.0)
    prev = np.empty_like(sig2)
    prev[0] = 0.25
    prev[1:] = sig2[:-1]
    lam = np.sqrt(2.0 * np.log(2.0 / level) / (prev * t * np.log1p(t)))
    np.minimum(lam, c, out=lam)
    log_a = np.log1p(lam * (alpha - X)).sum(0)
    lam0 = min(c, float(np.sqrt(2.0 * np.log(2.0 / level) / (n * alpha * (1.0 - alpha)))))
    log_c = np.log1p(lam0 * (alpha - X)).sum(0)
    return np.logaddexp(np.log(theta) + log_a, np.log1p(-theta) + log_c)


def wsr_pvalue(losses, alpha: float, c: float = C_CAP, level: float = LEVEL, theta: float = THETA) -> np.ndarray:
    """p-value for H0: E[X] >= alpha. `losses` is (n,) or (n, L) (one column per setting); returns shape (L,) or ()."""
    X = np.asarray(losses, np.float64)
    one = X.ndim == 1
    if one:
        X = X[:, None]
    n, L = X.shape
    if n == 0:
        out = np.ones(L)
    else:
        out = np.empty(L)
        for s in range(0, L, _BLOCK):
            logk = _log_capital_block(X[:, s:s + _BLOCK], alpha, c, level, theta)
            out[s:s + _BLOCK] = np.exp(-np.maximum(logk, 0.0))
    out = np.clip(out, 0.0, 1.0)
    return out[0] if one else out
