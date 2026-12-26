"""Minimal, allocation-light Riemannian geometry kernels for SPD matrices.

pyRiemann is the reference implementation (tests/test_kernels.py checks these
against it). These versions skip per-call input validation and are what run in
the online hot path.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh as _gen_eigh


def _eigfn(C: np.ndarray, f) -> np.ndarray:
    """Apply scalar function f to the eigenvalues of SPD matrix (or stack)."""
    w, V = np.linalg.eigh(C)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def sqrtm(C):
    return _eigfn(C, np.sqrt)


def invsqrtm(C):
    return _eigfn(C, lambda w: 1.0 / np.sqrt(w))


def logm(C):
    return _eigfn(C, np.log)


def expm(C):
    return _eigfn(C, np.exp)


def powm(C, p: float):
    return _eigfn(C, lambda w: w ** p)


def _sym(C):
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def distance(A: np.ndarray, B: np.ndarray) -> float:
    """Affine-invariant Riemannian distance."""
    lam = _gen_eigh(A, B, eigvals_only=True)
    return float(np.sqrt(np.sum(np.log(lam) ** 2)))


def geodesic(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    """Point at fraction t along the geodesic from A to B."""
    As, Ai = sqrtm(A), invsqrtm(A)
    return _sym(As @ powm(_sym(Ai @ B @ Ai), t) @ As)


def mean_riemann(Cs: np.ndarray, tol: float = 1e-8, maxiter: int = 100) -> np.ndarray:
    """Karcher (Frechet) mean under the affine-invariant metric."""
    M = expm(np.mean(logm(Cs), axis=0))  # log-Euclidean init
    for _ in range(maxiter):
        Ms, Mi = sqrtm(M), invsqrtm(M)
        T = np.mean(logm(_sym(Mi @ Cs @ Mi)), axis=0)
        M = _sym(Ms @ expm(T) @ Ms)
        if np.linalg.norm(T) < tol:
            break
    return M


_TRIU_CACHE: dict[int, tuple] = {}


def upper(T: np.ndarray) -> np.ndarray:
    """Vectorise symmetric matrices (Frobenius-norm preserving)."""
    n = T.shape[-1]
    if n not in _TRIU_CACHE:
        i, j = np.triu_indices(n)
        w = np.where(i == j, 1.0, np.sqrt(2.0))
        _TRIU_CACHE[n] = (i, j, w)
    i, j, w = _TRIU_CACHE[n]
    return T[..., i, j] * w


def tangent(C: np.ndarray, ref_isqrt: np.ndarray) -> np.ndarray:
    """Tangent-space vector of C at the reference whose inverse sqrt is given."""
    return upper(logm(_sym(ref_isqrt @ C @ ref_isqrt)))


def oas_cov(X: np.ndarray) -> np.ndarray:
    """Oracle Approximating Shrinkage covariance. X: (n_samples, n_channels)."""
    X = X - X.mean(axis=0)
    n, p = X.shape
    S = (X.T @ X) / n
    alpha = np.mean(S ** 2)
    mu = np.trace(S) / p
    mu2 = mu * mu
    num = alpha + mu2
    den = (n + 1.0) * (alpha - mu2 / p)
    shrink = 1.0 if den == 0 else min(num / den, 1.0)
    C = (1.0 - shrink) * S
    C.flat[:: p + 1] += shrink * mu
    return C
