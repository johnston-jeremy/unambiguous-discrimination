"""Numerical operations shared by the two channel-design models."""

import cvxpy as cp
import numpy as np


def solve(problem, *, solver="MOSEK"):
    """Retain the original solver choice and avoid global CVXPY settings."""
    problem.solve(solver=solver, canon_backend=cp.SCIPY_CANON_BACKEND)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"Optimization failed with status {problem.status!r}")


def channel_products(operators):
    """Precompute V_i^H V_j without changing the input multiplication precision."""
    m = len(operators)
    n = operators[0].shape[1]
    products = np.empty((m, m, n, n), dtype=complex)
    for i in range(m):
        for j in range(m):
            products[i, j] = operators[i].T.conj() @ operators[j]
    return products


def dual_gradient(dual, products):
    """Contract with the transpose of the dual matrix, as in the original B(Y)."""
    return np.sum(dual.T[:, :, None, None] * products, axis=(0, 1))
