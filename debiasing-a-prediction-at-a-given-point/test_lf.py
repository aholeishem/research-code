"""Validation of the Python LF port (``lf.py``) without R.

Run from this folder:  make validate   (or pytest on this file). Checks 3 and 4 need CVXPY.

1. Low dimension, SIHR's n >= 6p branch: the debiased estimate equals OLS exactly, for any
   initial estimator, and the se is sigma_hat * sqrt(x'(X'X)^{-1}x).
2. Low dimension, optimisation branch with a tiny mu: the dual coordinate descent returns
   u ~ S^{-1} x, so the estimate again matches OLS (checks the dual algebra u = -(1/2) H v).
3. High dimension (p > n): the coordinate-descent dual and a CVXPY solve of the *primal* QP give
   the same X u (unique), the same objective and the same estimate, and u satisfies the
   primal constraints.
4. The "solvable" rule: CVXPY on SIHR's dual objective reports unbounded exactly where the LP
   feasibility check says the primal is infeasible (on a grid of mu around the switch point).
5. Monte Carlo, low dimension: coverage of the 95% CI is near nominal.
6. The reduced LP for the feasibility threshold (``mu_star_X``, over r in R^n) gives the same
   value as the original LP over u in R^p.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from lf import choose_mu, lf, lf_direction, mu_star, mu_star_X, primal_feasible, sihr_mu0  # noqa: E402


def _data(n, p, rho=0.5, seed=0, s=3):
    rng = np.random.default_rng(seed)
    i = np.arange(p)
    L = np.linalg.cholesky(rho ** np.abs(i[:, None] - i[None, :]))
    X = rng.standard_normal((n, p)) @ L.T
    beta = np.zeros(p)
    beta[:s] = 1.0
    y = X @ beta + rng.standard_normal(n)
    return X, y, beta, rng


def test_lowdim_branch_equals_ols():
    X, y, beta, rng = _data(300, 20)
    x = rng.standard_normal(20)
    b_init = rng.standard_normal(20)  # arbitrary: the correction must undo it exactly
    r = lf(X, y, x, b_init)
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert abs(r.est - x @ ols) < 1e-10
    resid = y - X @ b_init
    s2 = resid @ resid / max(0.7 * 300, 300 - 20)
    se = np.sqrt(s2 * x @ np.linalg.solve(X.T @ X, x))
    assert abs(r.se - se) < 1e-10


def test_dual_small_mu_matches_ols():
    X, y, beta, rng = _data(100, 20, seed=1)  # n < 6p, so the optimisation branch is used
    x = rng.standard_normal(20)
    u = lf_direction(X, x, mu=1e-7)
    S = X.T @ X / 100
    assert np.allclose(u, np.linalg.solve(S, x), atol=1e-4 * np.linalg.norm(np.linalg.solve(S, x)))
    r = lf(X, y, x, np.zeros(20), mu=1e-7)
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert abs(r.est - x @ ols) < 1e-4


@pytest.mark.parametrize("dense", [False, True])
def test_dual_matches_cvxpy_primal(dense):
    cp = pytest.importorskip("cvxpy")
    n, p = 80, 120
    X, y, beta, rng = _data(n, p, seed=2)
    x = rng.standard_normal(p) if dense else np.r_[1.0, np.zeros(p - 2), 1.0]
    mu = choose_mu(X, x)
    u_cd = lf_direction(X, x, mu)
    nx = np.linalg.norm(x)
    xt = x / nx
    S = X.T @ X / n
    u = cp.Variable(p)
    cons = [cp.norm(S @ u - xt, "inf") <= mu, cp.abs(xt @ S @ u - 1) <= mu]
    cp.Problem(cp.Minimize(cp.sum_squares(X @ u) / n), cons).solve(solver="CLARABEL")
    u_pr = u.value * nx
    # objective and X u agree (u itself is not unique when p > n)
    assert abs(u_cd @ S @ u_cd - u_pr @ S @ u_pr) <= 1e-4 * (u_pr @ S @ u_pr)
    assert np.linalg.norm(X @ u_cd - X @ u_pr) <= 1e-2 * np.linalg.norm(X @ u_pr)
    # primal constraints hold for the dual-derived u (normalised scale)
    ut = u_cd / nx
    assert np.max(np.abs(S @ ut - xt)) <= mu * (1 + 1e-4)
    assert abs(xt @ S @ ut - 1) <= mu * (1 + 1e-4)
    b = np.zeros(p)
    e_cd = x @ b + u_cd @ X.T @ (y - X @ b) / n
    e_pr = x @ b + u_pr @ X.T @ (y - X @ b) / n
    assert abs(e_cd - e_pr) <= 1e-2 * max(1.0, abs(e_pr))


def test_solvable_rule_matches_cvxpy_dual_status():
    cp = pytest.importorskip("cvxpy")
    n, p = 60, 100
    X, y, beta, rng = _data(n, p, seed=3)
    x = rng.standard_normal(p)
    nx = np.linalg.norm(x)
    xt = x / nx
    S = X.T @ X / n
    H = np.column_stack([xt, np.eye(p)])
    agree, feas = [], []
    for mu in sihr_mu0(n, p) * 1.5 ** np.arange(-6, 3):
        v = cp.Variable(p + 1)
        obj = cp.sum_squares(X @ H @ v) / (4 * n) + (H.T @ xt) @ v + mu * cp.norm1(v)
        prob = cp.Problem(cp.Minimize(obj))
        prob.solve(solver="CLARABEL")
        dual_ok = prob.status in ("optimal", "optimal_inaccurate")
        feas.append(primal_feasible(S, xt, mu))
        agree.append(dual_ok == feas[-1] == (mu >= mu_star(S, xt)))
    assert all(agree)
    assert any(feas) and not all(feas)  # the grid straddles the switch point


@pytest.mark.parametrize("n,p,dense", [(60, 100, True), (60, 100, False), (120, 100, True)])
def test_mu_star_reduced_lp(n, p, dense):
    X, y, beta, rng = _data(n, p, seed=4)
    x = rng.standard_normal(p) if dense else np.r_[1.0, np.zeros(p - 2), 1.0]
    xt = x / np.linalg.norm(x)
    a, b = mu_star(X.T @ X / n, xt), mu_star_X(X, xt)
    assert abs(a - b) <= 1e-8 * max(a, 1e-12)


@pytest.mark.slow
def test_lowdim_coverage():
    n, p, R = 200, 10, 400
    hits = 0
    rng = np.random.default_rng(5)
    x = rng.standard_normal(p)
    for r in range(R):
        X, y, beta, _ = _data(n, p, seed=100 + r)
        b0 = np.linalg.lstsq(X, y, rcond=None)[0]
        res = lf(X, y, x, b0, mu=0.05)
        lo, hi = res.ci()
        hits += lo <= x @ beta <= hi
    assert 0.92 <= hits / R <= 0.98
