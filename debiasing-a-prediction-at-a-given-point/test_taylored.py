"""Numerical checks of the note's algebra.

* rotation: w = x'x_new/||x_new||^2 and z = A x reconstruct x'beta = w theta0 + z'(||x_new||^2 ... ).
* Lemma 1 (closed form): the BLP residual variance of w given z is 1/(x_new' Sigma^{-1} x_new),
  and eta = x' Sigma^{-1} x_new / (x_new' Sigma^{-1} x_new).
* Proposition 1 (one-step form): with a linear g_hat, the (non-cross-fitted) estimate
  equals x_new'b + u'X'(y - Xb)/n with x_new' S u = ||x_new||^2 exactly.
* Step (a) of the algorithm cannot use a regression of y on z: the moment that uses E[y|z] in
  place of f0 is first-order biased in g.
"""

import os
import sys

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

sys.path.insert(0, os.path.dirname(__file__))
from taylored import rotation, taylored  # noqa: E402


def _sigma(p, rho=0.6):
    i = np.arange(p)
    return rho ** np.abs(i[:, None] - i[None, :])


def test_rotation_reconstructs_linear_index():
    rng = np.random.default_rng(0)
    p = 7
    xn, b, x = rng.standard_normal((3, p))
    a, A = rotation(xn)
    assert np.allclose(A @ A.T, np.eye(p - 1)) and np.allclose(A @ xn, 0)
    w, z = x @ a, A @ x
    assert np.isclose(w * (xn @ b) + z @ (A @ b), x @ b)


def test_lemma1_closed_form():
    rng = np.random.default_rng(1)
    p = 9
    S = _sigma(p)
    xn = rng.standard_normal(p)
    a, A = rotation(xn)
    M = np.vstack([a, A])
    C = M @ S @ M.T  # Cov(w, z)
    g0 = np.linalg.solve(C[1:, 1:], C[1:, 0])
    s2 = C[0, 0] - C[0, 1:] @ g0
    q = xn @ np.linalg.solve(S, xn)
    assert np.isclose(s2, 1 / q)
    c = a - A.T @ g0  # eta = x'c
    assert np.allclose(c, np.linalg.solve(S, xn) / q)
    rho = (xn @ S @ xn) * q / (xn @ xn) ** 2
    assert np.isclose(C[0, 0] / s2, rho) and rho >= 1


def test_prop1_one_step_form():
    rng = np.random.default_rng(2)
    n, p = 150, 40
    X = rng.standard_normal((n, p)) @ np.linalg.cholesky(_sigma(p)).T
    y = X[:, :3].sum(1) + rng.standard_normal(n)
    xn = rng.standard_normal(p)
    b = Ridge(alpha=5.0, fit_intercept=False).fit(X, y).coef_
    gl = Ridge(alpha=2.0, fit_intercept=False)
    th, _ = taylored(X, y, xn, Ridge(alpha=5.0, fit_intercept=False), gl, crossfit=False, beta_full=b)
    a, A = rotation(xn)
    gam = gl.fit(X @ A.T, X @ a).coef_
    v = a - A.T @ gam  # w - g_hat(z) = x'v
    S = X.T @ X / n
    u = v / (a @ S @ v)
    assert np.isclose(xn @ S @ u, xn @ xn)
    assert np.isclose(th, xn @ b + u @ X.T @ (y - X @ b) / n)


def test_moment_with_e_y_given_z_is_not_orthogonal_in_g():
    """Population check: with l0 = E[y|z] in place of f0, perturbing g by h changes the
    estimand at first order (by theta0 E[g0 h]/sigma_eta^2); the partialling-out score does not."""
    p = 6
    S = _sigma(p, 0.7)
    rng = np.random.default_rng(3)
    xn, beta = rng.standard_normal((2, p))
    th0 = xn @ beta
    a, A = rotation(xn)
    M = np.vstack([a, A])
    C = M @ S @ M.T
    g0 = np.linalg.solve(C[1:, 1:], C[1:, 0])
    h = g0 / np.linalg.norm(g0)  # perturbation direction (in z coordinates)
    cyz = A @ S @ beta  # Cov(z, y)
    l0 = np.linalg.solve(C[1:, 1:], cyz)  # E[y|z] = z'l0 (Gaussian design)
    f0 = l0 - th0 * g0

    def est(lcoef, gcoef, partial):
        # population moments, all linear in x:  w = x'a, z = A x, y = x'beta
        e = a - A.T @ gcoef  # w - g(z) as x'e
        if partial:  # (y - l(z) - theta (w - g(z))) (w - g(z))
            num = (beta - A.T @ lcoef) @ S @ e
            return num / (e @ S @ e)
        num = (beta - A.T @ lcoef) @ S @ e  # (y - l(z) - w theta)(w - g)
        return num / (a @ S @ e)

    t = 1e-4
    d_eyz = (est(l0, g0 + t * h, False) - est(l0, g0 - t * h, False)) / (2 * t)
    d_part = (est(l0, g0 + t * h, True) - est(l0, g0 - t * h, True)) / (2 * t)
    assert np.isclose(est(f0, g0, False), th0) and np.isclose(est(l0, g0, True), th0)
    assert abs(d_part) < 1e-3 * abs(d_eyz) + 1e-6
    s2 = C[0, 0] - C[0, 1:] @ g0
    assert np.isclose(d_eyz, th0 * (g0 @ C[1:, 1:] @ h) / s2, rtol=1e-3)
