"""Python port of the linear-model branch of SIHR's ``LF()`` (inference for x_new' beta).

Estimator (Cai, Cai & Guo 2021, JRSSB 83(4), eqs. (8)-(10) and (13)-(14); SIHR package,
Rakshit, Wang, Cai & Guo 2024, The R Journal 16(3)):

    u_hat = argmin_u  u' S u   s.t.  ||S u - x||_inf <= ||x||_2 mu,
                                     |x' S u - ||x||_2^2| <= ||x||_2^2 mu,          (primal)
    estimate = x' b + u_hat' X' (y - X b) / n,
    se       = sigma_hat * sqrt(u_hat' S u_hat / n)  [ x 1.1 when n <= 0.9 p ],

with S = X'X/n, b an initial Lasso and sigma_hat^2 = RSS / max(0.7 n, n - s), s = #{|b_j| > 1e-4}.

What SIHR does, and what this port does (read from the CRAN sources R/LF.R and R/helpers.R,
SIHR 2.x; no R was run):

* Direction. SIHR solves the Lagrangian dual of the primal with CVXR, written in terms of the
  normalised loading xt = x/||x|| and H = [xt, I_p]:
      min_v  (1/4) v' H'SH v + xt' H v + mu ||v||_1,     u = -(1/2) H v,
  and multiplies the correction by ||x||. Here the dual is solved by coordinate descent
  (``_dual_cd``). The primal objective depends on u only through X u, and the estimate and
  standard error depend on u only through X u, so any primal optimum gives the same output.
* Tuning of mu ("Direction_searchtuning", resol = 1.5, maxiter = 10). Start at
  mu0 = sqrt(2.01 log p / n). If the dual is solvable ("optimal") at mu0, shrink mu by 1.5 until
  it is not and keep the last solvable mu; otherwise grow mu by 1.5 until it is solvable.
  The dual is bounded exactly when the primal is feasible, so "solvable" is decided here by
  the primal constraints (HiGHS LP), not by a solver status: one LP gives the smallest
  feasible mu (``mu_star``), and mu is solvable iff mu >= mu_star.
* n >= 6p: SIHR skips the optimisation and uses u = S^{-1} x / ||x|| (OLS-type direction).
* n >= 0.9p (and < 6p): SIHR runs the search on 3 random subsamples of size round(0.9 p), takes
  the modal (step, direction) and re-solves on the full data at mu0 * 1.5^(incr*step), adding
  ``incr`` to ``step`` until the problem is solvable. Ported as such.
* Initial estimator: SIHR uses cv.glmnet (lambda.min, standardize = TRUE, with intercept).
  Callers here pass any initial b (the simulation uses scikit-learn LassoCV without intercept,
  on centred designs with unit-variance columns). Not ported: intercept handling, logistic
  models, the diagonal fallback used when CVXR errors.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

__all__ = ["LFResult", "lf_direction", "lf", "primal_feasible", "mu_star", "mu_star_X", "sihr_mu0"]


@dataclass
class LFResult:
    est: float
    se: float
    plugin: float
    mu: float | None
    u: np.ndarray  # direction for the *unnormalised* loading x (i.e. SIHR proj * ||x||)

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        z = norm.ppf(0.5 + level / 2)
        return self.est - z * self.se, self.est + z * self.se


def sihr_mu0(n: int, p: int) -> float:
    return float(np.sqrt(2.01 * np.log(p) / n))


def primal_feasible(S: np.ndarray, xt: np.ndarray, mu: float) -> bool:
    """Is {u : ||S u - xt||_inf <= mu, |xt' S u - 1| <= mu} non-empty?  (xt has unit norm)"""
    p = len(xt)
    G = np.vstack([S, xt @ S])  # (p+1) x p
    h = np.concatenate([xt, [1.0]])
    A_ub = np.vstack([G, -G])
    b_ub = np.concatenate([h + mu, -(h - mu)])
    res = linprog(np.zeros(p), A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    return res.status == 0


def mu_star(S: np.ndarray, xt: np.ndarray) -> float:
    """Smallest mu for which the primal is feasible: min_u max(||S u - xt||_inf, |xt'S u - 1|).
    The feasible sets are nested in mu, so  primal_feasible(S, xt, mu)  <=>  mu >= mu_star."""
    p = len(xt)
    G = np.vstack([S, xt @ S])
    h = np.concatenate([xt, [1.0]])
    one = np.ones((p + 1, 1))
    A_ub = np.vstack([np.hstack([G, -one]), np.hstack([-G, -one])])
    b_ub = np.concatenate([h, -h])
    c = np.zeros(p + 1)
    c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * p + [(0, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.x[-1])


def mu_star_X(X: np.ndarray, xt: np.ndarray) -> float:
    """Same value as ``mu_star(X'X/n, xt)``, computed faster when n < p.

    {S u : u in R^p} = range(X'X) = range(X') = {X'r : r in R^n} for any X, so the LP can be
    written over r in R^n with the (p+1) x n matrix [X'; xt'X'] instead of the (p+1) x p matrix
    [S; xt'S]. Same optimal value (checked in test_lf.py); about 3x faster at n = 500, p = 1000
    with HiGHS's interior-point method."""
    n, p = X.shape
    if n >= p:
        return mu_star(X.T @ X / n, xt)
    G = np.vstack([X.T, X @ xt])
    h = np.concatenate([xt, [1.0]])
    one = np.ones((p + 1, 1))
    A_ub = np.vstack([np.hstack([G, -one]), np.hstack([-G, -one])])
    b_ub = np.concatenate([h, -h])
    c = np.zeros(n + 1)
    c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * n + [(0, None)],
                  method="highs-ipm")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.x[-1])


def _dual_cd(M: np.ndarray, b: np.ndarray, mu: float, max_sweeps: int = 5000,
             tol: float = 1e-9) -> np.ndarray:
    """Coordinate descent for  min_v (1/4) v'Mv + b'v + mu ||v||_1  (M psd)."""
    m = len(b)
    v = np.zeros(m)
    d = np.diag(M) / 2.0  # second derivative of (1/4) v'Mv in coordinate j
    grad = b.copy()  # gradient of smooth part: (1/2) M v + b
    Mh = np.ascontiguousarray(M / 2.0)  # M symmetric: row j equals column j; rows are contiguous
    for _ in range(max_sweeps):
        mx = 0.0
        for j in range(m):
            if d[j] <= 0:
                continue
            old = v[j]
            c = d[j] * old - grad[j]
            new = np.sign(c) * max(abs(c) - mu, 0.0) / d[j]
            if new != old:
                grad += (new - old) * Mh[j]
                v[j] = new
                mx = max(mx, abs(new - old))
        if mx < tol:
            break
    return v


def lf_direction(X: np.ndarray, x: np.ndarray, mu: float) -> np.ndarray:
    """SIHR projection direction at a fixed mu, returned for the unnormalised loading x
    (i.e. u with x' S u ~ ||x||^2)."""
    n, p = X.shape
    nx = np.linalg.norm(x)
    xt = x / nx
    H = np.column_stack([xt, np.eye(p)])
    XH = X @ H
    M = XH.T @ XH / n
    M = (M + M.T) / 2.0  # exact symmetry (a no-op when BLAS returns a symmetric product)
    v = _dual_cd(M, H.T @ xt, mu)
    return -0.5 * (H @ v) * nx


def _search(X, xt, resol=1.5, maxiter=10):
    """SIHR Direction_searchtuning: returns (step, incr)."""
    n, p = X.shape
    ms = mu_star_X(X, xt) * (1 + 1e-9)  # one LP instead of one per trial value of mu
    mu = sihr_mu0(n, p)
    incr = -1 if mu >= ms else 1
    it, step = 1, None
    while it <= maxiter:
        mu = mu * resol**incr
        ok = mu >= ms
        if incr == -1 and not ok:
            step = it - 1
            break
        if incr == 1 and ok:
            step = it
            break
        it += 1
    if step is None:
        step = maxiter
    return step, incr


def choose_mu(X: np.ndarray, x: np.ndarray, rng=None, resol: float = 1.5) -> float:
    """mu as SIHR's compute_direction would choose it (high-dimensional branches)."""
    n, p = X.shape
    xt = x / np.linalg.norm(x)
    mu0 = sihr_mu0(n, p)
    if n < 0.9 * p:
        step, incr = _search(X, xt, resol)
        return mu0 * resol ** (incr * step)
    rng = np.random.default_rng(rng)
    m = int(round(0.9 * p))
    res = []
    for _ in range(3):
        idx = rng.choice(n, m, replace=False)
        res.append(_search(X[idx], xt, resol))
    step = Counter(s for s, _ in res).most_common(1)[0][0]
    incr = Counter(i for _, i in res).most_common(1)[0][0]
    mu = mu0 * resol ** (incr * step)
    ms = mu_star_X(X, xt) * (1 + 1e-9)
    for _ in range(50):  # SIHR has no cap; 50 steps of 1.5 is far beyond any practical need
        if mu >= ms:
            break
        step += incr
        mu = mu0 * resol ** (incr * step)
    return mu


def lf(X: np.ndarray, y: np.ndarray, x: np.ndarray, beta_init: np.ndarray, mu: float | None = None,
       rescale: float = 1.1, rng=None) -> LFResult:
    """SIHR-style LF inference for x' beta in the linear model (no intercept)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    nx = np.linalg.norm(x)
    resid = y - X @ beta_init
    s = int(np.sum(np.abs(beta_init) > 1e-4))
    sigma2 = float(resid @ resid / max(0.7 * n, n - s))
    if n >= 6 * p:
        S = X.T @ X / n
        u = np.linalg.solve(S, x)  # = SIHR's Sigma^{-1} x/||x||, times ||x||
        mu_used = None
    else:
        mu_used = choose_mu(X, x, rng=rng) if mu is None else mu
        u = lf_direction(X, x, mu_used)
    plug = float(x @ beta_init)
    est = plug + float(u @ (X.T @ resid)) / n
    Xu = X @ u
    se = float(np.sqrt(sigma2 * (Xu @ Xu) / n / n))
    if not n > 0.9 * p:
        se *= rescale
    return LFResult(est=est, se=se, plugin=plug, mu=mu_used, u=u)
