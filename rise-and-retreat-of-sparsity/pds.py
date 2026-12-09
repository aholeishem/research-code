"""Plug-in Lasso and post-double-selection for the simulation figures.

Post-double-selection (Belloni, Chernozhukov & Hansen 2014, REStud 81(2)) for the
coefficient alpha in

    y = alpha * d + x'beta + eps,     d = x'gamma + v.

1. Lasso of y on x, selected set I1.   2. Lasso of d on x, selected set I2.
3. OLS of y on d, the controls in I1 u I2 and an intercept.

Both Lasso steps use the plug-in penalty with data-driven loadings of Belloni, Chen,
Chernozhukov & Hansen (2012, Econometrica 80(6)):

    b_hat in argmin_b  E_n[(y_i - a - x_i'b)^2] + (lam / n) * sum_j psi_j |b_j|,
    lam   = 2 c sqrt(n) Phi^{-1}(1 - g / (2p)),   c = 1.1,  g = 0.1 / log(n),
    psi_j = sqrt(E_n[x_ij^2 e_i^2])  (x centred),

where e is first y - mean(y) and then the post-Lasso residual, iterated until the loadings
settle (at most 15 times). In scikit-learn's scaling, (1 / (2n)) ||y - a - X b||^2 +
alpha ||b||_1, this is alpha = lam / (2n) on the columns x_j / psi_j.

Standard error of step 3 (heteroskedasticity-robust, with a degrees-of-freedom correction):

    se^2 = E_n[v_i^2 xi_i^2] / (n * E_n[v_i^2]^2),

with v the residual of d on the selected controls and xi the step-3 residual times
sqrt(n / (n - |I1 u I2| - 1)).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

__all__ = ["plugin_lambda", "rlasso_support", "PDSResult", "post_double_selection"]


def plugin_lambda(n: int, p: int, c: float = 1.1, gamma: float | None = None) -> float:
    """lam = 2 c sqrt(n) Phi^{-1}(1 - gamma / (2p)), gamma = 0.1 / log(n) by default."""
    if gamma is None:
        gamma = 0.1 / np.log(n)
    return float(2.0 * c * np.sqrt(n) * norm.ppf(1.0 - gamma / (2.0 * p)))


def _ols_resid(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Residual of y on [1, Z]."""
    n = len(y)
    A = np.column_stack([np.ones(n), Z]) if Z.shape[1] else np.ones((n, 1))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ coef


def rlasso_support(X: np.ndarray, y: np.ndarray, c: float = 1.1, gamma: float | None = None,
                   max_iter_loadings: int = 15, tol: float = 1e-5) -> np.ndarray:
    """Indices selected by the plug-in Lasso with iterated heteroskedastic loadings."""
    n, p = X.shape
    Xc = X - X.mean(0)
    yc = y - y.mean()
    alpha = plugin_lambda(n, p, c, gamma) / (2.0 * n)
    e = yc
    psi = np.sqrt((Xc**2 * e[:, None] ** 2).mean(0))
    sel = np.array([], dtype=int)
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=10_000, tol=1e-6)
    for _ in range(max_iter_loadings):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(Xc / psi, yc)
        sel = np.flatnonzero(model.coef_ != 0)
        e = _ols_resid(Xc[:, sel], yc) if sel.size < n - 1 else yc - (Xc / psi) @ model.coef_
        psi_new = np.sqrt((Xc**2 * e[:, None] ** 2).mean(0))
        psi_new[psi_new == 0] = 1e-12
        done = np.sqrt(np.sum((psi_new - psi) ** 2)) < tol
        psi = psi_new
        if done:
            break
    return sel


@dataclass
class PDSResult:
    alpha: float
    se: float
    n_selected: int

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        z = norm.ppf(0.5 + level / 2)
        return self.alpha - z * self.se, self.alpha + z * self.se


def post_double_selection(y: np.ndarray, d: np.ndarray, X: np.ndarray, **kw) -> PDSResult:
    """Post-double-selection estimate of alpha with the robust standard error above."""
    y = np.asarray(y, float).ravel()
    d = np.asarray(d, float).ravel()
    X = np.asarray(X, float)
    n = len(y)
    sel = np.union1d(rlasso_support(X, y, **kw), rlasso_support(X, d, **kw)).astype(int)
    # keep the final regression estimable
    sel = sel[: max(0, n - 3)]
    Z = X[:, sel]
    A = np.column_stack([np.ones(n), d, Z])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    xi = (y - A @ coef) * np.sqrt(n / (n - sel.size - 1))
    v = _ols_resid(Z, d)
    mv2 = np.mean(v**2)
    se = float(np.sqrt(np.mean(v**2 * xi**2) / mv2**2 / n))
    return PDSResult(alpha=float(coef[1]), se=se, n_selected=int(sel.size))
