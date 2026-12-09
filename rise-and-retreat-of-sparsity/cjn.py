"""OLS with many covariates and the Cattaneo-Jansson-Newey variance estimator.

Cattaneo, M. D., Jansson, M. and Newey, W. K. (2018), "Inference in linear regression models
with many covariates and heteroscedasticity", JASA 113(523), 1350-1361 (arXiv:1507.02493,
Section 2). For the coefficient beta on x in y_i = beta x_i + gamma'w_i + u_i, with w_i the
K controls (here an intercept and the p controls, K = p + 1):

    M     = I - W (W'W)^{-1} W'                     (annihilator of the controls)
    v_hat = M x,   beta_hat = v_hat'y / v_hat'v_hat,   u_hat = M (y - beta_hat x)
    kappa = (M o M)^{-1}                           (o = elementwise product)
    Sigma_HC = (1/n) sum_i sum_j kappa_ij v_hat_i^2 u_hat_j^2
    Var(beta_hat) ~ Gamma^{-1} Sigma_HC Gamma^{-1} / n,   Gamma = v_hat'v_hat / n,

that is, Var(beta_hat) ~ sum_i v_hat_i^2 u_tilde_i^2 / (v_hat'v_hat)^2 with
u_tilde^2 = kappa u_hat^2, and the interval uses the normal quantile. The estimator exists
when M o M is invertible; a sufficient condition is max_i P_ii < 1/2 (P = I - M). Where
M o M is singular, or the variance estimate is not positive, the function returns nan.

The homoskedasticity-only estimator (their Sigma_HO, with sigma^2 = u_hat'u_hat / (n - 1 - K))
is returned too, for the sanity test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CJNResult", "ols_cjn"]


@dataclass
class CJNResult:
    alpha: float        # OLS coefficient on x
    se_hck: float       # Cattaneo-Jansson-Newey standard error (nan if not defined)
    se_ho: float        # homoskedasticity-only standard error
    max_leverage: float  # max_i P_ii; below 1/2 guarantees that M o M is invertible


def ols_cjn(y: np.ndarray, x: np.ndarray, W: np.ndarray, add_intercept: bool = True,
            cond_max: float = 1e12, alpha_resid: float | None = None) -> CJNResult:
    """OLS of y on x and W (plus an intercept) with the CJN standard error.

    ``alpha_resid`` (tests only) forms the residuals with a given coefficient instead of the
    estimate; with the true coefficient the variance estimate is then exactly unbiased."""
    y = np.asarray(y, float).ravel()
    x = np.asarray(x, float).ravel()
    W = np.asarray(W, float)
    n = len(y)
    if add_intercept:
        W = np.column_stack([np.ones(n), W])
    K = W.shape[1]
    Q, _ = np.linalg.qr(W, mode="reduced")
    M = np.eye(n) - Q @ Q.T
    v = M @ x
    vv = float(v @ v)
    a = float(v @ y) / vv
    u = M @ (y - (a if alpha_resid is None else alpha_resid) * x)
    se_ho = float(np.sqrt(u @ u / (n - 1 - K) / vv))
    MM = M * M
    se_hck = float("nan")
    if np.linalg.cond(MM) < cond_max:
        u2t = np.linalg.solve(MM, u * u)
        var = float(np.sum(v * v * u2t)) / vv**2
        if var > 0:
            se_hck = float(np.sqrt(var))
    return CJNResult(alpha=a, se_hck=se_hck, se_ho=se_ho,
                     max_leverage=float(1.0 - np.min(np.diag(M))))
