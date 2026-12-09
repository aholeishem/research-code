"""Sanity checks for cjn.py (run with `make test` from this folder)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cjn import ols_cjn  # noqa: E402


def test_agrees_with_classical_se_under_homoskedasticity():
    # n = 1000, K/n = 0.1, homoskedastic errors: both estimators are consistent for the same
    # variance, so the ratio of the two variance estimates, averaged over ten samples, is near 1.
    rng = np.random.default_rng(3)
    n, p = 1000, 99
    ratios = []
    for _ in range(10):
        W = rng.standard_normal((n, p))
        x = W[:, :3].sum(axis=1) + rng.standard_normal(n)
        y = 0.5 * x + W[:, :3].sum(axis=1) + rng.standard_normal(n)
        res = ols_cjn(y, x, W)
        assert res.max_leverage < 0.5
        ratios.append((res.se_hck / res.se_ho) ** 2)
    assert abs(np.mean(ratios) - 1) < 0.05


def test_coefficient_is_ols():
    rng = np.random.default_rng(4)
    n, p = 200, 40
    W = rng.standard_normal((n, p))
    x = rng.standard_normal(n)
    y = 1.0 * x + W @ rng.standard_normal(p) + rng.standard_normal(n)
    coef = np.linalg.lstsq(np.column_stack([np.ones(n), W, x]), y, rcond=None)[0][-1]
    assert np.isclose(ols_cjn(y, x, W).alpha, coef)


def test_unbiased_for_conditional_variance_under_heteroskedasticity():
    # Fixed design, K/n = 1/3, strong heteroskedasticity. True conditional variance of the OLS
    # coefficient: sum_i v_i^2 s_i^2 / (v'v)^2. (a) With residuals formed at the true
    # coefficient, E[(Mu)^2] = (M o M) s^2, so the CJN variance is exactly unbiased: the Monte
    # Carlo mean must match within Monte Carlo error. (b) With the estimated coefficient there
    # is an O(1/n) downward term; still within 8%. (c) Eicker-White (HC0) is far too small.
    rng = np.random.default_rng(5)
    n, p = 300, 99
    W = rng.standard_normal((n, p))
    x = W[:, 0] + rng.standard_normal(n)
    s = 0.3 + np.abs(x) + np.abs(W[:, 1])            # conditional standard deviations
    A = np.column_stack([np.ones(n), W])
    v = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    true_var = float(np.sum(v**2 * s**2) / (v @ v) ** 2)
    known, est, hc0 = [], [], []
    for _ in range(800):
        y = 0.5 * x + W[:, 0] + s * rng.standard_normal(n)
        known.append(ols_cjn(y, x, W, alpha_resid=0.5).se_hck ** 2)
        res = ols_cjn(y, x, W)
        est.append(res.se_hck**2)
        u = y - res.alpha * x
        u = u - A @ np.linalg.lstsq(A, u, rcond=None)[0]
        hc0.append(float(np.sum(v**2 * u**2) / (v @ v) ** 2))
    known = np.array(known) / true_var
    assert abs(known.mean() - 1) < 4 * known.std() / np.sqrt(len(known))
    assert abs(np.mean(est) / true_var - 1) < 0.08
    assert np.mean(hc0) / true_var < 0.7
