"""Sanity checks for pds.py (run with `make test` from this folder)."""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pds import plugin_lambda, post_double_selection, rlasso_support  # noqa: E402


def test_plugin_lambda_formula():
    n, p = 300, 600
    g = 0.1 / np.log(n)
    assert np.isclose(plugin_lambda(n, p), 2 * 1.1 * np.sqrt(n) * norm.ppf(1 - g / (2 * p)))


def test_strong_sparse_support_is_recovered():
    rng = np.random.default_rng(0)
    n, p = 300, 100
    X = rng.standard_normal((n, p))
    b = np.zeros(p)
    b[:3] = 1.0
    y = X @ b + rng.standard_normal(n)
    assert set(rlasso_support(X, y)) == {0, 1, 2}


def test_pds_matches_oracle_ols_when_selection_is_right():
    rng = np.random.default_rng(1)
    n, p, alpha = 400, 80, 0.5
    X = rng.standard_normal((n, p))
    b = np.zeros(p)
    b[:4] = 0.8
    d = X @ b + rng.standard_normal(n)
    y = alpha * d + X @ b + rng.standard_normal(n)
    res = post_double_selection(y, d, X)
    A = np.column_stack([np.ones(n), d, X[:, :4]])
    oracle = np.linalg.lstsq(A, y, rcond=None)[0][1]
    assert res.n_selected == 4
    assert np.isclose(res.alpha, oracle)
    lo, hi = res.ci()
    assert lo < res.alpha < hi and 0.02 < res.se < 0.2
