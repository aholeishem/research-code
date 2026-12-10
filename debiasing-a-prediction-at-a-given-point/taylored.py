"""The note's estimator of theta0 = x_new' beta0 ("est" in the note's table; the function is
``taylored``).

Rotation: u = x_new/||x_new||, A = (p-1) x p with orthonormal rows spanning u-perp (Householder).
    w_i = x_i' x_new / ||x_new||^2,    z_i = A x_i,
so that x_i' beta0 = w_i theta0 + z_i' f0 with f0 = ||x_new|| A beta0 (up to the scaling of z).

Linear-f version (the note's algorithm): f_hat(z_i) = x_i'(I - u u') beta_hat, i.e.
    y_i - f_hat(z_i) = y_i - x_i' beta_hat + w_i x_new' beta_hat,
g_hat = a learner for E[w | z]; then with K-fold cross-fitting and pooled moments
    theta_hat = sum_i (y_i - f_hat(z_i)) (w_i - g_hat(z_i)) / sum_i w_i (w_i - g_hat(z_i)),
    se        = sqrt(mean(psi^2)) / |J| / sqrt(n),  psi_i = (y_i - f_hat - w_i theta_hat)(w_i - g_hat),
    J         = mean(w_i (w_i - g_hat(z_i))).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone


def rotation(xnew: np.ndarray):
    """Return (a, A): w = X @ a, Z = X @ A.T.  a = x_new/||x_new||^2; A orthonormal rows, A u = 0."""
    p = len(xnew)
    u = xnew / np.linalg.norm(xnew)
    v = u.copy()
    v[0] -= 1.0
    if v @ v > 1e-24:
        H = np.eye(p) - 2.0 * np.outer(v, v) / (v @ v)  # H e1 = u, H symmetric orthogonal
    else:
        H = np.eye(p)
    return xnew / (xnew @ xnew), H[1:]


def taylored(X, y, xnew, learner_beta, learner_g, n_folds=2, rng=None, crossfit=True,
             beta_full=None):
    """Estimate and se.  crossfit=False fits both nuisances on the full sample
    (Zhu-Bradic-style structure, no sample splitting); then ``beta_full`` may be passed.

    ``learner_g`` may be a list of learners: then the folds and the beta fits are shared, and a
    list of (estimate, se) pairs is returned, one per learner for g."""
    rng = np.random.default_rng(rng)
    many = isinstance(learner_g, (list, tuple))
    learners = list(learner_g) if many else [learner_g]
    a, A = rotation(xnew)
    w, Z = X @ a, X @ A.T
    n = len(y)
    r = np.empty(n)
    etas = [np.empty(n) for _ in learners]
    if crossfit:
        fold = rng.permutation(np.arange(n) % n_folds)
        for k in range(n_folds):
            tr, te = fold != k, fold == k
            b = clone(learner_beta).fit(X[tr], y[tr]).coef_
            r[te] = y[te] - X[te] @ b + w[te] * (xnew @ b)
            for eta, lg in zip(etas, learners):
                eta[te] = w[te] - clone(lg).fit(Z[tr], w[tr]).predict(Z[te])
    else:
        b = clone(learner_beta).fit(X, y).coef_ if beta_full is None else beta_full
        r = y - X @ b + w * (xnew @ b)
        for eta, lg in zip(etas, learners):
            eta[:] = w - clone(lg).fit(Z, w).predict(Z)
    out = []
    for eta in etas:
        J = float(np.mean(w * eta))
        th = float(np.mean(r * eta) / J)
        psi = (r - w * th) * eta
        se = float(np.sqrt(np.mean(psi**2)) / abs(J) / np.sqrt(n))
        out.append((th, se))
    return out if many else out[0]
