"""Double/debiased machine learning for the partially linear model.

Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey & Robins (2018), "Double/debiased
machine learning for treatment and structural parameters", The Econometrics Journal 21(1).

Model:  y = d * theta + g(X) + u,   d = m(X) + v,   E[u | X, d] = 0,  E[v | X] = 0.

Partialling-out score with cross-fitting ("DML2"): split the sample into K folds; for each fold
fit l(X) = E[y | X] and m(X) = E[d | X] on the other folds and predict on the fold. With the
out-of-fold residuals  y~ = y - l^(X),  d~ = d - m^(X),

    theta^ = sum_i d~_i y~_i / sum_i d~_i^2,
    psi_i  = (y~_i - theta^ d~_i) d~_i,     J = mean(d~^2),
    se     = sqrt( mean(psi^2) / J^2 / n ).

With ``n_rep`` > 1 independent splits, the point estimate is the median over repetitions and
the variance is the median of  se_r^2 + (theta_r - theta_med)^2  (the paper's sec. 3.4 rule).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.base import clone

__all__ = ["DMLResult", "dml_plr"]


@dataclass
class DMLResult:
    theta: float
    se: float
    thetas: np.ndarray  # (n_rep,)
    ses: np.ndarray  # (n_rep,)

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        z = norm.ppf(0.5 + level / 2)
        return self.theta - z * self.se, self.theta + z * self.se


def _crossfit(y, d, X, ml_l, ml_m, foldid):
    yt = np.empty_like(y)
    dt = np.empty_like(d)
    for k in np.unique(foldid):
        tr, te = foldid != k, foldid == k
        yt[te] = y[te] - clone(ml_l).fit(X[tr], y[tr]).predict(X[te])
        dt[te] = d[te] - clone(ml_m).fit(X[tr], d[tr]).predict(X[te])
    theta = float(dt @ yt / (dt @ dt))
    psi = (yt - theta * dt) * dt
    J = np.mean(dt**2)
    se = float(np.sqrt(np.mean(psi**2) / J**2 / len(y)))
    return theta, se


def dml_plr(y, d, X, learner, learner_m=None, n_folds: int = 5, n_rep: int = 1,
            seed=None) -> DMLResult:
    """DML estimate of theta in the partially linear model.

    Parameters
    ----------
    learner : scikit-learn regressor for E[y | X] (cloned for every fold).
    learner_m : regressor for E[d | X]; defaults to ``learner``.
    n_folds : number of cross-fitting folds K.
    n_rep : number of independent sample splits (median aggregation).
    """
    y = np.asarray(y, float).ravel()
    d = np.asarray(d, float).ravel()
    X = np.asarray(X, float)
    learner_m = learner if learner_m is None else learner_m
    rng = np.random.default_rng(seed)
    n = len(y)
    thetas, ses = np.empty(n_rep), np.empty(n_rep)
    for r in range(n_rep):
        foldid = rng.permutation(np.arange(n) % n_folds)
        thetas[r], ses[r] = _crossfit(y, d, X, learner, learner_m, foldid)
    th = float(np.median(thetas))
    se = float(np.sqrt(np.median(ses**2 + (thetas - th) ** 2)))
    return DMLResult(theta=th, se=se, thetas=thetas, ses=ses)
