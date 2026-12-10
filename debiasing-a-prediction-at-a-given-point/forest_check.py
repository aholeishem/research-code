"""Diagnostic for the forest column (est-RF) of the note's Table 1: how much of g0 does the forest learn?

Run from this folder:  make forest-check   (single-threaded, fixed seeds, under a minute)
Output: results/forest_check.txt. SIM_R sets the number of replications (default 50) and SIM_OUT
a folder that receives the output (in SIM_OUT/results), as in run_sim.py.

For the designs with Sigma != I (g0 is not zero there), on fresh data with the note's settings
(n = 200, p = 300, Toeplitz(0.7), sparse beta0, both kinds of x_new), it reports per replication,
out of fold and on the same 2-fold split for all three learners of g:
  * R2_g    = 1 - mean((g_hat - g0)^2) / mean(g0^2): the share of g0(z) = z'gamma0 that g_hat
              recovers (gamma0 from Lemma 1: gamma0 = -A Sigma^{-1} x_new / q);
  * the estimation errors of the estimator with a Lasso for g (est), a forest (est-RF), and
    g_hat = 0 (est-0: no second regression at all), and the correlation of est-RF's and est-0's
    errors.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_sim import forest, nuis_cv, toeplitz  # noqa: E402
from taylored import rotation  # noqa: E402

R = int(os.environ.get("SIM_R", "50"))
N, P = 200, 300
OUT = os.path.join(os.environ.get("SIM_OUT") or os.path.dirname(os.path.abspath(__file__)), "results",
                   "forest_check.txt")


def one(X, y, xn, Sinv, rng, seed):
    a, A = rotation(xn)
    w, Z = X @ a, X @ A.T
    q = xn @ Sinv @ xn
    g0 = Z @ (-A @ Sinv @ xn / q)
    n = len(y)
    fold = rng.permutation(np.arange(n) % 2)
    learners = {"est": nuis_cv(), "est-RF": forest(seed),
                "est-0": DummyRegressor(strategy="constant", constant=0.0)}
    r = np.empty(n)
    ghat = {k: np.empty(n) for k in learners}
    for k in range(2):
        tr, te = fold != k, fold == k
        b = nuis_cv().fit(X[tr], y[tr]).coef_
        r[te] = y[te] - X[te] @ b + w[te] * (xn @ b)
        for m, lg in learners.items():
            ghat[m][te] = clone(lg).fit(Z[tr], w[tr]).predict(Z[te])
    out = {}
    for m, gh in ghat.items():
        eta = w - gh
        out[m] = float(np.mean(r * eta) / np.mean(w * eta))
        out["R2_" + m] = 1.0 - float(np.mean((gh - g0) ** 2) / np.mean(g0**2))
    return out


def main():
    Sg = toeplitz(0.7, P)
    L = np.linalg.cholesky(Sg)
    Sinv = np.linalg.inv(Sg)
    beta = np.zeros(P)
    beta[[0, 10, 20, 30, 40]] = 0.5
    xs = np.zeros(P)
    xs[[0, 100]] = 1.0
    rng = np.random.default_rng(300)
    res = {"sparse": [], "dense": []}
    for r in range(R):
        X = rng.standard_normal((N, P)) @ L.T
        y = X @ beta + rng.standard_normal(N)
        xd = L @ rng.standard_normal(P)
        for kind, xn in (("sparse", xs), ("dense", xd)):
            o = one(X, y, xn, Sinv, rng, seed=300_000 + 2 * r + (kind == "dense"))
            o["theta0"] = float(xn @ beta)
            o["bound"] = float(np.sqrt(xn @ Sinv @ xn / N))
            res[kind].append(o)
    lines = [f"# forest_check.py: Toeplitz(0.7), sparse beta0, n={N}, p={P}, R={R} (seed 300)"]
    for kind, rows in res.items():
        th0 = np.array([o["theta0"] for o in rows])
        bnd = np.array([o["bound"] for o in rows])
        lines.append(f"x_new = {kind}")
        err = {}
        for m in ("est", "est-RF", "est-0"):
            e = np.array([o[m] for o in rows]) - th0
            err[m] = e
            r2 = np.array([o["R2_" + m] for o in rows])
            lines.append(f"  {m:7s} RMSE/bound {np.sqrt(np.mean((e / bnd) ** 2)):.3f}   "
                         f"bias/bound {np.mean(e / bnd):+.3f}   R2_g median {np.median(r2):+.3f} "
                         f"(range {r2.min():+.3f} to {r2.max():+.3f})")
        c = np.corrcoef(err["est-RF"], err["est-0"])[0, 1]
        c2 = np.corrcoef(err["est-RF"], err["est"])[0, 1]
        lines.append(f"  corr(err est-RF, err est-0) = {c:.3f};  corr(err est-RF, err est) = {c2:.3f}")
    txt = "\n".join(lines) + "\n"
    print(txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
