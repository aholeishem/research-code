"""Side check (not in the paper): does the heteroskedastic design drive the results?

Re-runs a few cells of sim_sparse_dense.py with a second, simpler form of heteroskedasticity
and fewer replications, and prints bias and coverage next to those of the main design.

    second form:  Var(v_i | x_i) = (1 + x_i1^2) / 2,   Var(eps_i | d_i, x_i) = (1 + d_i^2) / 3,

(Var(d) = 2 in every design, so E[1 + d^2] = 3 and both errors have unit variance.) The
main design is the Cattaneo-Jansson-Newey form described in sim_sparse_dense.py.

Run from this folder (about 6 minutes, single-threaded):
    python check_het_form.py
Output: results/check_het_form.txt. With ``--ols-only`` (under a minute): OLS with the
CJN standard error at p/n = 0.5, 0.75, 0.9 under both forms, R = 200, written to
results/check_het_form_ols.txt.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_sparse_dense as S  # noqa: E402
from cjn import ols_cjn  # noqa: E402
from dml import dml_plr  # noqa: E402
from pds import post_double_selection  # noqa: E402

R = 100
CELLS = [("sparse", 0.25), ("sparse", 1.0), ("decaying", 0.25), ("decaying", 1.0),
         ("dense", 0.25), ("dense", 1.0)]


def draw_simple(n, p, design, rng):
    b = S.coefficients(design, p)
    X = rng.standard_normal((n, p))
    d = X @ b + np.sqrt((1 + X[:, 0] ** 2) / 2) * rng.standard_normal(n)
    y = S.ALPHA * d + X @ b + np.sqrt((1 + d**2) / 3) * rng.standard_normal(n)
    return y, d, X


def run(design, pn, form, seed):
    p = int(round(pn * S.N))
    rng = np.random.default_rng(seed)
    k_eps = S.kappa_eps(design, p) if form == "cjn" else None
    z = norm.ppf(0.975)
    res = {e: [] for e in ("OLS", "PDS", "DML")}
    learner = LassoCV(**S.LASSOCV)
    for _ in range(R):
        if form == "cjn":
            y, d, X = S.draw(S.N, p, design, "het", rng, k_eps)
        else:
            y, d, X = draw_simple(S.N, p, design, rng)
        if p + 2 < S.N:
            o = ols_cjn(y, d, X)
            if np.isfinite(o.se_hck):
                res["OLS"].append((o.alpha, abs(o.alpha - S.ALPHA) <= z * o.se_hck))
        q = post_double_selection(y, d, X)
        lo, hi = q.ci(0.95)
        res["PDS"].append((q.alpha, lo <= S.ALPHA <= hi))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = dml_plr(y, d, X, learner, n_folds=S.DML_FOLDS, seed=int(rng.integers(2**31)))
        lo, hi = m.ci(0.95)
        res["DML"].append((m.theta, lo <= S.ALPHA <= hi))
    out = []
    for e, v in res.items():
        if v:
            a = np.array(v, float)
            out.append(f"{e}: bias {a[:, 0].mean() - S.ALPHA:+.3f} cov {a[:, 1].mean():.2f}")
    return "  ".join(out)


def ols_only(design, pn, form, seed, reps=200):
    """OLS with the CJN standard error only (cheap), for the cells where it undercovers."""
    p = int(round(pn * S.N))
    rng = np.random.default_rng(seed)
    k_eps = S.kappa_eps(design, p) if form == "cjn" else None
    z = norm.ppf(0.975)
    cov, defined = [], 0
    for _ in range(reps):
        if form == "cjn":
            y, d, X = S.draw(S.N, p, design, "het", rng, k_eps)
        else:
            y, d, X = draw_simple(S.N, p, design, rng)
        o = ols_cjn(y, d, X)
        if np.isfinite(o.se_hck):
            defined += 1
            cov.append(abs(o.alpha - S.ALPHA) <= z * o.se_hck)
    return f"OLS (CJN s.e.): cov {np.mean(cov):.2f} over {defined}/{reps} replications"


def main_ols_only():
    t0 = time.time()
    lines = ["OLS only, R = 200 per cell; seeds 2026120950 + cell index"]
    k = 0
    for design in ("sparse", "dense"):
        for pn in (0.5, 0.75, 0.9):
            for form in ("cjn", "simple"):
                msg = f"{design:8s} p/n={pn:<4} {form:6s}  {ols_only(design, pn, form, 2026120950 + k)}"
                k += 1
                print(msg, flush=True)
                lines.append(msg)
    lines.append(f"run time {(time.time() - t0) / 60:.1f} min (single-threaded)")
    (HERE / "results" / "check_het_form_ols.txt").write_text("\n".join(lines) + "\n")


def main():
    if "--ols-only" in sys.argv:
        main_ols_only()
        return
    t0 = time.time()
    lines = [f"R = {R} per cell; n = {S.N}; seeds 2026120900 + cell index"]
    for k, (design, pn) in enumerate(CELLS):
        for form in ("cjn", "simple"):
            msg = f"{design:8s} p/n={pn:<4} {form:6s}  {run(design, pn, form, 2026120900 + k)}"
            print(msg, flush=True)
            lines.append(msg)
    lines.append(f"run time {(time.time() - t0) / 60:.1f} min (single-threaded)")
    (HERE / "results" / "check_het_form.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
