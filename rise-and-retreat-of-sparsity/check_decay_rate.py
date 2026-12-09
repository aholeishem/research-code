"""Side check (not in the paper): sensitivity of the approximately sparse design to the decay rate.

beta_j proportional to rho^(j-1), unit norm, beta = gamma, homoskedastic errors, as in
sim_sparse_dense.py; post-double-selection and DML only, R = 40 per cell, p/n in {0.25, 1}.
The paper uses rho = 2^(-1/2).

Run from this folder (about 1.5 minutes, single-threaded):
    python check_decay_rate.py
Output: results/check_decay_rate.txt
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_sparse_dense as S  # noqa: E402
from dml import dml_plr  # noqa: E402
from pds import post_double_selection  # noqa: E402

R = 40
RHOS = [0.5, 2 ** -0.5, 0.8, 0.9]
GRID = [0.25, 1.0]


def main():
    t0 = time.time()
    lines = [f"R = {R} per cell; n = {S.N}; seed 2026120901 + cell index"]
    learner = LassoCV(**S.LASSOCV)
    k = 0
    for rho in RHOS:
        for pn in GRID:
            p = int(round(pn * S.N))
            b = rho ** np.arange(p)
            b /= np.linalg.norm(b)
            rng = np.random.default_rng(2026120901 + k)
            k += 1
            est = {"PDS": [], "DML": []}
            for _ in range(R):
                X = rng.standard_normal((S.N, p))
                d = X @ b + rng.standard_normal(S.N)
                y = S.ALPHA * d + X @ b + rng.standard_normal(S.N)
                q = post_double_selection(y, d, X)
                lo, hi = q.ci(0.95)
                est["PDS"].append((q.alpha, lo <= S.ALPHA <= hi))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    m = dml_plr(y, d, X, learner, n_folds=S.DML_FOLDS,
                                seed=int(rng.integers(2**31)))
                lo, hi = m.ci(0.95)
                est["DML"].append((m.theta, lo <= S.ALPHA <= hi))
            msg = f"rho={rho:.3f} p/n={pn:<4} " + "  ".join(
                f"{e}: bias {np.mean([a for a, _ in v]) - S.ALPHA:+.3f} cov {np.mean([c for _, c in v]):.2f}"
                for e, v in est.items())
            print(msg, flush=True)
            lines.append(msg)
    lines.append(f"run time {(time.time() - t0) / 60:.1f} min (single-threaded)")
    (HERE / "results" / "check_decay_rate.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
