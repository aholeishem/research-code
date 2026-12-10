"""Monte Carlo for the research note: inference on theta0 = x_new' beta0.

Regenerate from this folder with (single-threaded, fixed seeds)
    make sims         # (n, p) = (200, 300), R = 150, all methods
    make sims-large   # (n, p) = (500, 1000), R = 100, core methods
Outputs (in results/), with TAG = "" for (200, 300) and "_n500_p1000" for (500, 1000):
sim_raw{TAG}.csv (one row per replication x cell x method), sim_summary{TAG}.csv, sim_log{TAG}.txt;
and sim_table.tex (included by the note), rebuilt from every sim_summary*.csv present
(``--table-only`` rebuilds it alone). Environment variables: SIM_R (replications per cell),
SIM_N and SIM_P (the design), SIM_CORE=1 (core methods only), SIM_OUT (a folder that receives
all outputs, in SIM_OUT/results).

Designs, sigma_eps = 1, for each (n, p):
  I-sparse   Sigma = I,            beta0 = 0.5 on 5 coordinates (0, 10, 20, 30, 40)
  T-sparse   Sigma = Toeplitz(0.7), same beta0
  I-dense    Sigma = I,            beta0 ~ N(0, I/p) (drawn once, ||beta0|| ~ 1)
x_new:
  sparse     e_1 + e_101 (one coordinate in the support, one outside)
  dense      a fresh draw from N(0, Sigma) in every replication (a "typical" test point)
Methods ("core" = run in both (n, p) designs; the other two only for (200, 300)):
  oracle   OLS on the true support (sparse beta0 only)                                  [core]
  lasso    plug-in x_new' beta_lasso (LassoCV, 5 folds)                                   [core]
  ridge    plug-in, RidgeCV (efficient LOO over 81 alphas in 1e-3..1e5)                   [core]
  ridge*   plug-in, ridge with the single alpha from that grid that minimises this cell's RMSE
           in hindsight (an infeasible, generous benchmark)                              [core]
  LF       SIHR-style debiased estimator (lf.py; Cai, Cai & Guo 2021), initial = lasso above [core]
  ROT      rotation + Lasso nuisances on the full sample, no cross-fitting (Zhu-Bradic structure)
  TDML     the note's estimator ("est" in the table): rotation + 2-fold cross-fitting, Lasso for
           beta and for g                                                                [core]
  TDML_RF  the same estimator with a random forest for g ("est-RF"), on the same folds as TDML;
           RandomForestRegressor(n_estimators=200, max_features="sqrt", min_samples_leaf=5,
           n_jobs=1), settings fixed before any run                                     [core]
  DMLgen   dml_plr (dml.py) on (y, w, z), Lasso for E[y|z] and E[w|z], 2 folds (partialling-out)
Bound: sqrt(x_new' Sigma^{-1} x_new / n), the semiparametric efficiency bound for sigma = 1.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LassoCV, RidgeCV  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dml import dml_plr  # noqa: E402
from lf import lf  # noqa: E402
from taylored import rotation, taylored  # noqa: E402

R = int(os.environ.get("SIM_R", "150"))
N, P = int(os.environ.get("SIM_N", "200")), int(os.environ.get("SIM_P", "300"))
CORE_ONLY = os.environ.get("SIM_CORE", "0") == "1"  # skip ROT and DMLgen (used for (500, 1000))
TAG = "" if (N, P) == (200, 300) else f"_n{N}_p{P}"
SEED0 = 100 if (N, P) == (200, 300) else 200  # base seed of the data streams per design
Z95 = norm.ppf(0.975)
ALPHAS = np.logspace(-3, 5, 81)
OUT = os.path.join(os.environ.get("SIM_OUT") or os.path.dirname(os.path.abspath(__file__)), "results")


def lasso_cv():
    return LassoCV(cv=5, alphas=30, fit_intercept=False, max_iter=5000)


def nuis_cv():
    return LassoCV(cv=3, alphas=20, fit_intercept=False, max_iter=5000)


def forest(seed):
    return RandomForestRegressor(n_estimators=200, max_features="sqrt", min_samples_leaf=5,
                                 n_jobs=1, random_state=seed)


def toeplitz(rho, p=P):
    i = np.arange(p)
    return rho ** np.abs(i[:, None] - i[None, :])


def ridge_path(X, y, x):
    """x' beta_ridge(alpha) for every alpha in ALPHAS (sklearn convention ||y-Xb||^2 + alpha||b||^2)."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Uy = U.T @ y
    xv = Vt @ x
    return np.array([xv @ (s / (s**2 + a) * Uy) for a in ALPHAS])


def one_rep(X, y, beta, xnews, supp, rng, rf_seed):
    n, p = X.shape
    las = lasso_cv().fit(X, y)
    bl = las.coef_
    rid = RidgeCV(alphas=ALPHAS, fit_intercept=False).fit(X, y)
    if supp is not None:
        Xs = X[:, supp]
        bo = np.linalg.lstsq(Xs, y, rcond=None)[0]
        res = y - Xs @ bo
        Vo = res @ res / (n - len(supp)) * np.linalg.inv(Xs.T @ Xs)
    rows = []
    for kind, xn in xnews.items():
        th0 = float(xn @ beta)
        est = {}
        if supp is not None:
            est["oracle"] = (float(xn[supp] @ bo), float(np.sqrt(xn[supp] @ Vo @ xn[supp])))
        est["lasso"] = (float(xn @ bl), np.nan)
        est["ridge"] = (float(xn @ rid.coef_), np.nan)
        lfr = lf(X, y, xn, bl, rng=rng)
        est["LF"] = (lfr.est, lfr.se)
        if not CORE_ONLY:
            est["ROT"] = taylored(X, y, xn, lasso_cv(), nuis_cv(), crossfit=False, beta_full=bl)
        # The forest variant shares TDML's folds and beta fits; its own seed comes from outside
        # ``rng``, so it changes no other number.
        est["TDML"], est["TDML_RF"] = taylored(
            X, y, xn, nuis_cv(), [nuis_cv(), forest(rf_seed + (kind == "dense"))], rng=rng)
        if not CORE_ONLY:
            a, A = rotation(xn)
            dr = dml_plr(y, X @ a, X @ A.T, nuis_cv(), n_folds=2, seed=int(rng.integers(1 << 31)))
            est["DMLgen"] = (dr.theta, dr.se)
        path = ridge_path(X, y, xn) - th0
        for m, (e, se) in est.items():
            rows.append(dict(x_new=kind, method=m, err=e - th0, se=se, theta0=th0,
                             mu=lfr.mu if m == "LF" else np.nan))
        rows.append(dict(x_new=kind, method="_ridgepath", err=np.nan, se=np.nan, theta0=th0,
                         mu=np.nan, path=path))
    return rows


def run_design(name, Sigma, beta, seed):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(Sigma)
    Sinv = np.linalg.inv(Sigma)
    supp = np.flatnonzero(beta) if np.count_nonzero(beta) < N // 2 else None
    xs = np.zeros(P)
    xs[[0, 100]] = 1.0
    out = []
    for r in range(R):
        X = rng.standard_normal((N, P)) @ L.T
        y = X @ beta + rng.standard_normal(N)
        xd = L @ rng.standard_normal(P)
        xnews = {"sparse": xs, "dense": xd}
        bnd = {k: float(np.sqrt(v @ Sinv @ v / N)) for k, v in xnews.items()}
        for row in one_rep(X, y, beta, xnews, supp, rng, rf_seed=seed * 10_000 + 2 * r):
            row.update(design=name, rep=r, bound=bnd[row["x_new"]])
            out.append(row)
    return out


def summarise(df):
    paths = df[df.method == "_ridgepath"]
    main = df[df.method != "_ridgepath"].copy()
    extra = []
    for (d, k), g in paths.groupby(["design", "x_new"], sort=False):
        E = np.vstack(g.path.values)  # reps x alphas
        j = int(np.argmin(np.mean(E**2, axis=0)))
        for _, row in g.iterrows():
            extra.append(dict(design=d, x_new=k, method="ridge*", err=row.path[j], se=np.nan,
                              bound=row.bound, rep=row.rep, theta0=row.theta0, mu=ALPHAS[j]))
    main = pd.concat([main, pd.DataFrame(extra)], ignore_index=True)
    main["cover"] = np.where(main.se.notna(), (main.err.abs() <= Z95 * main.se).astype(float), np.nan)
    main["len_rel"] = 2 * Z95 * main.se / main.bound
    main["err_rel"] = main.err / main.bound
    g = main.groupby(["design", "x_new", "method"], sort=False)
    s = g.agg(bias=("err", "mean"), rmse=("err", lambda e: float(np.sqrt(np.mean(e**2)))),
              rmse_rel=("err_rel", lambda e: float(np.sqrt(np.mean(e**2)))),
              cover=("cover", "mean"), len_rel=("len_rel", "median"), reps=("err", "size"),
              mu=("mu", "median")).reset_index()
    return main, s


ORDER = ["oracle", "lasso", "ridge", "ridge*", "LF", "ROT", "TDML", "TDML_RF", "DMLgen"]
MLAB = {"ridge*": "ridge$^*$", "TDML": "est", "TDML_RF": "est-RF"}  # table labels
DLAB = {"I-sparse": r"$\Sigma=I$, sparse $\beta_0$", "T-sparse": r"Toeplitz(0.7), sparse $\beta_0$",
        "I-dense": r"$\Sigma=I$, dense $\beta_0$"}
PANELS = [("", 200, 300), ("_n500_p1000", 500, 1000)]


def to_tex(panels):
    """panels: list of (title, summary DataFrame). One tabular, one block of rows per panel."""
    ncol = 2 + len(ORDER)
    lines = [r"\begin{tabular}{ll" + "r" * len(ORDER) + "}", r"\toprule",
             "design & $x_{\\rm new}$ & " + " & ".join(MLAB.get(m, m) for m in ORDER) + r" \\"]
    for title, s in panels:
        lines += [r"\midrule", rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{title}}}}} \\", r"\midrule"]
        for (d, k), g in s.groupby(["design", "x_new"], sort=False):
            g = g.set_index("method")
            cells = []
            for m in ORDER:
                if m not in g.index:
                    cells.append("--")
                    continue
                r = g.loc[m]
                c = f"{r.rmse_rel:.2f}"
                if not np.isnan(r.cover):
                    c += f" ({r.cover:.2f})"
                cells.append(c)
            lines.append(f"{DLAB[d]} & {k} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_table():
    """Rebuild sim_table.tex from every summary file present (one panel per (n, p))."""
    panels, notes = [], []
    for (tag, n, p), letter in zip(PANELS, "abcdefgh"):
        f = os.path.join(OUT, f"sim_summary{tag}.csv")
        if not os.path.exists(f):
            continue
        s = pd.read_csv(f)
        reps = int(s.reps.max())
        panels.append((f"({letter}) $n={n}$, $p={p}$, {reps} replications per cell", s))
        notes.append(f"n={n}, p={p}, R={reps}")
    with open(os.path.join(OUT, "sim_table.tex"), "w") as fh:
        fh.write("% generated by run_sim.py: " + "; ".join(notes) + "\n" + to_tex(panels))


def main():
    if "--table-only" in sys.argv:  # rebuild sim_table.tex from the summaries in OUT
        write_table()
        return
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2026)
    b_sp = np.zeros(P)
    b_sp[[0, 10, 20, 30, 40]] = 0.5
    b_de = rng.standard_normal(P) / np.sqrt(P)
    designs = [("I-sparse", np.eye(P), b_sp), ("T-sparse", toeplitz(0.7), b_sp),
               ("I-dense", np.eye(P), b_de)]
    log = []
    rows = []
    for i, (nm, Sg, b) in enumerate(designs):
        rows += run_design(nm, Sg, b, SEED0 + i)
        log.append(f"# {nm} done {time.time() - t0:.0f}s")
        print(log[-1], flush=True)
    df = pd.DataFrame(rows)
    main_df, s = summarise(df)
    main_df.drop(columns=["path"], errors="ignore").to_csv(os.path.join(OUT, f"sim_raw{TAG}.csv"),
                                                          index=False)
    s.to_csv(os.path.join(OUT, f"sim_summary{TAG}.csv"), index=False, float_format="%.4f")
    write_table()
    pd.set_option("display.width", 200)
    txt = s.to_string(index=False, float_format=lambda v: f"{v:.3f}")
    log += [txt, f"# total {time.time() - t0:.0f}s, R={R}, n={N}, p={P}, core_only={CORE_ONLY}"]
    with open(os.path.join(OUT, f"sim_log{TAG}.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log[-2:]))


if __name__ == "__main__":
    main()
