"""Monte Carlo for the note "Prediction intervals for cross-fitted machine learning".

Compares four interval methods at miscoverage alpha = 0.1, K = 5 folds, with a
random forest as the learner:

  CF-Q   the note's interval: full-sample fit plus the alpha/2 and 1 - alpha/2
         empirical quantiles of the signed out-of-fold residuals (Theorems 1-2);
  CF-S   the shortest variant: same residual quantiles, but the pair of levels
         (q, q + 1 - alpha) is chosen to minimize the width (Remark in Section 3);
  CV+    the CV+ interval of Barber, Candes, Ramdas & Tibshirani (2021);
  MV     majority vote over the K per-fold split-conformal intervals
         (Section 4 of the note; Gasparin & Ramdas 2024);
  Split  split conformal with a half/half split (Lei et al. 2018).

Three noise designs, all with Y = m(X) + eps and E[eps] = 0, sd(eps) = 0.5 on average:
  homo-gauss  eps ~ N(0, 0.5^2), independent of X;
  homo-skew   eps = 0.5 * (Exp(1) - 1), independent of X (asymmetric);
  hetero      eps = sigma(X1) * N(0, 1), sigma(x1) = 0.1 + 0.8 |x1| (eps depends on X).

For each replication the conditional coverage c(x) = P(Y in I(x) | data, X = x) is
computed exactly (the noise law is known) on n_test fresh test points, so the
training-conditional coverage is the average of c(x) over the test points.

Run from this folder (single-threaded, about 12 minutes):
    make
Outputs go to results/. SIM_OUT sends them to SIM_OUT/results instead, and SIM_R caps the number
of replications per sample size (for a quick check; replication r of each cell has its own seed,
so the replications run are the first ones of the full run).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor

ALPHA = 0.1
K = 5
P = 5
N_TEST = 2000
SIZES = {250: 200, 1000: 200, 4000: 100}  # n -> number of replications
if os.environ.get("SIM_R"):
    SIZES = {n: min(r, int(os.environ["SIM_R"])) for n, r in SIZES.items()}
DESIGNS = ["homo-gauss", "homo-skew", "hetero"]
METHODS = ["CF-Q", "CF-S", "CV+", "MV", "Split"]
BASE_SEED = 20261209
N_BINS = 20  # bins of x1 for the conditional-coverage figure

OUT = Path(os.environ.get("SIM_OUT") or Path(__file__).resolve().parent) / "results"


# --------------------------------------------------------------------------- model
def m_fun(x: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * x[:, 0]) + x[:, 1]


def sigma_fun(x: np.ndarray, design: str) -> np.ndarray:
    if design == "hetero":
        return 0.1 + 0.8 * np.abs(x[:, 0])
    return np.full(x.shape[0], 0.5)


def draw_noise(rng: np.random.Generator, x: np.ndarray, design: str) -> np.ndarray:
    n = x.shape[0]
    if design == "homo-skew":
        return 0.5 * (rng.exponential(1.0, n) - 1.0)
    return sigma_fun(x, design) * rng.standard_normal(n)


def noise_cdf(t: np.ndarray, x: np.ndarray, design: str) -> np.ndarray:
    """P(eps <= t | X = x), vectorized; t has shape (n_test, ...) broadcast against x."""
    if design == "homo-skew":
        u = 2.0 * t + 1.0  # eps <= t  <=>  Exp(1) <= 2t + 1
        return np.where(u > 0, -np.expm1(-np.maximum(u, 0.0)), 0.0)
    s = sigma_fun(x, design).reshape((-1,) + (1,) * (np.ndim(t) - 1))
    return norm.cdf(t / s)


def draw(rng, n, design):
    x = rng.uniform(-1.0, 1.0, (n, P))
    return x, m_fun(x) + draw_noise(rng, x, design)


def learner(seed: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=50, min_samples_leaf=5, max_features=0.5, n_jobs=1, random_state=seed
    )


# --------------------------------------------------------------------------- intervals
def order_stat(v: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    """k-th smallest value (1-based) along axis; +inf if k > len, -inf if k < 1."""
    n = v.shape[axis]
    if k > n:
        return np.full(np.delete(v.shape, axis), np.inf) if v.ndim > 1 else np.inf
    if k < 1:
        return np.full(np.delete(v.shape, axis), -np.inf) if v.ndim > 1 else -np.inf
    return np.take(np.partition(v, k - 1, axis=axis), k - 1, axis=axis)


def majority_vote(lo: np.ndarray, hi: np.ndarray):
    """Majority vote of K intervals per row: the set of y covered by > K/2 of them.

    lo, hi: (n_test, K). Returns segments as (a, b, keep) arrays of shape (n_test, 2K-1)."""
    ends = np.sort(np.concatenate([lo, hi], axis=1), axis=1)
    a, b = ends[:, :-1], ends[:, 1:]
    mid = 0.5 * (a + b)
    count = ((lo[:, None, :] <= mid[:, :, None]) & (mid[:, :, None] <= hi[:, None, :])).sum(axis=2)
    keep = count > lo.shape[1] / 2
    return a, b, keep


def one_rep(n: int, design: str, rep: int) -> dict:
    rng = np.random.default_rng([BASE_SEED, DESIGNS.index(design), n, rep])
    x, y = draw(rng, n, design)
    xt = rng.uniform(-1.0, 1.0, (N_TEST, P))
    mt = m_fun(xt)
    folds = rng.permutation(n) % K  # equal-size folds (up to one point)
    seed = int(rng.integers(2**31 - 1))

    # Cross-fitting: out-of-fold residuals and per-fold predictions at test points.
    resid = np.empty(n)
    pred_t = np.empty((N_TEST, K))
    for k in range(K):
        tr, te = folds != k, folds == k
        fit = learner(seed + k).fit(x[tr], y[tr])
        resid[te] = y[te] - fit.predict(x[te])
        pred_t[:, k] = fit.predict(xt)
    full_t = learner(seed + K).fit(x, y).predict(xt)

    cov, width = {}, {}

    def interval_cov(lo, hi):
        return noise_cdf(hi - mt, xt, design) - noise_cdf(lo - mt, xt, design)

    # CF-Q: Qhat(q) = ceil(n q)-th order statistic of the signed residuals.
    qlo = order_stat(resid, int(np.ceil(n * ALPHA / 2)))
    qhi = order_stat(resid, int(np.ceil(n * (1 - ALPHA / 2))))
    cov["CF-Q"] = interval_cov(full_t + qlo, full_t + qhi)
    width["CF-Q"] = np.full(N_TEST, qhi - qlo)

    # CF-S: shortest window of ceil(n(1-alpha)) + 1 consecutive order statistics,
    # i.e. [Qhat(j/n), Qhat((j + ceil(n(1-alpha)))/n)] with j chosen to minimize the width.
    rs = np.sort(resid)
    mwin = int(np.ceil(n * (1 - ALPHA)))
    j = int(np.argmin(rs[mwin:] - rs[: n - mwin]))
    cov["CF-S"] = interval_cov(full_t + rs[j], full_t + rs[j + mwin])
    width["CF-S"] = np.full(N_TEST, rs[j + mwin] - rs[j])

    # CV+: lower = floor(alpha (n+1))-th smallest of mu_{-k(i)}(x) - R_i,
    #      upper = ceil((1-alpha)(n+1))-th smallest of mu_{-k(i)}(x) + R_i.
    r_abs = np.abs(resid)
    mu = pred_t[:, folds]  # (N_TEST, n)
    lo = order_stat(mu - r_abs[None, :], int(np.floor(ALPHA * (n + 1))), axis=1)
    hi = order_stat(mu + r_abs[None, :], int(np.ceil((1 - ALPHA) * (n + 1))), axis=1)
    cov["CV+"] = interval_cov(lo, hi)
    width["CV+"] = hi - lo
    del mu

    # MV: per-fold split conformal, v_k = ceil((n_k + 1)(1 - alpha))-th smallest |resid| in fold k.
    v = np.array(
        [order_stat(r_abs[folds == k], int(np.ceil(((folds == k).sum() + 1) * (1 - ALPHA)))) for k in range(K)]
    )
    a, b, keep = majority_vote(pred_t - v, pred_t + v)
    seg = noise_cdf(b - mt[:, None], xt, design) - noise_cdf(a - mt[:, None], xt, design)
    cov["MV"] = np.where(keep, seg, 0.0).sum(axis=1)
    width["MV"] = np.where(keep, b - a, 0.0).sum(axis=1)

    # Split conformal, half/half.
    half = rng.permutation(n) < n // 2
    fit = learner(seed + K + 1).fit(x[half], y[half])
    r_cal = np.abs(y[~half] - fit.predict(x[~half]))
    vs = order_stat(r_cal, int(np.ceil((r_cal.size + 1) * (1 - ALPHA))))
    pt = fit.predict(xt)
    cov["Split"] = interval_cov(pt - vs, pt + vs)
    width["Split"] = np.full(N_TEST, 2 * vs)

    bins = np.minimum(((xt[:, 0] + 1) / 2 * N_BINS).astype(int), N_BINS - 1)
    rows = []
    for meth in METHODS:
        c = cov[meth]
        rows.append(
            dict(
                design=design, n=n, rep=rep, method=meth,
                coverage=c.mean(),                      # training-conditional coverage
                width=width[meth].mean(),
                cce=np.abs(c - (1 - ALPHA)).mean(),     # E_x |c(x) - (1 - alpha)|
                bins=np.bincount(bins, weights=c, minlength=N_BINS) / np.bincount(bins, minlength=N_BINS),
            )
        )
    return rows


# --------------------------------------------------------------------------- reporting
def write_outputs(rows: list[dict]) -> None:
    import csv

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "replications.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "n", "rep", "method", "coverage", "width", "cce"])
        for r in rows:
            w.writerow([r["design"], r["n"], r["rep"], r["method"],
                        f"{r['coverage']:.6f}", f"{r['width']:.6f}", f"{r['cce']:.6f}"])

    summ = {}
    for d in DESIGNS:
        for n in SIZES:
            for meth in METHODS:
                sel = [r for r in rows if r["design"] == d and r["n"] == n and r["method"] == meth]
                cvg = np.array([r["coverage"] for r in sel])
                summ[d, n, meth] = dict(
                    reps=len(sel),
                    cov=cvg.mean(),
                    cov_se=cvg.std(ddof=1) / np.sqrt(len(sel)),
                    cov_q10=np.quantile(cvg, 0.1),
                    width=np.mean([r["width"] for r in sel]),
                    cce=np.mean([r["cce"] for r in sel]),
                    bins=np.mean([r["bins"] for r in sel], axis=0),
                )
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "n", "method", "reps", "mean_coverage", "se_mean_coverage",
                    "q10_coverage", "mean_width", "mean_abs_condcov_error"])
        for (d, n, meth), s in summ.items():
            w.writerow([d, n, meth, s["reps"], f"{s['cov']:.4f}", f"{s['cov_se']:.4f}",
                        f"{s['cov_q10']:.4f}", f"{s['width']:.4f}", f"{s['cce']:.4f}"])

    # LaTeX tables (booktabs), one row per design x method, columns per n.
    ns = list(SIZES)

    def table(fname, cols, caption_note):
        lines = [
            r"\begin{tabular}{ll" + "rr" * len(ns) + "}",
            r"\toprule",
            " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in ns) + r" \\",
            " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(ns))),
            "Design & Method & " + " & ".join(f"{cols[0][0]} & {cols[1][0]}" for _ in ns) + r" \\",
            r"\midrule",
        ]
        for di, d in enumerate(DESIGNS):
            for mi, meth in enumerate(METHODS):
                cells = []
                for n in ns:
                    s = summ[d, n, meth]
                    cells += [f"{s[cols[0][1]]:.3f}", f"{s[cols[1][1]]:.3f}"]
                lab = r"\texttt{" + d + "}" if mi == 0 else ""
                lines.append(f"{lab} & {meth} & " + " & ".join(cells) + r" \\")
            if di < len(DESIGNS) - 1:
                lines.append(r"\addlinespace")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / fname).write_text(f"% generated by crossfit_pi_sim.py; {caption_note}\n" + "\n".join(lines) + "\n")

    table("table_coverage.tex", [("mean", "cov"), ("q10", "cov_q10")], "training-conditional coverage")
    table("table_width.tex", [("width", "width"), ("CCE", "cce")], "width and conditional-coverage error")

    # Max Monte Carlo standard error of the mean coverage, quoted in the text.
    se_max = max(s["cov_se"] for s in summ.values())
    (OUT / "mc_se.tex").write_text(f"{se_max:.3f}%\n")

    # Figure: mean conditional coverage against x1, largest n.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(ns)
    centers = -1 + (np.arange(N_BINS) + 0.5) * 2 / N_BINS
    styles = {"CF-Q": ("-", "o"), "CF-S": ("-", "x"), "CV+": ("--", "s"), "MV": (":", "^"), "Split": ("-.", "d")}
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
    for ax, d in zip(axes, DESIGNS):
        ax.axhline(1 - ALPHA, color="0.6", lw=0.8)
        for meth in METHODS:
            ls, mk = styles[meth]
            ax.plot(centers, summ[d, n, meth]["bins"], ls=ls, marker=mk, ms=3, lw=1, label=meth)
        ax.set_title(d, fontsize=9)
        ax.set_xlabel(r"$x_1$", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r"mean of $c(x)$ given $x_1$", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(OUT / "fig_condcov.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    if os.environ.get("OMP_NUM_THREADS") != "1":
        print("warning: set OMP_NUM_THREADS=1 to keep the run single-threaded", file=sys.stderr)
    t0 = time.time()
    rows = []
    for d in DESIGNS:
        for n, reps in SIZES.items():
            t1 = time.time()
            for rep in range(reps):
                rows += one_rep(n, d, rep)
            print(f"{d:11s} n={n:5d} reps={reps}: {time.time() - t1:6.1f}s", flush=True)
    write_outputs(rows)
    print(f"total {time.time() - t0:.1f}s; outputs in {OUT}")


if __name__ == "__main__":
    main()
