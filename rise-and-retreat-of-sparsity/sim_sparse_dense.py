"""OLS vs post-double-selection vs DML with sparse, approximately sparse and dense controls
(the simulation figures of the paper).

Design:

    y_i = alpha d_i + x_i'beta + eps_i,     d_i = x_i'gamma + v_i,     beta = gamma,
    x_i ~ N(0, I_p),  alpha = 0.5,  n = N.

Controls (||beta||_2 = 1 in all three, so gamma'beta = 1 and the bias from dropping every
control is gamma'beta / (||gamma||^2 + E v^2) = 1/2):
* sparse:   beta_j = 1/sqrt(5) for j <= 5, zero otherwise;
* decaying: beta_j proportional to RHO^(j-1) with RHO = 2^(-1/2) (each squared coefficient is
            half the previous one), rescaled to unit norm;
* dense:    beta_j = 1/sqrt(p) for every j.

Errors:
* homo: eps_i, v_i ~ N(0, 1), independent;
* het:  the heteroskedastic design of Cattaneo, Jansson & Newey (2018, Section 5), adapted to
        Gaussian controls by using the standardized index z_i = iota'x_i / sqrt(p) in place of
        their iota'w_i:
            Var(v_i | x_i)        = kappa_v   (1 + z_i^2),
            Var(eps_i | d_i, x_i) = kappa_eps (1 + (t(d_i) + z_i)^2),   t(a) = max(-2, min(a, 2)),
        with Gaussian shocks and kappa_v = 1/2, kappa_eps chosen so that Var(v) = Var(eps) = 1
        (kappa_eps by Monte Carlo with 10^6 draws, per design and p).

p/n runs over GRID. Estimators of alpha, all with nominal 95% intervals:
* OLS of y on d, all p controls and an intercept, only where p + 2 < n. homo: classical
  standard error and t quantile (exact under this design). het: the many-covariates
  heteroskedasticity-robust variance estimator of Cattaneo, Jansson & Newey (cjn.py) and
  the normal quantile; it is not defined in a replication where M o M is singular, and its
  coverage is then computed over the replications where it is defined (column reps_ci).
* post-double-selection (pds.py): plug-in Lasso on both equations, then OLS on the union,
  heteroskedasticity-robust standard error.
* DML: dml.dml_plr (dml.py), partialling-out score, K = 5 cross-fitting folds, one split,
  scikit-learn LassoCV (5-fold, 30 penalties, lambda_min / lambda_max = 0.01, tol 1e-3) for
  both E[y|x] and E[d|x]. (A finer path, 50 penalties down to 1e-3 with tol 1e-4, moved the
  estimates by less than 0.01 in spot checks and is about ten times slower near p = n.)

Outputs (all from this script, seeded, single-threaded; paths relative to this folder):
  results/sim_sparse_dense.csv                  one row per errors x design x p/n x estimator
  results/sim_sparse_dense_log.txt              settings and run time of each batch
  output/figures/sim_sparse_dense.pdf           homoskedastic errors (bias and coverage)
  output/figures/sim_sparse_dense_het.pdf       heteroskedastic errors
  output/generated/sim_sparse_dense_numbers.tex numbers quoted in the text

Run from this folder:  make sims  (or: python sim_sparse_dense.py)
Cells already in results/sim_sparse_dense.csv are not re-run (delete it and the log to start
over; the full run takes about 70 minutes on one core). Every cell has its own seed, so a cell
gives the same numbers whether it is run alone or with the others. ``SIM_R`` overrides the
number of replications, ``SIM_OUT`` redirects all outputs (for smoke tests). ``--from-csv``
redraws the figures and rewrites the macros from the results only.
"""

from __future__ import annotations

import csv
import os
import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LassoCV  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cjn import ols_cjn  # noqa: E402
from dml import dml_plr  # noqa: E402
from pds import post_double_selection  # noqa: E402

OUT = os.environ.get("SIM_OUT")
TEX = Path(OUT) if OUT else HERE / "output"
FIG = TEX / "figures"
GEN = TEX / "generated"
RES = Path(OUT) / "results" if OUT else HERE / "results"
CSV = RES / "sim_sparse_dense.csv"
LOG = RES / "sim_sparse_dense_log.txt"

SEED = 20261209
N = 300
ALPHA = 0.5
S_SPARSE = 5
RHO = 2 ** -0.5
GRID = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0]
DESIGNS = ["sparse", "decaying", "dense"]   # column order in the figures
ERRORS = ["homo", "het"]
# Seed block of each (errors, design). The blocks are fixed: a new design gets a new block, so
# the numbers of existing cells do not change.
SEED_BLOCK = {("homo", "sparse"): 0, ("homo", "dense"): 1, ("homo", "decaying"): 2,
              ("het", "sparse"): 3, ("het", "decaying"): 4, ("het", "dense"): 5}
R = int(os.environ.get("SIM_R", 200))
LEVEL = 0.95
DML_FOLDS = 5
LASSOCV = dict(cv=5, alphas=30, eps=1e-2, max_iter=2000, tol=1e-3)
ESTIMATORS = ["OLS", "PDS", "DML"]
KAPPA_V = 0.5
FIELDS = ["errors", "design", "p_over_n", "n", "p", "estimator", "reps", "reps_ci", "bias",
          "bias_mcse", "sd", "mean_se", "rmse", "coverage", "coverage_mcse", "max_lev_mean",
          "max_lev_max", "seconds"]


def coefficients(design: str, p: int) -> np.ndarray:
    if design == "sparse":
        b = np.zeros(p)
        b[:S_SPARSE] = 1.0 / np.sqrt(S_SPARSE)
        return b
    if design == "decaying":
        b = RHO ** np.arange(p)
        return b / np.linalg.norm(b)
    return np.full(p, 1.0 / np.sqrt(p))


def kappa_eps(design: str, p: int) -> float:
    """kappa_eps = 1 / E[1 + (t(d) + z)^2] in the heteroskedastic design, by Monte Carlo.

    Only (x'gamma, z) matter, and they are bivariate normal with unit variances and
    correlation c = gamma'iota / sqrt(p), so p-dimensional draws are not needed."""
    b = coefficients(design, p)
    c = min(1.0, float(b.sum() / np.sqrt(p)))
    rng = np.random.default_rng([SEED, 7, DESIGNS.index(design), p])
    m = 1_000_000
    g = rng.standard_normal(m)
    z = c * g + np.sqrt(1.0 - c * c) * rng.standard_normal(m)
    d = g + np.sqrt(KAPPA_V * (1.0 + z * z)) * rng.standard_normal(m)
    return float(1.0 / np.mean(1.0 + (np.clip(d, -2.0, 2.0) + z) ** 2))


def draw(n: int, p: int, design: str, errors: str, rng: np.random.Generator, k_eps=None):
    b = coefficients(design, p)  # beta = gamma = b
    X = rng.standard_normal((n, p))
    if errors == "homo":
        d = X @ b + rng.standard_normal(n)
        y = ALPHA * d + X @ b + rng.standard_normal(n)
        return y, d, X
    z = X.sum(axis=1) / np.sqrt(p)
    d = X @ b + np.sqrt(KAPPA_V * (1.0 + z * z)) * rng.standard_normal(n)
    eps = np.sqrt(k_eps * (1.0 + (np.clip(d, -2.0, 2.0) + z) ** 2)) * rng.standard_normal(n)
    y = ALPHA * d + X @ b + eps
    return y, d, X


def ols_all(y, d, X):
    """OLS coefficient on d with all controls; classical se; t quantile with n - p - 2 df."""
    n, p = X.shape
    A = np.column_stack([np.ones(n), X])
    coef_d, *_ = np.linalg.lstsq(A, d, rcond=None)
    vt = d - A @ coef_d  # FWL: d residualized on [1, X]
    a = float(vt @ y / (vt @ vt))
    Af = np.column_stack([A, d])
    coef, *_ = np.linalg.lstsq(Af, y, rcond=None)
    df = n - p - 2
    s2 = float(np.sum((y - Af @ coef) ** 2) / df)
    se = np.sqrt(s2 / (vt @ vt))
    q = student_t.ppf(0.5 + LEVEL / 2, df)
    return a, se, (a - q * se, a + q * se)


def one_cell(errors: str, design: str, pn: float, seed_cell):
    p = int(round(pn * N))
    rng = np.random.default_rng(seed_cell)
    out = {e: np.full((R, 3), np.nan) for e in ESTIMATORS}  # estimate, se, covered
    lev = np.full(R, np.nan)
    learner = LassoCV(**LASSOCV)
    k_eps = kappa_eps(design, p) if errors == "het" else None
    z = norm.ppf(0.5 + LEVEL / 2)
    for r in range(R):
        y, d, X = draw(N, p, design, errors, rng, k_eps)
        if p + 2 < N:
            if errors == "homo":
                a, se, (lo, hi) = ols_all(y, d, X)
                out["OLS"][r] = a, se, lo <= ALPHA <= hi
            else:
                res = ols_cjn(y, d, X)
                lev[r] = res.max_leverage
                cov = abs(res.alpha - ALPHA) <= z * res.se_hck if np.isfinite(res.se_hck) else np.nan
                out["OLS"][r] = res.alpha, res.se_hck, cov
        pds = post_double_selection(y, d, X)
        lo, hi = pds.ci(LEVEL)
        out["PDS"][r] = pds.alpha, pds.se, lo <= ALPHA <= hi
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            dml = dml_plr(y, d, X, learner, n_folds=DML_FOLDS, n_rep=1,
                          seed=int(rng.integers(2**31)))
        lo, hi = dml.ci(LEVEL)
        out["DML"][r] = dml.theta, dml.se, lo <= ALPHA <= hi
    return out, lev


def summarise(errors, design, pn, out, lev, seconds):
    rows = []
    for e in ESTIMATORS:
        a = out[e]
        est = a[:, 0][np.isfinite(a[:, 0])]
        if len(est) == 0:
            continue
        ok = np.isfinite(a[:, 1])
        se, cov = a[ok, 1], a[ok, 2]
        has_lev = e == "OLS" and np.any(np.isfinite(lev))
        rows.append(dict(
            errors=errors, design=design, p_over_n=pn, n=N, p=int(round(pn * N)), estimator=e,
            reps=len(est), reps_ci=int(ok.sum()),
            bias=est.mean() - ALPHA, bias_mcse=est.std(ddof=1) / np.sqrt(len(est)),
            sd=est.std(ddof=1), mean_se=se.mean(), rmse=np.sqrt(np.mean((est - ALPHA) ** 2)),
            coverage=cov.mean(), coverage_mcse=np.sqrt(cov.mean() * (1 - cov.mean()) / len(cov)),
            max_lev_mean=float(np.nanmean(lev)) if has_lev else float("nan"),
            max_lev_max=float(np.nanmax(lev)) if has_lev else float("nan"),
            seconds=seconds,
        ))
    return rows


# ------------------------------------------------------------------------------- figure
COLORS = {"OLS": "#257de0", "PDS": "#f47230", "DML": "#00b894"}
MARKERS = {"OLS": "o", "PDS": "s", "DML": "^"}
LINESTYLES = {"OLS": "-", "PDS": "--", "DML": "-."}
INK, INK2 = "#191919", "#666666"
TITLES = {"sparse": "Sparse (5 equal non-zero)",
          "decaying": r"Approx. sparse ($\beta_j \propto 2^{-j/2}$)",
          "dense": "Dense (all equal)"}


def labels(errors):
    ols = "OLS, all controls" if errors == "homo" else "OLS, all controls (CJN s.e.)"
    return {"OLS": ols, "PDS": "Post-double-selection Lasso", "DML": "DML (cross-fitted, Lasso-CV)"}


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": 150,
    })


def figure(rows, errors, name):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6), sharex=True, sharey="row")
    lab = labels(errors)
    for j, design in enumerate(DESIGNS):
        for e in ESTIMATORS:
            rr = [r for r in rows if r["errors"] == errors and r["design"] == design
                  and r["estimator"] == e]
            if not rr:
                continue
            x = [r["p_over_n"] for r in rr]
            kw = dict(color=COLORS[e], marker=MARKERS[e], linestyle=LINESTYLES[e], label=lab[e])
            axes[0, j].plot(x, [r["bias"] for r in rr], **kw)
            axes[1, j].plot(x, [r["coverage"] for r in rr], **kw)
            # cells where the interval was not defined in every replication: hollow marker
            part = [r for r in rr if r["reps_ci"] < r["reps"]]
            if part:
                axes[1, j].plot([r["p_over_n"] for r in part], [r["coverage"] for r in part],
                                linestyle="none", marker=MARKERS[e], markerfacecolor="white",
                                markeredgecolor=COLORS[e], zorder=5)
        axes[0, j].set_title(TITLES[design])
        axes[0, j].axhline(0, color=INK2, lw=0.8)
        axes[1, j].axhline(LEVEL, color=INK2, lw=0.8, ls=":")
        for i in range(2):
            axes[i, j].axvline(1.0, color="#bbbbbb", lw=0.8, ls=(0, (2, 2)))
        axes[1, j].set_xlabel("$p/n$")
        axes[1, j].set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    axes[0, 0].set_ylabel(r"bias of $\hat\alpha$ (true $\alpha=0.5$)")
    axes[1, 0].set_ylabel("coverage of the 95% interval")
    axes[1, 0].set_ylim(-0.02, 1.02)
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


PTAG = {0.1: "Ten", 0.25: "Quarter", 0.5: "Half", 0.75: "ThreeQuarter", 0.9: "NinetyPct",
        1.0: "One", 1.25: "OneQuarter", 1.5: "OneHalf", 2.0: "Two"}
DTAG = {"sparse": "Sparse", "decaying": "Decay", "dense": "Dense"}
ETAG = {"homo": "", "het": "Het"}


def numbers(rows, minutes):
    """LaTeX macros for the numbers quoted in the text.

    Names: Sim[Het]{Sparse,Decay,Dense}{OLS,PDS,DML}{Cov,Bias}{Ten,...,Two} per grid point,
    ...{CovMin,CovMax,AbsBiasMax} over the grid. Counts and shares of replications are taken
    from the CSV (columns reps and reps_ci), not from SIM_R."""
    def get(errors, design, pn, e, key):
        for r in rows:
            if (r["errors"], r["design"], r["p_over_n"], r["estimator"]) == (errors, design, pn, e):
                return r[key]
        return float("nan")

    def pct(x):
        return f"{100 * x:.0f}\\%"

    reps_all = {int(r["reps"]) for r in rows}
    if len(reps_all) != 1:  # the text quotes one replication count for every point
        raise ValueError(f"cells with different replication counts {sorted(reps_all)}")
    m = {
        "SimN": f"{N}", "SimR": f"{reps_all.pop()}",
        "SimAlpha": f"{ALPHA}", "SimS": f"{S_SPARSE}",
        "SimMinutes": f"{minutes:.0f}",
    }
    for errors in ERRORS:
        for design in DESIGNS:
            tag = ETAG[errors] + DTAG[design]
            for e in ESTIMATORS:
                rr = [r for r in rows if r["errors"] == errors and r["design"] == design
                      and r["estimator"] == e]
                if not rr:
                    continue
                m[f"Sim{tag}{e}CovMin"] = pct(min(r["coverage"] for r in rr))
                m[f"Sim{tag}{e}CovMax"] = pct(max(r["coverage"] for r in rr))
                m[f"Sim{tag}{e}AbsBiasMax"] = f"{max(abs(r['bias']) for r in rr):.3f}"
                for pn, ptag in PTAG.items():
                    c = get(errors, design, pn, e, "coverage")
                    if not np.isnan(c):
                        m[f"Sim{tag}{e}Cov{ptag}"] = pct(c)
                        m[f"Sim{tag}{e}Bias{ptag}"] = f"{get(errors, design, pn, e, 'bias'):.3f}"
    # width cost of OLS: ratio of mean standard errors, OLS / post-double-selection
    for pn in (0.5, 0.9):
        m[f"SimSparseSERatio{PTAG[pn]}"] = \
            f"{get('homo', 'sparse', pn, 'OLS', 'mean_se') / get('homo', 'sparse', pn, 'PDS', 'mean_se'):.1f}"
    # CJN: largest leverage over the three designs (it depends on X only), and the replications
    # dropped because the variance estimate is not positive (M o M was invertible in all of them)
    for pn in (0.25, 0.5):
        m[f"SimHetMaxLev{PTAG[pn]}"] = \
            f"{max(get('het', dsg, pn, 'OLS', 'max_lev_max') for dsg in DESIGNS):.2f}"
    # (the text quotes a count at p/n = 0.75 and shares of each cell's replications at 0.9)
    cells = {pn: [(get("het", dsg, pn, "OLS", "reps"), get("het", dsg, pn, "OLS", "reps_ci"))
                  for dsg in DESIGNS] for pn in (0.75, 0.9)}
    m[f"SimHetOLSDroppedCountMax{PTAG[0.75]}"] = f"{max(r - c for r, c in cells[0.75]):.0f}"
    m[f"SimHetOLSDroppedMin{PTAG[0.9]}"] = pct(min((r - c) / r for r, c in cells[0.9]))
    m[f"SimHetOLSDroppedMax{PTAG[0.9]}"] = pct(max((r - c) / r for r, c in cells[0.9]))
    # heteroskedastic OLS (CJN): coverage range over the three designs for p/n <= 0.5, and the
    # largest absolute bias over all cells
    low = [r for r in rows if r["errors"] == "het" and r["estimator"] == "OLS" and r["p_over_n"] <= 0.5]
    if low:
        m["SimHetOLSCovMinLow"] = pct(min(r["coverage"] for r in low))
        m["SimHetOLSCovMaxLow"] = pct(max(r["coverage"] for r in low))
    het_ols = [r for r in rows if r["errors"] == "het" and r["estimator"] == "OLS"]
    if het_ols:
        m["SimHetOLSAbsBiasMax"] = f"{max(abs(r['bias']) for r in het_ols):.3f}"
    GEN.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by sim_sparse_dense.py; do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (GEN / "sim_sparse_dense_numbers.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------- results I/O
def read_rows():
    if not CSV.exists():
        return []
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.setdefault("errors", "homo")       # rows without an errors column are homoskedastic
        r["reps_ci"] = r.get("reps_ci") or r["reps"]
        for k in FIELDS:
            if k not in ("errors", "design", "estimator"):
                v = r.get(k)
                r[k] = float(v) if v not in (None, "") else float("nan")
    return rows


def write_rows(rows):
    order = {(e, d): i for i, (e, d) in enumerate((e, d) for e in ERRORS for d in DESIGNS)}
    rows = sorted(rows, key=lambda r: (order[(r["errors"], r["design"])], r["p_over_n"],
                                       ESTIMATORS.index(r["estimator"])))
    RES.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in FIELDS})


def total_minutes():
    if not LOG.exists():
        return 0.0
    return sum(float(x) for x in re.findall(r"([0-9.]+) min", LOG.read_text()))


def from_csv():
    """Redraw the figures and rewrite the macros from results/ without re-simulating."""
    rows = read_rows()
    figure(rows, "homo", "sim_sparse_dense.pdf")
    figure(rows, "het", "sim_sparse_dense_het.pdf")
    numbers(rows, total_minutes())


def main():
    if "--from-csv" in sys.argv:
        from_csv()
        return
    rows = read_rows()
    done = {(r["errors"], r["design"], r["p_over_n"]) for r in rows}
    seeds = np.random.SeedSequence(SEED).spawn(len(SEED_BLOCK) * len(GRID))
    todo = [(e, d, pn) for e in ERRORS for d in DESIGNS for pn in GRID if (e, d, pn) not in done]
    t0 = time.time()
    for errors, design, pn in todo:
        tc = time.time()
        out, lev = one_cell(errors, design, pn, seeds[SEED_BLOCK[(errors, design)] * len(GRID)
                                                       + GRID.index(pn)])
        rr = summarise(errors, design, pn, out, lev, time.time() - tc)
        rows += rr
        write_rows(rows)  # after every cell, so an interrupted run can resume
        msg = " ".join(f"{r['estimator']}: bias {r['bias']:+.3f} cov {r['coverage']:.2f}"
                       + (f" ({int(r['reps_ci'])}/{int(r['reps'])})" if r["reps_ci"] < r["reps"] else "")
                       for r in rr)
        print(f"{errors:4s} {design:8s} p/n={pn:<4} ({time.time() - tc:6.1f}s)  {msg}", flush=True)
    minutes = (time.time() - t0) / 60
    if todo:
        new = not LOG.exists()
        with open(LOG, "a") as f:
            if new:
                f.write(f"seed={SEED} n={N} R={R} alpha={ALPHA} s_sparse={S_SPARSE} rho={RHO:.6f}"
                        f" grid={GRID}\nDML folds={DML_FOLDS} LassoCV={LASSOCV}\n")
            f.write(f"batch of {len(todo)} cells: {minutes:.1f} min (single-threaded)\n")
    figure(rows, "homo", "sim_sparse_dense.pdf")
    figure(rows, "het", "sim_sparse_dense_het.pdf")
    numbers(rows, total_minutes())
    print(f"done in {minutes:.1f} min; total {total_minutes():.1f} min", flush=True)


if __name__ == "__main__":
    main()
