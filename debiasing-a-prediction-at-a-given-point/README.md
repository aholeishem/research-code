# Debiasing a prediction at a given point: a DML reading of the Zhu-Bradic rotation: a research note

Code for the research note by Shimon Rudy Malka. The note estimates `theta0 = x_new' beta0`, the
value of a high-dimensional linear regression at a given point `x_new`, by rotating the
covariates so that `theta0` becomes the coefficient of one regressor, and then applying the
partialling-out estimator with cross-fitting. The simulation compares it with plug-in Lasso and
ridge predictions, an oracle, a Python port of the LF estimator of the SIHR package, the rotation
without cross-fitting, and generic DML.

## Files

| File | What it does |
| --- | --- |
| `taylored.py` | The note's estimator (`taylored`; "est" and "est-RF" in the note's table): the rotation of the covariates, then K-fold cross-fitting with a Lasso for `beta` and any learner for `E[w \| z]`, with its standard error. Also the version without cross-fitting ("ROT"). |
| `lf.py` | A Python port of the linear-model branch of `LF()` from the R package SIHR (Cai, Cai and Guo, 2021; Rakshit, Wang, Cai and Guo, 2024): the projection direction from the Lagrangian dual by coordinate descent, SIHR's tuning of `mu`, and its standard error. The appendix of the note describes what is and is not reproduced. |
| `dml.py` | Double/debiased machine learning for the partially linear model (Chernozhukov et al., 2018), used for the "DMLgen" column. |
| `run_sim.py` | The simulation of the note: three designs, two kinds of `x_new`, nine methods; writes the raw results, the summaries and the table. |
| `forest_check.py` | The check quoted in the note's discussion of the forest column: how much of `g0` the random forest of est-RF recovers, and how its errors compare with those of `g_hat = 0`. |
| `test_lf.py` | Validation of the LF port, as listed in the note's appendix: equality with OLS in low dimension, the dual-to-primal map, agreement with a direct solve of the primal quadratic program (CVXPY), the rule that decides whether the program is solvable (CVXPY), a low-dimensional Monte Carlo of coverage, and the reduced linear program for the smallest feasible `mu`. |
| `test_taylored.py` | Numerical checks of the note's algebra: the rotation, the closed form of Lemma 1, the one-step form of Proposition 1, and that the moment with `E[y \| z]` in place of `f0` is not orthogonal in `g`. |
| `pytest.ini` | Registers the `slow` marker of one test. |
| `Makefile` | The commands below. |
| `results/` | The outputs of the runs used for the note (see below). |

## Outputs and where they are used in the note

| Output (in `results/`) | Content | Use in the note |
| --- | --- | --- |
| `sim_table.tex` | Root mean squared error relative to the efficiency scale, and coverage of the 95% intervals, for every design, kind of `x_new` and method. | Table 1 (panel (a) from `sim_summary.csv`, panel (b) from `sim_summary_n500_p1000.csv`), and the numbers quoted in the simulation section. |
| `sim_summary.csv`, `sim_summary_n500_p1000.csv` | One row per design, `x_new` and method: bias, RMSE, relative RMSE, coverage, median relative interval length, replications, median tuning parameter. | Table 1. |
| `sim_raw.csv`, `sim_raw_n500_p1000.csv` | One row per replication, design, `x_new` and method: error, standard error, `theta0`, efficiency scale. | The raw output that the summaries are computed from. |
| `sim_log.txt`, `sim_log_n500_p1000.txt` | Run time of each design, the summary, and the settings. | Run times. |
| `forest_check.txt` | For est, est-RF and `g_hat = 0`: relative RMSE and bias, the share of `g0` recovered out of fold, and the correlations of the errors. | The forest check in the discussion of the results (`make forest-check`). |

## Reproducing the results

Set up the environment as described in the top-level README, then run from this folder:

```sh
make validate                     # validation of the LF port and of the algebra (also: make test)
make table                        # sim_table.tex from the saved summaries, without re-simulating
make sims OUT=output/smoke R=1    # quick check of panel (a), one replication per cell
make sims                         # Table 1, panel (a): n = 200, p = 300, all methods
make sims-large                   # Table 1, panel (b): n = 500, p = 1000, core methods
make forest-check                 # the forest check
```

`make sims` and `make sims-large` overwrite their own files in `results/` and rebuild
`sim_table.tex` from every summary present. `R` sets the number of replications per cell
(defaults 150 and 100) and `OUT` sends all outputs to `OUT/results`. The scripts read the
environment variables `SIM_R`, `SIM_N`, `SIM_P`, `SIM_CORE` (1: core methods only) and
`SIM_OUT`; `make sims-large` sets `SIM_N=500 SIM_P=1000 SIM_CORE=1`.

The same without `make`:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_lf.py test_taylored.py
python run_sim.py
SIM_R=100 SIM_N=500 SIM_P=1000 SIM_CORE=1 python run_sim.py
python forest_check.py
```

## Run times

Single-threaded, from the logs in `results/`:

| Run | Time |
| --- | --- |
| `make sims` (n = 200, p = 300, 150 replications per cell) | about 19 minutes (1,163 seconds) |
| `make sims-large` (n = 500, p = 1000, 100 replications per cell) | about 67 minutes (4,049 seconds) |

`forest_check.py` writes no run time; it takes under a minute. The validation takes a few seconds,
and the quick check with one replication per cell about ten seconds (about half a minute for
`make sims-large R=1`).

## Requirements

The validation uses CVXPY with the Clarabel solver for two of its checks (they are skipped if
CVXPY is not installed); no other paper in this repository needs it. The simulation uses NumPy,
SciPy, pandas and scikit-learn. All are in the top-level `requirements.txt`.

## Reproducibility

The seeds are fixed: one data stream per design (seeds 100 to 102 for panel (a), 200 to 202 for
panel (b), 300 for the forest check), and a seed per replication for the random forest, taken
outside the data stream so that the forest leaves every other number unchanged. The dense
`beta0` is drawn once from seed 2026. Run single-threaded with the versions in
`requirements.txt`, the scripts give the same numbers on every run.
