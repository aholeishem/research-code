# What does a block change? Excursion effects of monitor interventions in agent trajectories

Code for the simulation in the paper by Shimon Rudy Malka (*What does a block change? Excursion
effects of monitor interventions in agent trajectories. Theory for many independent sessions, and
a simulation*). A synthetic agent works through sessions of up to 12 steps; a monitor scores each
proposed action and, inside a band around the threshold, blocks it at random with a known
probability. The simulation checks the windowed WCLS estimator of the band-step excursion effects
(displacement of unsafe actions over one and three steps, task success): its coverage under a
fixed, an adaptive and a frozen band, its size when a block changes nothing (NULL), tied monitor
scores, the moderated fit with `S = (1, s - tau)` and its small-sample and resampling tests, and
a sharp-threshold (regression-discontinuity) estimator on deterministic logs.

Every setting (sessions, agent, monitor, grid, estimator settings, seeds) is in `config.py`; the
paper's appendix on the choices in the simulation states them.

## Files

| File | What it does |
| --- | --- |
| `config.py` | Every choice of the simulation: the three settings RETRY (blocked agents retry), DETER (a block deters) and NULL (a block changes nothing after its own step), the tied-score variant, the Monte Carlo grid, the adaptive and frozen bands, the estimator settings, the resampling tests, the VARY setting, the threshold check and the master seed. |
| `dgp.py` | The synthetic agent, environment and monitor, vectorized over sessions; the forked continuations with common random numbers that give the Monte Carlo truth. |
| `estimators.py` | The windowed WCLS estimator with no control, a predictable control (fitted on earlier batches) and a cross-fitted control; the cluster-robust (CR1) and bias-reduced (CR2) variances with Satterthwaite and approximate-Hotelling degrees of freedom; the naive differences in means; the sharp-threshold estimator; the bounded features of the control; the wild cluster bootstrap and the randomization test. |
| `run_sims.py` | The main simulation: the truth, every fixed-band, adaptive, frozen and sharp-threshold cell, and the summaries; then calls `report.py`. |
| `report.py` | Tables 1 to 6, the macros in `numbers.tex` and Figure 1. Run on its own, it redraws Tables 1 to 6 from the saved summaries. |
| `run_joint.py` | Small-sample tests of the moderated fit: CR2 variance, `t` tests with Satterthwaite degrees of freedom, and the approximate Hotelling test. |
| `run_boot.py` | Wild cluster bootstrap (Rademacher and Webb weights) and randomization tests of the moderated fit. |
| `run_vary.py` | CR1 and randomization tests of the moderated fit when effects vary across steps (VARY setting). |
| `run_thr.py` | Numerical check of the marginal value of the threshold. |
| `run_gram.py` | Two checks on the features of the control: the band-step Gram matrix is non-singular (Lemma 3), and how often the clip at `[-3, 3]` binds. |
| `test_sims.py` | Sanity tests of the simulator and the estimators (16 tests). |
| `Makefile` | The commands below. |
| `results/` | The outputs of the runs used for the paper (see below). |

## Outputs and where they are used in the paper

| Output (in `results/`) | Written by | Use in the paper |
| --- | --- | --- |
| `table_fixed.tex` | `run_sims.py` | Table 1: fixed band, RETRY. |
| `table_other.tex` | `run_sims.py` | Table 2: DETER and the adaptive band. |
| `fig_coverage.pdf` | `run_sims.py` | Figure 1: coverage against `N`, and the WCLS and naive estimates. |
| `table_null.tex` | `run_sims.py` | Table 3: size under NULL. |
| `table_more.tex` | `run_sims.py` | Table 4: tied scores and the frozen band. |
| `table_rd.tex` | `run_sims.py` | Table 5: sharp threshold on deterministic logs. |
| `table_mod.tex` | `run_sims.py` | Table 6: moderated effect. |
| `table_joint.tex` | `run_joint.py` | Table 7: small-sample tests of the moderated fit under NULL. |
| `table_boot.tex` | `run_boot.py` | Table 8: resampling tests. |
| `table_vary.tex` | `run_vary.py` | Table 9: effects that vary across steps. |
| `table_thr.tex` | `run_thr.py` | Table 10: derivative of the value at the threshold. |
| `numbers.tex`, `numbers_joint.tex`, `numbers_boot.tex`, `numbers_vary.tex`, `numbers_thr.tex`, `numbers_gram.tex` | the script of the same name (`numbers.tex`: `run_sims.py`) | LaTeX macros for every number quoted in the text. |
| `truth.csv` | `run_sims.py` | The Monte Carlo targets (forked continuations), with their Monte Carlo standard errors. |
| `summary.csv`, `size_null.csv` | `run_sims.py` | Bias, SD, mean standard error, coverage and rejection rates by cell, outcome and estimator; the tables are drawn from them. |
| `joint_cr2.csv`, `null_nonzero.csv`, `boot.csv`, `vary.csv`, `thr.csv`, `gram.csv` | the script of the same name (`null_nonzero.csv`: `run_joint.py`) | The results behind Tables 7 to 10 and the quoted numbers. |
| `run_log*.txt` | each script | Settings and run time of each part of the run. |

`run_sims.py` also writes the per-replication results to `_cache/`, which is not in the
repository. Figure 1 and `numbers.tex` need them, so they are redrawn only by a
run of `make sims`.

## Reproducing the results

Set up the environment as described in the top-level README, then run from this folder:

```sh
make test                         # sanity tests
make tables                       # Tables 1 to 9 (and the macros of 7 to 9) from results/, into output/tables/results/
make sims OUT=output/smoke R=2    # quick check of the main simulation, 2 replications per cell
make sims                         # the main simulation; overwrites results/
make joint                        # needs results/truth.csv, which `make sims` writes
make boot                         # likewise
make vary
make thr
make gram
make truth                        # recomputes truth.csv alone and checks it against the saved one
```

`R` sets the number of replications per cell for `make sims` and `make joint` (default 2,000),
`BOOT_R` that of `make boot` (default 1,000; at least 100). `OUT` sends all outputs, results
included, to another folder; `make joint OUT=...` and `make boot OUT=...` then read `truth.csv`
from that folder, so run `make sims OUT=...` there first. The scripts read the same settings
from the environment variables `SIM_R`, `SIM_BOOT_R` and `SIM_OUT`.

The same without `make`:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_sims.py
python run_sims.py
python run_joint.py
python run_boot.py
python run_vary.py
python run_thr.py
python run_gram.py
```

`make tables` redraws Tables 1 to 6 from `summary.csv`, which stores five decimals. A few bias
entries of Tables 4 and 5 (bias times 100, to two decimals) sit on a rounding boundary at five
decimals and can then differ in their last digit from the tables of the run itself, which are
the ones in `results/`. The tables and macros of `run_joint.py`, `run_boot.py` and `run_vary.py`
are redrawn exactly. So that `results/` keeps the tables of the runs, `make tables` copies its
inputs to `output/tables/results/` and writes the tables there; `make tables OUT=.` writes into
`results/`.

## Run times

Single-threaded, from the logs in `results/`:

| Run | Time |
| --- | --- |
| `run_sims.py` (truth and all cells, 2,000 replications) | about 12 minutes (726 seconds) |
| `run_sims.py --truth-only` | about 41 seconds |
| `run_joint.py` | about 17 minutes (1,026 seconds) |
| `run_boot.py` | about 7 minutes (399 seconds) |
| `run_vary.py` | about 3 minutes (162 seconds) |
| `run_thr.py` | about 20 seconds |
| `run_gram.py` | about 20 seconds |

The tests and `make tables` take a few seconds each, and the quick check with two replications
per cell about half a minute.

## Requirements

Besides NumPy, SciPy, pandas and Matplotlib, `run_sims.py` needs `pyarrow` to write the
per-replication results to `_cache/`, and the tests need `statsmodels`, against which they check
the cluster-robust variances. All are in the top-level `requirements.txt`.

## Reproducibility

Every random number comes from one master seed (`config.SEED`) through NumPy's `SeedSequence`,
with a separate stream for each part of the run (the seed namespaces in the code). The scripts
that rerun cells of `run_sims.py` (`run_joint.py`, `run_boot.py`) use the same streams, so they
reproduce its estimates replication by replication. Run single-threaded with the versions in
`requirements.txt`, the scripts give the same numbers on every run.
