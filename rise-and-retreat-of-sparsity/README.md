# The rise and retreat of sparsity: high-dimensional econometrics in retrospect

Code for the simulation in the section *Beyond sparsity* of the paper by Shimon Rudy Malka.
The simulation compares three estimators of a treatment coefficient when the controls are
sparse, approximately sparse or dense, and when the number of controls `p` is small or large
relative to the sample size `n`.

## Model

```
y_i = alpha * d_i + x_i'beta + eps_i,     d_i = x_i'gamma + v_i,     beta = gamma,
x_i ~ N(0, I_p),   alpha = 0.5,   n = 300,   ||beta||_2 = 1.
```

- Designs: *sparse* (the first 5 coefficients equal, the others zero), *approximately sparse*
  (`beta_j` proportional to `2^(-j/2)`), *dense* (all `p` coefficients equal).
- Errors: homoskedastic (independent standard normal), or heteroskedastic in the form used by
  Cattaneo, Jansson and Newey (2018), adapted to Gaussian controls, with unit variances.
- `p/n` takes the values 0.1, 0.25, 0.5, 0.75, 0.9, 1, 1.25, 1.5 and 2.
- 200 replications per cell, 54 cells (2 error forms x 3 designs x 9 values of `p/n`).

## Files

| File | What it does |
| --- | --- |
| `sim_sparse_dense.py` | The main simulation. For each cell it draws the data, computes three estimates of `alpha` with nominal 95% intervals, and records bias, standard deviation, mean standard error, root mean squared error and coverage. The estimators are OLS on all controls (only when `p + 2 < n`; classical standard error and `t` interval with homoskedastic errors, the Cattaneo-Jansson-Newey standard error with heteroskedastic errors), post-double-selection with the plug-in Lasso, and DML with five-fold cross-fitting and cross-validated Lasso fits. It then draws the two figures and writes the LaTeX macros for the numbers quoted in the text. |
| `cjn.py` | OLS with many covariates and the heteroskedasticity-robust variance estimator of Cattaneo, Jansson and Newey (2018). |
| `pds.py` | Plug-in Lasso with iterated penalty loadings (Belloni, Chen, Chernozhukov and Hansen, 2012) and post-double-selection (Belloni, Chernozhukov and Hansen, 2014) with a heteroskedasticity-robust standard error. |
| `dml.py` | Double/debiased machine learning for the partially linear model (Chernozhukov et al., 2018): partialling-out score, cross-fitting, optional repeated splits. |
| `check_decay_rate.py` | Side check, not reported in the paper: the approximately sparse design with homoskedastic errors and decay rates `rho` in {0.5, 0.707, 0.8, 0.9} (the paper uses 0.707), at `p/n` = 0.25 and 1, 40 replications per cell, post-double-selection and DML only. |
| `check_het_form.py` | Side check, not reported in the paper: six cells of the main simulation rerun with a second, simpler form of heteroskedasticity next to the main one, 100 replications per cell. With `--ols-only`: OLS with the Cattaneo-Jansson-Newey standard error at `p/n` = 0.5, 0.75 and 0.9 under both forms, 200 replications per cell. |
| `test_cjn.py`, `test_pds.py` | Sanity tests of `cjn.py` and `pds.py`. |
| `Makefile` | The commands below. |
| `results/` | The outputs of the runs used for the paper (see below). |

## Outputs and where they are used in the paper

| Output | Content | Use in the paper |
| --- | --- | --- |
| `results/sim_sparse_dense.csv` | One row per error form x design x `p/n` x estimator: number of replications (and of replications in which the interval is defined), bias and its Monte Carlo standard error, standard deviation, mean standard error, root mean squared error, coverage and its Monte Carlo standard error, the largest leverage (heteroskedastic OLS only) and the run time of the cell (missing for the homoskedastic sparse and dense cells). | Every figure and number below is computed from this file. |
| `results/sim_sparse_dense_log.txt` | Settings and run time of each batch of cells. | The total run time quoted in the paper is the sum of the batch times. |
| `output/figures/sim_sparse_dense.pdf` | Bias (top row) and coverage of the 95% intervals (bottom row) against `p/n`, homoskedastic errors; sparse, approximately sparse and dense controls from left to right. | The figure of the simulation with homoskedastic errors in the section *Beyond sparsity*. |
| `output/figures/sim_sparse_dense_het.pdf` | The same with heteroskedastic errors. Hollow markers show cells where the Cattaneo-Jansson-Newey standard error was not defined in some replications; their coverage is over the other replications. | The figure of the simulation with heteroskedastic errors, in the same section. |
| `output/generated/sim_sparse_dense_numbers.tex` | LaTeX macros: the settings (`n`, `alpha`, number of non-zero coefficients, replications, total run time), the bias and coverage of each estimator at each `p/n`, the range of its coverage and its largest absolute bias over the grid, the ratio of the mean OLS and post-double-selection standard errors, the largest leverage, and the number and share of replications in which the Cattaneo-Jansson-Newey standard error was not defined. | The numbers quoted in the text that describes the simulation and discusses the two figures. |
| `results/check_decay_rate.txt`, `results/check_het_form.txt`, `results/check_het_form_ols.txt` | Bias and coverage from the two side checks. | Not reported in the paper. |

The `output/` folder is not in the repository; `make figures` creates it from `results/`.

## Reproducing the results

Set up the environment as described in the top-level README, then run from this folder:

```sh
make test                         # sanity tests
make figures                      # figures and macros from results/, without re-simulating
make sims OUT=output/smoke R=2    # quick check of the whole simulation, 2 replications per cell
make sims OUT=output/rerun        # the full simulation from scratch, into output/rerun
make checks                       # the side checks; overwrites results/check_*.txt
```

`make sims` without `OUT` skips the cells already in `results/sim_sparse_dense.csv`, so with the
results in this repository it only redraws the figures and rewrites the macros. To rerun
everything in place instead, delete `results/sim_sparse_dense.csv` and
`results/sim_sparse_dense_log.txt` first.

The same without `make`:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_cjn.py test_pds.py
python sim_sparse_dense.py --from-csv
SIM_OUT=output/rerun python sim_sparse_dense.py
python check_decay_rate.py
python check_het_form.py
python check_het_form.py --ols-only
```

`sim_sparse_dense.py` reads two environment variables: `SIM_R`, the number of replications per
cell (default 200), and `SIM_OUT`, a folder that receives all outputs, results included.

## Run times

Single-threaded, from the logs in `results/`:

| Run | Time |
| --- | --- |
| `sim_sparse_dense.py`, all 54 cells, 200 replications | about 69 minutes (26.2 + 42.9 in two batches) |
| `check_decay_rate.py` | about 1.4 minutes |
| `check_het_form.py` | about 5.9 minutes |
| `check_het_form.py --ols-only` | about 0.3 minutes |

The tests take well under a minute, `make figures` a few seconds, and the quick check with
two replications per cell about one minute.

## Requirements

NumPy, SciPy, scikit-learn and Matplotlib, all in the top-level `requirements.txt`.

## Reproducibility

All random numbers come from fixed seeds. The main simulation derives one seed per cell from a
master seed with NumPy's `SeedSequence`, so a cell gives the same numbers whether it is run
alone or with the others, and an interrupted run resumes where it stopped. The side checks use
a fixed seed per cell. Run single-threaded with the versions in `requirements.txt`, the
scripts give the same numbers on every run; other versions of NumPy, SciPy or scikit-learn, or
several BLAS threads, can change them slightly.
