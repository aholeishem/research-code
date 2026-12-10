# Cross-fitting as one draw from the split distribution: a research note

Code for the simulation in the research note by Shimon Rudy Malka. Given the data, a cross-fitted
DML estimator still depends on the random partition of the sample into folds. The simulation
measures this split noise, `n E Var(theta_hat | D)`, in the partially linear model, as a function
of the number of folds, the sample size and the stability of the nuisance learner.

## Model

```
Y = theta0 D + g0(X) + U,   D = m0(X) + V,   X ~ N(0, I_5),   U, V ~ N(0, 1) independent,
theta0 = 0.5,   m0(x) = tanh(x1) + sin(x2) / 2,   g0(x) = cos(x1) + x2^2 / 2.
```

The estimator is DML2 with the partialling-out score; both nuisances are fitted by the same
learner. For each data set the script draws 20 partitions and records the variance of the
estimate over them (the split noise) and the estimate from the first partition (for the total
variance).

## Files

| File | What it does |
| --- | --- |
| `split_noise.py` | The simulation. Three studies: the number of folds (`n = 400`, `k`NN with `k = 15`, `K` in {2, 5, 10, 20}, 100 data sets); the sample size (`n` in {200, 400, 800, 1600}, `K` in {2, 5}, `k`NN with `k = 15` fixed and with `k_n = round(15 sqrt(n / 400))`, 50 data sets); and the nuisance learner (`n = 400`, `K = 5`: fixed true nuisances, OLS, `k`NN with `k` = 50, 15 and 5; 100 data sets). |
| `dml.py` | Double/debiased machine learning for the partially linear model (Chernozhukov et al., 2018); the simulation uses its cross-fitting routine `_crossfit`. |
| `Makefile` | The command below. |
| `results/` | The outputs of the run used for the note (see below). |

## Outputs and where they are used in the note

| Output (in `results/`) | Content | Use in the note |
| --- | --- | --- |
| `tab_K.tex`, `tab_K.csv` | Split noise and total variance (times `n`), with Monte Carlo standard errors, `nK` times the split noise, and the share of split noise in the total variance, by number of folds. | Table 1 (number of folds). |
| `tab_n.tex`, `tab_n.csv` | Split noise by sample size, for `K` = 2 and 5 and the two choices of `k`. | Table 2 (sample size). |
| `tab_learner.tex`, `tab_learner.csv` | Split noise, total variance, share and bias by nuisance learner. | Table 3 (nuisance learner). |
| `meta.tex` | LaTeX macros: data sets per cell (100, and 50 for Table 2) and partitions per data set (20). | The design paragraph of the simulation section. |

The `.tex` files are the table rows the note includes; the `.csv` files hold the same numbers
unrounded.

## Reproducing the results

Set up the environment as described in the top-level README, then run from this folder:

```sh
make sims                         # overwrites results/
make sims OUT=output/rerun        # the same, into output/rerun/results
```

The same without `make`:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python split_noise.py             # SIM_OUT=output/rerun python split_noise.py to write elsewhere
```

There are no tests and no quicker setting: the script always runs the full design.

## Run time

The script writes no log. Single-threaded, a full run takes about 3 to 5 minutes, depending on
the machine.

## Requirements

NumPy, SciPy and scikit-learn, all in the top-level `requirements.txt`.

## Reproducibility

All random numbers come from one seed (20261209), split by NumPy's `SeedSequence` into one stream
per study. Run single-threaded with the versions in `requirements.txt`, the script gives the same
numbers on every run.
