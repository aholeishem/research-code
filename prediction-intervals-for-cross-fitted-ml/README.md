# Prediction intervals for cross-fitted machine learning: a research note

Code for the simulation in the research note by Shimon Rudy Malka. The note studies the
prediction interval built from a full-sample fit and the empirical quantiles of the signed
out-of-fold residuals of a cross-fitted learner. The simulation compares its training-conditional
and conditional coverage, and its width, with a shortest variant, CV+, a majority vote of the
per-fold split-conformal intervals, and split conformal.

## Model

`X ~ Uniform[-1, 1]^5`, `Y = sin(pi x1) + x2 + eps`, with three noise laws of standard deviation
0.5 on average: `homo-gauss` (`eps ~ N(0, 0.5^2)`), `homo-skew` (`eps = 0.5 (Exp(1) - 1)`), both
independent of `X`, and `hetero` (`eps = (0.1 + 0.8 |x1|) N(0, 1)`). The learner is a random
forest (50 trees, minimum leaf size 5, half of the features per split), `K = 5` folds,
miscoverage `alpha = 0.1`, and `n` in {250, 1000, 4000} with 200, 200 and 100 replications.
Because the noise law is known, the conditional coverage of each interval is computed exactly at
2,000 test points per replication.

## Files

| File | What it does |
| --- | --- |
| `crossfit_pi_sim.py` | The simulation. For each design, `n` and replication it fits the cross-fitted and full-sample forests, builds the five intervals (CF-Q, the note's interval; CF-S, its shortest variant; CV+; MV, the majority vote; Split, split conformal with a half/half split), computes their exact conditional coverage at the test points, and then writes the summaries, the two tables, the figure and the largest Monte Carlo standard error. |
| `Makefile` | The command below. |
| `results/` | The outputs of the run used for the note (see below). |

## Outputs and where they are used in the note

| Output (in `results/`) | Content | Use in the note |
| --- | --- | --- |
| `table_coverage.tex` | Mean training-conditional coverage and its 10% quantile across training sets, by design, method and `n`. | Table 1. |
| `table_width.tex` | Mean width and mean absolute conditional-coverage error, by design, method and `n`. | Table 2. |
| `fig_condcov.pdf` | Mean conditional coverage against `x1`, `n = 4000`, one panel per design. | Figure 1. |
| `mc_se.tex` | The largest Monte Carlo standard error of a mean coverage in Table 1. | Quoted in the simulation section. |
| `summary.csv` | The numbers behind the tables, to four decimals, with the standard errors. | The numbers quoted in the simulation section. |
| `replications.csv` | One row per design, `n`, replication and method: coverage, width and conditional-coverage error. | The raw output that the summaries are computed from. |

## Reproducing the results

Set up the environment as described in the top-level README, then run from this folder:

```sh
make                              # the full simulation; overwrites results/
make OUT=output/smoke R=2         # quick check: the first 2 replications of each cell, into output/smoke
```

`R` caps the number of replications per sample size and `OUT` sends all outputs to
`OUT/results`; the script reads them from the environment variables `SIM_R` and `SIM_OUT`. Each
replication has its own seed, so the replications of a quick check are the first ones of the
full run, with the same numbers.

The same without `make`:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python crossfit_pi_sim.py
```

There are no tests.

## Run time

The script writes no log; the note states about 12 minutes for a full run, single-threaded. The
quick check with two replications per cell takes about ten seconds.

## Requirements

NumPy, SciPy, scikit-learn and Matplotlib, all in the top-level `requirements.txt`.

## Reproducibility

Replication `r` of design `d` at sample size `n` draws all its random numbers from the seed
`[20261209, d, n, r]`, and the forests take their seeds from that stream. Run single-threaded with
the versions in `requirements.txt`, the script gives the same numbers on every run. The figure
is saved without a creation date.
