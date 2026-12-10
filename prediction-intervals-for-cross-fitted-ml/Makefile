# Code for "Prediction intervals for cross-fitted machine learning: a research note".
# Run from this folder. PYTHON defaults to `python` (the environment of the top-level README).
PYTHON ?= python

# Single-threaded, as in the run that produced results/.
THREADS := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

.PHONY: all

# Monte Carlo of the note (about 12 minutes, fixed seeds): regenerates the two tables, the figure
# and the Monte Carlo standard error quoted in the text. Writes results/replications.csv,
# summary.csv, table_coverage.tex, table_width.tex, fig_condcov.pdf and mc_se.tex.
# OUT sends all outputs to OUT/results instead; R caps the replications per sample size:
#   make OUT=output/smoke R=2      under a minute
all:
	$(THREADS) $(if $(R),SIM_R=$(R)) $(if $(OUT),SIM_OUT=$(OUT)) $(PYTHON) crossfit_pi_sim.py
