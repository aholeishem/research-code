# Code for "The rise and retreat of sparsity: high-dimensional econometrics in retrospect".
# Run from this folder. PYTHON defaults to `python` (the environment of the top-level README).
PYTHON ?= python

# Single-threaded, as in the runs that produced results/.
THREADS := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

.PHONY: test figures sims checks

# Sanity tests of the plug-in Lasso / post-double-selection and CJN helpers (under a minute).
test:
	$(THREADS) $(PYTHON) -m pytest -q -p no:cacheprovider test_cjn.py test_pds.py

# Figures and LaTeX macros from results/sim_sparse_dense.csv, without re-simulating (seconds).
# Written to output/figures and output/generated.
figures:
	$(THREADS) $(PYTHON) sim_sparse_dense.py --from-csv

# Main simulation. Cells already in results/sim_sparse_dense.csv are skipped, so with the
# results in this repository it only redraws the figures and rewrites the macros.
# R sets the number of replications per cell (default 200). OUT sends all outputs, results
# included, to another folder, so that every cell is run from scratch:
#   make sims OUT=output/rerun          about 70 minutes on one core
#   make sims OUT=output/smoke R=2      about one minute
sims:
	$(THREADS) SIM_R=$(or $(R),200) $(if $(OUT),SIM_OUT=$(OUT)) $(PYTHON) sim_sparse_dense.py

# Side checks, not reported in the paper (about 8 minutes): decay rate of the approximately
# sparse design, and a second form of heteroskedasticity. They overwrite results/check_*.txt.
checks:
	$(THREADS) $(PYTHON) check_decay_rate.py
	$(THREADS) $(PYTHON) check_het_form.py
	$(THREADS) $(PYTHON) check_het_form.py --ols-only
