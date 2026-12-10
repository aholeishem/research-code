# Code for "Debiasing a prediction at a given point: a DML reading of the Zhu-Bradic rotation:
# a research note". Run from this folder. PYTHON defaults to `python` (the environment of the
# top-level README).
PYTHON ?= python

# Single-threaded, as in the runs that produced results/.
THREADS := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# OUT sends all outputs to OUT/results instead of results/ of this folder.
OUTENV = $(if $(OUT),SIM_OUT=$(OUT))

.PHONY: validate test sims sims-large forest-check table

# Validation of the Python port of SIHR's LF() and of the note's algebra (about 10 seconds).
# Two of the checks use CVXPY; they are skipped if it is not installed.
validate:
	$(THREADS) $(PYTHON) -m pytest -q -p no:cacheprovider test_lf.py test_taylored.py

test: validate

# Table 1, panel (a): n = 200, p = 300, all methods, R = 150 replications per cell (about 20
# minutes). Writes results/sim_raw.csv, sim_summary.csv and sim_log.txt, and rebuilds
# sim_table.tex. R sets the replications per cell:
#   make sims OUT=output/smoke R=1      about 10 seconds
sims:
	$(THREADS) SIM_R=$(or $(R),150) $(OUTENV) $(PYTHON) run_sim.py

# Table 1, panel (b): n = 500, p = 1000, core methods (no ROT, no DMLgen), R = 100 (about 70
# minutes). Writes results/*_n500_p1000.* and rebuilds sim_table.tex.
sims-large:
	$(THREADS) SIM_R=$(or $(R),100) SIM_N=500 SIM_P=1000 SIM_CORE=1 $(OUTENV) $(PYTHON) run_sim.py

# How much of g0 the forest of est-RF learns (Toeplitz design, n = 200, p = 300, 50 replications;
# under a minute). Writes results/forest_check.txt.
forest-check:
	$(THREADS) $(if $(R),SIM_R=$(R)) $(OUTENV) $(PYTHON) forest_check.py

# sim_table.tex from the saved summaries, without re-simulating (seconds).
table:
	$(THREADS) $(OUTENV) $(PYTHON) run_sim.py --table-only
