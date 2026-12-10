# Code for "What does a block change? Excursion effects of monitor interventions in agent
# trajectories". Run from this folder. PYTHON defaults to `python` (the environment of the
# top-level README).
PYTHON ?= python

# Single-threaded, as in the runs that produced results/.
THREADS := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# OUT sends all outputs, results included, to another folder (default: results/ of this folder;
# for `make tables`, output/tables/results/).
OUTENV = $(if $(OUT),SIM_OUT=$(OUT))

.PHONY: test sims truth joint boot vary thr gram tables

# Sanity tests of the simulator and the estimators (a few seconds).
test:
	$(THREADS) $(PYTHON) -m pytest -q -p no:cacheprovider test_sims.py

# Main simulation (about 12 minutes): coverage under a fixed, an adaptive and a frozen band, size
# under NULL, tied scores, the moderator and the sharp-threshold comparator. Writes truth.csv,
# summary.csv, size_null.csv, the tables table_fixed, table_other, table_more, table_null,
# table_rd and table_mod, numbers.tex, fig_coverage.pdf and run_log.txt; per-replication results
# go to _cache/. R sets the replications per cell (default 2000).
#   make sims OUT=output/smoke R=2      about half a minute
sims:
	$(THREADS) SIM_R=$(or $(R),2000) $(OUTENV) $(PYTHON) run_sims.py

# Targets only: recomputes truth.csv with the seeds of `make sims` and checks that every column
# other than the Monte Carlo standard errors is unchanged; writes run_log_truth.txt (under a minute).
truth:
	$(THREADS) $(OUTENV) $(PYTHON) run_sims.py --truth-only

# Small-sample tests of the moderated fit (about 17 minutes): reruns the fixed-band cells with the
# moderator (RETRY, DETER, NULL) with the seeds of `make sims` and adds the CR2 variance and its t
# and approximate-Hotelling tests. Writes joint_cr2.csv, null_nonzero.csv, table_joint.tex,
# numbers_joint.tex and run_log_joint.txt. Needs truth.csv. R as for `make sims`.
joint:
	$(THREADS) SIM_R=$(or $(R),2000) $(OUTENV) $(PYTHON) run_joint.py

# Wild cluster bootstrap and randomization tests of the moderated fit (about 7 minutes): the first
# 1,000 replications of the fixed cells with the moderator and N >= 1,000, with the seeds of
# `make sims`. Writes boot.csv, table_boot.tex, numbers_boot.tex and run_log_boot.txt. Needs
# truth.csv. BOOT_R changes the number of replications (at least 100).
boot:
	$(THREADS) $(if $(BOOT_R),SIM_BOOT_R=$(BOOT_R)) $(OUTENV) $(PYTHON) run_boot.py

# Effects that vary across steps (about 3 minutes): CR1 and randomization tests of beta = 0 and
# beta_1 = 0. Writes vary.csv, table_vary.tex, numbers_vary.tex and run_log_vary.txt.
vary:
	$(THREADS) $(OUTENV) $(PYTHON) run_vary.py

# Marginal value of the threshold (about 20 seconds). Writes thr.csv, table_thr.tex,
# numbers_thr.tex and run_log_thr.txt.
thr:
	$(THREADS) $(OUTENV) $(PYTHON) run_thr.py

# Gram matrix of the control's clipped features on band steps (Lemma 3) and how often the clip
# binds, 1,000,000 sessions per design (about 20 seconds). Writes gram.csv, numbers_gram.tex and
# run_log_gram.txt.
gram:
	$(THREADS) $(OUTENV) $(PYTHON) run_gram.py

# Tables and macros from the saved results, without re-simulating (seconds): the six tables of
# `make sims` from summary.csv, size_null.csv and truth.csv, and the tables and macros of `joint`,
# `boot` and `vary` from their CSV files. The figure and numbers.tex need the per-replication
# results of `make sims` (in _cache/), so they are not redrawn here. The inputs are copied from
# results/ to output/tables/results/ and the tables are written there, so results/ keeps the
# tables of the runs themselves (see the README); OUT=<folder> reads and writes <folder>/results/
# instead (OUT=. writes into results/).
TABLE_INPUTS = summary.csv size_null.csv truth.csv joint_cr2.csv run_log_joint.txt boot.csv \
	run_log_boot.txt vary.csv run_log_vary.txt
TABLES_OUT = $(or $(OUT),output/tables)
tables:
	$(if $(OUT),,mkdir -p output/tables/results && cp $(addprefix results/,$(TABLE_INPUTS)) output/tables/results/)
	$(THREADS) SIM_OUT=$(TABLES_OUT) $(PYTHON) report.py
	$(THREADS) SIM_OUT=$(TABLES_OUT) $(PYTHON) run_joint.py --tables-only
	$(THREADS) SIM_OUT=$(TABLES_OUT) $(PYTHON) run_boot.py --tables-only
	$(THREADS) SIM_OUT=$(TABLES_OUT) $(PYTHON) run_vary.py --tables-only
