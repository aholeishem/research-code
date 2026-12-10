# Code for "Cross-fitting as one draw from the split distribution: a research note".
# Run from this folder. PYTHON defaults to `python` (the environment of the top-level README).
PYTHON ?= python

# Single-threaded, as in the run that produced results/.
THREADS := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

.PHONY: sims

# Split-noise simulation (about 5 minutes, fixed seed): the three tables of the note and the
# settings it quotes. Writes results/tab_K, tab_n and tab_learner (.csv and .tex) and meta.tex.
# OUT sends all outputs to OUT/results instead.
sims:
	$(THREADS) $(if $(OUT),SIM_OUT=$(OUT)) $(PYTHON) split_noise.py
