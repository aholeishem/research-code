# Research code

This repository holds the code for papers by Shimon Rudy Malka, one folder per paper.
Each folder has its own README that says what the scripts compute and how to reproduce the
results.

| Folder | Paper |
| --- | --- |
| [`rise-and-retreat-of-sparsity/`](rise-and-retreat-of-sparsity/) | *The rise and retreat of sparsity: high-dimensional econometrics in retrospect* |
| [`debiasing-a-prediction-at-a-given-point/`](debiasing-a-prediction-at-a-given-point/) | *Debiasing a prediction at a given point: a DML reading of the Zhu-Bradic rotation: a research note* |
| [`cross-fitting-as-one-draw/`](cross-fitting-as-one-draw/) | *Cross-fitting as one draw from the split distribution: a research note* |
| [`prediction-intervals-for-cross-fitted-ml/`](prediction-intervals-for-cross-fitted-ml/) | *Prediction intervals for cross-fitted machine learning: a research note* |
| [`what-does-a-block-change/`](what-does-a-block-change/) | *What does a block change? Excursion effects of monitor interventions in agent trajectories* |

## Setting up an environment

The code uses Python 3.12. The versions in `requirements.txt` are those used for the results
in this repository. Not every paper needs every package: pandas is used only in
`debiasing-a-prediction-at-a-given-point/` and `what-does-a-block-change/`; cvxpy (with its
solver Clarabel) only by the validation in the first of these; pyarrow and statsmodels only in
the second (for its cache of per-replication results, and in its tests). Each folder's README
says what it needs.

With `pip`:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Running the tests

From the root of the repository:

```sh
python -m pytest -q rise-and-retreat-of-sparsity
python -m pytest -q debiasing-a-prediction-at-a-given-point
python -m pytest -q what-does-a-block-change
```

or, from a paper's folder, `make test`. The folders `cross-fitting-as-one-draw/` and
`prediction-intervals-for-cross-fitted-ml/` have no tests.

## License

MIT; see [`LICENSE`](LICENSE).
