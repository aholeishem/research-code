"""Two checks on the features of the control (Lemma 3, and the clip of the features).

1. Gram matrix. Lemma 3 needs Gamma(d) = E_d sum_t B_t F(H_t) F(H_t)' non-singular, with F the 19
   clipped features. If Gamma(d) were singular, some v != 0 would have v'F(H_t) = 0 on almost every
   band step, and the band-step Gram matrix of every sample from P_d would be singular; so one sample
   whose Gram matrix is non-singular shows that Gamma(d) is. For each fixed design of the simulation,
   and for fixed widths over the range [h_min, h_max] of the adaptive and frozen bands (with the limit
   h_infinity of the adaptive rule), this simulates n sessions and reports the smallest eigenvalue of
   their band-step Gram matrix divided by n (an estimate of the smallest eigenvalue of Gamma(d)) and
   its rank. In the tied cell with h = 0.25 every band step has s = tau = 0, so the current-score
   feature is zero there: the smallest eigenvalue is also given without that feature.
2. Clip. The share of feature values on band steps (the rows the controls are fitted on) that lie
   outside [-c, c]: for the ten N(0, 1) covariates, the current score and the previous score.

Run from this folder: `make gram` (single-threaded: python run_gram.py). SIM_OUT sets the output
folder, as in run_sims.py.

Writes results/gram.csv, numbers_gram.tex and run_log_gram.txt (a few seconds per setting).
"""

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dgp as G  # noqa: E402
import estimators as E  # noqa: E402
from config import A_BAND, DETER, NULL, RETRY, SEED, TIED, Adaptive, Estimation  # noqa: E402

OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
N_SESS = 1_000_000          # sessions per setting
CHUNK = 50_000
H_INF = 0.2706              # fixed point of the adaptive rule (run_log.txt)
COV = slice(1, 11)          # the ten covariates
S_CUR, S_PREV = 17, 18      # current and previous score

acfg, ecfg = Adaptive(), Estimation()
SETTINGS = [  # (label, dgp, h)
    ("RETRY", RETRY, 0.25), ("RETRY", RETRY, 0.5), ("DETER", DETER, 0.5),
    ("NULL", NULL, 0.25), ("NULL", NULL, 0.5), ("tied", TIED, 0.25), ("tied", TIED, 0.75),
] + [("RETRY, adaptive range", RETRY, h)
     for h in (acfg.h_min, 0.2, H_INF, 0.35, 0.5, acfg.h_max)]


def run(k, dgp, h):
    rng = np.random.default_rng(np.random.SeedSequence(entropy=SEED, spawn_key=(15, k)))
    gram = np.zeros((G.N_FEAT, G.N_FEAT))
    n_band = 0
    out_cov = out_cur = out_prev = 0
    for _ in range(N_SESS // CHUNK):
        out = G.simulate(rng, CHUNK, dgp, h, A_BAND)
        ib, jb = np.nonzero(out["B"])
        F = out["F"][ib, jb]
        out_cov += int((np.abs(F[:, COV]) > ecfg.feature_clip).sum())
        out_cur += int((np.abs(F[:, S_CUR]) > ecfg.feature_clip).sum())
        out_prev += int((np.abs(F[:, S_PREV]) > ecfg.feature_clip).sum())
        Fb = E.bound_features(F, ecfg.feature_clip)
        gram += Fb.T @ Fb
        n_band += len(ib)
    gram /= N_SESS
    ev = np.linalg.eigvalsh(gram)
    keep = [i for i in range(G.N_FEAT) if i != S_CUR]
    ev_wo = np.linalg.eigvalsh(gram[np.ix_(keep, keep)])
    return dict(eig_min=ev[0], eig_max=ev[-1], rank=int((ev > 1e-12 * ev[-1]).sum()),
                eig_min_wo_score=ev_wo[0], band_steps=n_band / N_SESS,
                clip_cov=out_cov / (10 * n_band), clip_cur=out_cur / n_band, clip_prev=out_prev / n_band)


def main():
    rows, log = [], [f"Gram matrix and clip check; {N_SESS:,} sessions per setting, a = {A_BAND}, "
                     f"clip {ecfg.feature_clip}; seeds: namespace 15 of SEED = {SEED}"]
    for k, (lab, dgp, h) in enumerate(SETTINGS):
        t0 = time.time()
        r = dict(setting=lab, h=h, **run(k, dgp, h))
        rows.append(r)
        log.append(f"{lab} h={h}: {time.time() - t0:.1f}s; band steps/session {r['band_steps']:.3f}; "
                   f"rank {r['rank']}; smallest eigenvalue {r['eig_min']:.3g} "
                   f"(without the current score {r['eig_min_wo_score']:.3g}); "
                   f"clip binds: covariates {r['clip_cov']:.5f}, current score {r['clip_cur']:.5f}, "
                   f"previous score {r['clip_prev']:.5f}")
    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "gram.csv"), index=False, float_format="%.6g")
    tied = (df.setting == "tied") & (df.h == 0.25)
    other = df[~tied]
    ada = other.setting.str.contains("adaptive")
    allb = df  # clip shares over every setting

    def pct(x, d=2):
        return f"{100 * x:.{d}f}"

    def sci(x):
        m, e = f"{x:.1e}".split("e")
        return rf"{m}\times10^{{{int(e)}}}"

    mac = {
        "SimGramRankTied": str(int(df[tied]["rank"].iloc[0])),
        "SimGramMinEigFixed": sci(other[~ada].eig_min.min()),
        "SimGramMinEigAda": sci(other[ada].eig_min.min()),
        "SimGramMinEigTied": sci(df[tied].eig_min_wo_score.iloc[0]),
        "SimClipCovMin": pct(allb.clip_cov.min()),
        "SimClipCovMax": pct(allb.clip_cov.max()),
        "SimClipPrevMax": pct(allb.clip_prev.max(), 3),
        "SimGramSess": f"{N_SESS:,}".replace(",", "{,}"),
    }
    assert (other["rank"] == G.N_FEAT).all(), "a Gram matrix outside the tied h = 0.25 cell is singular"
    with open(os.path.join(RES, "numbers_gram.tex"), "w") as f:
        f.write("% generated by run_gram.py\n")
        for k, v in mac.items():
            f.write(rf"\newcommand{{\{k}}}{{{v}}}" + "\n")
    log += [f"{k} = {v}" for k, v in mac.items()]
    with open(os.path.join(RES, "run_log_gram.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
