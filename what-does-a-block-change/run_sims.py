"""Simulation: coverage of the windowed WCLS estimator under a fixed, an adaptive and a frozen
band; size in a NULL setting; tied (integer) monitor scores; the moderator s - tau; and a
sharp-threshold (regression-discontinuity) comparator on deterministic logs.

Run from this folder (`make sims`, or single-threaded: python run_sims.py).

Writes, in results/: truth.csv, summary.csv, size_null.csv, numbers.tex (macros quoted in the
paper), table_fixed.tex, table_other.tex, table_more.tex, table_null.tex, table_rd.tex,
table_mod.tex, fig_coverage.pdf and run_log.txt. Per-replication results go to _cache/ (not in the
repository). Every choice is in config.py. Set SIM_R to change the number of replications
(default: config.Grid.R), and SIM_OUT to send all outputs, results included, to another folder.
With --truth-only, only truth.csv is recomputed (`make truth`), with a check that the targets
equal the saved ones.
"""

import io
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dgp as G  # noqa: E402
import estimators as E  # noqa: E402
from config import (A_BAND, DETER, NULL, OUTCOMES, RETRY, SEED, TIED, Adaptive, Estimation,  # noqa: E402
                    Frozen, Grid, Moderator, NullCells, SharpRD, Ties, Truth)

OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
CACHE = os.path.join(OUT or HERE, "_cache")
ESTIMATORS = ("wcls0", "wcls_pred", "wcls_cf", "naive_all", "naive_band")
Z = 1.959963984540054
CHI2_2 = 5.991464547107979  # 0.95 quantile of chi-square(2)
DGPS = {"retry": RETRY, "deter": DETER, "null": NULL, "tied": TIED}
CR2_OUTCOMES = ("disp1", "disp3", "R")  # outcomes reported for the moderated fit


def seed_for(*key):
    return np.random.SeedSequence(entropy=SEED, spawn_key=tuple(int(k) for k in key))


# ----------------------------------------------------------------------------------------- truth
def moment_targets(tr, k):
    """Moderated target (S = (1, x)) and the quadratic-fit intercept with its MC s.e., from moments.

    The MC s.e. of the intercept is the sandwich clustered by session, from the cross-products of
    per-session sums returned by dgp.truth."""
    mx, mxy = tr["mom_x"], tr["mom_xy"][k]
    out = dict(beta_m0=np.nan, beta_m1=np.nan, beta_q0=np.nan, mc_se_q0=np.nan)
    J2 = np.array([[mx[0], mx[1]], [mx[1], mx[2]]])
    if np.linalg.cond(J2) < 1e10:
        out["beta_m0"], out["beta_m1"] = np.linalg.solve(J2, mxy[:2])
    J3 = np.array([[mx[i + j] for j in range(3)] for i in range(3)])
    if np.linalg.cond(J3) < 1e12:
        J3i = np.linalg.inv(J3)
        b = J3i @ mxy
        V = J3i @ cluster_meat(tr["cl_xx"], tr["cl_yx"][k], tr["cl_yy"][k], b) @ J3i
        out["beta_q0"], out["mc_se_q0"] = b[0], np.sqrt(max(V[0, 0], 0.0))
    return out


def cluster_meat(cl_xx, cl_yx, cl_yy, b):
    """sum_c u_c u_c' for the session scores u_c = v_c - G_c b of a least-squares fit on (1, x, ..., x^q),
    with G_c[i, j] = m_c[i + j]; from the cross-products of per-session sums (see dgp.truth)."""
    q = len(b)
    # sum_c v_c (G_c b)' and sum_c (G_c b)(G_c b)'
    vg = np.array([[sum(b[j] * cl_yx[i, l + j] for j in range(q)) for l in range(q)] for i in range(q)])
    gg = np.array([[sum(b[j] * b[jj] * cl_xx[i + j, l + jj] for j in range(q) for jj in range(q))
                    for l in range(q)] for i in range(q)])
    return cl_yy - vg - vg.T + gg


def ratio_se(tr, k):
    """MC s.e. of the mean paired difference over band steps, clustered by session (ratio estimator)."""
    nb = tr["n_band"]
    beta = tr["sum"][k] / nb
    ss, sn, nn = tr["cl_yy"][k][0, 0], tr["cl_yx"][k][0, 0], tr["cl_xx"][0, 0]
    return np.sqrt(max(ss - 2 * beta * sn + beta ** 2 * nn, 0.0)) / nb


def compute_truth(tcfg, log):
    rows = []
    jobs = [("retry", RETRY, h, A_BAND, tcfg.M_grid) for h in tcfg.h_grid]
    jobs += [("deter", DETER, 0.5, A_BAND, tcfg.M)]
    # the seeds follow the job index, so each job keeps its stream whatever jobs follow it
    jobs += [("null", NULL, h, A_BAND, tcfg.M_other) for h in NullCells().h]
    jobs += [("tied", TIED, h, A_BAND, tcfg.M_other) for h in Ties().h]
    jobs += [("retry_thr", RETRY, tcfg.thr_window, 0.0, tcfg.M_thr),
             ("null_thr", NULL, tcfg.thr_window, 0.0, tcfg.M_other)]
    # tie target with the deterministic rule as continuation (a = 0, band = tie set)
    jobs += [("tied_thr", TIED, 0.25, 0.0, tcfg.M_other)]
    for j, (name, dgp, h, a, M) in enumerate(jobs):
        t0 = time.time()
        rng = np.random.default_rng(seed_for(1, j))
        tr = G.truth(rng, M, dgp, h, a, deltas=(1, 3), score_grid=[h])
        nb = tr["n_band"]
        for k in OUTCOMES:
            mean = tr["sum"][k] / nb
            rows.append(dict(regime=name, h=h, a=a, outcome=k, beta=mean, mc_se=ratio_se(tr, k),
                             m_band=nb / tr["n_sess"], unsafe_share=tr["n_unsafe_band"] / nb,
                             G_own=tr["above"][0] / tr["n_sess"], M=M, **moment_targets(tr, k)))
        log.append(f"truth {name} h={h:.2f} a={a:.2f}: M={M}, {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


def truth_lookup(truth, regime, h, outcome, col="beta"):
    r = truth[(truth.regime == regime) & (np.isclose(truth.h, h)) & (truth.outcome == outcome)]
    return float(r[col].iloc[0])


def truth_for_rows(truth, regime, h, d):
    """Truth for each row of a fixed-design frame: beta for marginal estimators, the moderated
    target's coefficients for mod0_* and mod1_*, and 0 for the joint Wald rows."""
    col = {"mod0": "beta_m0", "mod1": "beta_m1"}
    cache = {}
    out = np.empty(len(d))
    for i, (k, e) in enumerate(zip(d.outcome.to_numpy(), d.estimator.to_numpy())):
        key = (k, e[:4])
        if key not in cache:
            cache[key] = 0.0 if e.startswith("modJ") else truth_lookup(truth, regime, h, k, col.get(e[:4], "beta"))
        out[i] = cache[key]
    return out


def interp_truth(truth, outcome):
    """beta*(h) and m(h) on the RETRY grid, for linear interpolation."""
    t = truth[(truth.regime == "retry") & (truth.outcome == outcome)].sort_values("h")
    return t.h.to_numpy(), t.beta.to_numpy(), t.m_band.to_numpy()


def h_limit(truth, budget):
    """Fixed point of the adaptive rule: a * G_h(h) = budget, G_h(h) = steps per session in [tau, tau+h]."""
    t = truth[(truth.regime == "retry") & (truth.outcome == "R")].sort_values("h")
    f = A_BAND * t.G_own.to_numpy() - budget
    k = int(np.flatnonzero(np.diff(np.sign(f)) != 0)[0])
    h0, h1 = t.h.to_numpy()[k], t.h.to_numpy()[k + 1]
    return h0 + (h1 - h0) * (-f[k]) / (f[k + 1] - f[k])


# ------------------------------------------------------------------------------------ estimation
def band_data(out, n_rep, N, ecfg, deltas, Y=None, crossfit=True):
    """Band rows of a chunk of n_rep replications of N sessions, with the outcomes and the two controls.

    Rows are in (replication, session, step) order. The features of the control pass through the fixed
    bounded transform (estimators.bound_features) before both fits. Y: per-step
    outcome arrays (n, T_max) to use instead of the windowed outcomes of config.OUTCOMES (run_vary.py);
    crossfit=False skips the cross-fitted control (then g_cf is None)."""
    keys = OUTCOMES if Y is None else tuple(Y)
    if Y is None:
        Y = G.window_outcomes(out["U"], out["R"], deltas)
    ib, jb = np.nonzero(out["B"])
    rep_b, sess_b = ib // N, ib % N
    Ab, pb = out["A"][ib, jb].astype(float), out["p"][ib, jb]
    Fb = E.bound_features(out["F"][ib, jb].astype(float), ecfg.feature_clip)
    Yb = {k: Y[k][ib, jb] for k in keys}
    if ecfg.train_on == "band":
        it, jt, Ft, Yt = ib, jb, Fb, Yb
    else:
        it, jt = np.nonzero(out["active"])
        Ft = E.bound_features(out["F"][it, jt].astype(float), ecfg.feature_clip)
        Yt = {k: Y[k][it, jt] for k in keys}
    rep_t, sess_t = it // N, it % N
    n_bat = -(-N // ecfg.batch)
    g_pred = E.nuisance_predictable(Ft, Yt, rep_t, sess_t // ecfg.batch, Fb, rep_b,
                                    sess_b // ecfg.batch, n_rep, n_bat, ecfg.ridge)
    g_cf = None
    if crossfit:
        g_cf = E.nuisance_crossfit(Ft, Yt, rep_t, sess_t % ecfg.folds, Fb, rep_b,
                                   sess_b % ecfg.folds, n_rep, ecfg.folds, ecfg.ridge)
    return dict(Y=Y, ib=ib, jb=jb, rep=rep_b, sess=sess_b, A=Ab, p=pb, Y_band=Yb, g_pred=g_pred, g_cf=g_cf)


def estimate_chunk(out, n_rep, N, ecfg, deltas, mod=False, tau=0.0, cr2=False):
    """All estimators for a chunk of n_rep replications of N sessions each (mod: add S = (1, s - tau)).

    cr2: for the moderated fit and the outcomes in CR2_OUTCOMES, add the bias-reduced (CR2) variance
    and the small-sample tests: per coefficient, rows mod0c2_* / mod1c2_* with the
    CR2 standard error and rows mod0nu_* / mod1nu_* with the Satterthwaite degrees of freedom; for
    the joint test, rows modW2_* (CR2 Wald statistic of beta = 0) and modEta_* (degrees of freedom
    eta); rows modC1_* / modC2_* hold the off-diagonal entry of the CR1 / CR2 variance (for joint
    tests at beta*), and modClip_* the number of sessions whose leverage was clipped below 1."""
    bd = band_data(out, n_rep, N, ecfg, deltas)
    Y, rep_b, sess_b, Ab, pb, Yb = bd["Y"], bd["rep"], bd["sess"], bd["A"], bd["p"], bd["Y_band"]
    ib, jb, g_pred, g_cf = bd["ib"], bd["jb"], bd["g_pred"], bd["g_cf"]
    ia, ja = np.nonzero(out["active"])
    rep_a, sess_a, Aa = ia // N, ia % N, out["A"][ia, ja]
    res = {}
    zero = np.zeros_like(pb)
    for k in OUTCOMES:
        res[(k, "wcls0")] = E.wcls(Yb[k], zero, Ab, pb, rep_b, sess_b, n_rep, N)
        res[(k, "wcls_pred")] = E.wcls(Yb[k], g_pred[k], Ab, pb, rep_b, sess_b, n_rep, N)
        res[(k, "wcls_cf")] = E.wcls(Yb[k], g_cf[k], Ab, pb, rep_b, sess_b, n_rep, N)
        res[(k, "naive_all")] = E.naive(Y[k][ia, ja], Aa, rep_a, sess_a, n_rep, N)
        res[(k, "naive_band")] = E.naive(Yb[k], Ab.astype(bool), rep_b, sess_b, n_rep, N)
        if mod:
            xb = out["s"][ib, jb] - tau
            for tag, g in (("none", zero), ("pred", g_pred[k]), ("cf", g_cf[k])):
                b, se, wald, V1 = E.wcls_mod(Yb[k], g, Ab, pb, xb, rep_b, sess_b, n_rep, N, return_cov=True)
                res[(k, f"mod0_{tag}")] = (b[:, 0], se[:, 0])
                res[(k, f"mod1_{tag}")] = (b[:, 1], se[:, 1])
                res[(k, f"modJ_{tag}")] = (wald, np.full(n_rep, np.nan))
                if cr2 and k in CR2_OUTCOMES:
                    r_ = Ab - pb
                    X = np.column_stack([r_, r_ * xb])
                    resid = Yb[k] - g - (X * b[rep_b]).sum(axis=1)
                    V2, eta, nu, clip = E.cr2_cluster(X, resid, rep_b, sess_b, n_rep, N)
                    se2 = np.sqrt(np.stack([V2[:, 0, 0], V2[:, 1, 1]], axis=1))
                    nan = np.full(n_rep, np.nan)
                    for i in range(2):
                        res[(k, f"mod{i}c2_{tag}")] = (b[:, i], se2[:, i])
                        res[(k, f"mod{i}nu_{tag}")] = (nu[:, i], nan)
                    # pseudo-inverse, as for the CR1 statistic (degenerate replications give 0)
                    res[(k, f"modW2_{tag}")] = (np.einsum("ri,rij,rj->r", b, np.linalg.pinv(V2), b), nan)
                    res[(k, f"modEta_{tag}")] = (eta, nan)
                    # off-diagonal entries of the CR1 and CR2 variances (for joint tests at beta*)
                    res[(k, f"modC1_{tag}")] = (V1[:, 0, 1], nan)
                    res[(k, f"modC2_{tag}")] = (V2[:, 0, 1], nan)
                    res[(k, f"modClip_{tag}")] = (clip.astype(float), nan)
    n_band = np.bincount(rep_b, minlength=n_rep)
    return res, n_band


def _frame(res, n_band, rep0, extra=None):
    rows = []
    for (k, est), (b, se) in res.items():
        d = pd.DataFrame(dict(rep=rep0 + np.arange(b.shape[0]), outcome=k, estimator=est,
                              est=b, se=se, n_band=n_band))
        if extra is not None:
            for c, v in extra.items():
                d[c] = v
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def chunk_size(N, R):
    return max(1, min(R, 100_000 // N))


def run_fixed(cell_id, dgp, N, h, R, ecfg, deltas, mod=False, ns=2, cr2=False):
    """Fixed band; ns is the seed namespace (2 for the RETRY/DETER grid, other values for the other cells).
    cr2: add the CR2 variance and small-sample tests of the moderated fit (see estimate_chunk)."""
    ss = seed_for(ns, cell_id)
    rc = chunk_size(N, R)
    frames, rep0 = [], 0
    for ch in ss.spawn(-(-R // rc)):
        n_rep = min(rc, R - rep0)
        rng = np.random.default_rng(ch)
        out = G.simulate(rng, n_rep * N, dgp, h, A_BAND)
        res, nb = estimate_chunk(out, n_rep, N, ecfg, deltas, mod=mod, tau=dgp.tau, cr2=cr2)
        frames.append(_frame(res, nb, rep0))
        rep0 += n_rep
    return pd.concat(frames, ignore_index=True)


def run_adaptive(cell_id, dgp, N, R, acfg, ecfg, deltas, truth, burn=None, ns=3):
    """Band updated between batches of acfg.batch sessions from all earlier sessions' scores.

    With burn = b, the rule runs for the first b batches only; the width it gives after them is
    frozen for the remaining batches.
    """
    ss = seed_for(ns, cell_id)
    rc = chunk_size(N, R)
    w = 0.0025
    nbins = int(round(acfg.h_max / w)) + 1
    n_bat = -(-N // acfg.batch)
    frames, rep0 = [], 0
    hs_all = []
    for ch in ss.spawn(-(-R // rc)):
        n_rep = min(rc, R - rep0)
        rng = np.random.default_rng(ch)
        hist = np.zeros((n_rep, nbins))
        h_cur = np.full(n_rep, acfg.h0)
        parts, hs = [], np.zeros((n_rep, n_bat))
        n_prev = 0
        for b in range(n_bat):
            nb_ = min(acfg.batch, N - b * acfg.batch)
            hs[:, b] = h_cur
            out = G.simulate(rng, n_rep * nb_, dgp, np.repeat(h_cur, nb_), A_BAND)
            parts.append(out)
            # update the rule from all sessions so far: counts of scores in [tau, tau + h]
            d = out["s"] - dgp.tau
            ok = out["active"] & (d >= 0) & (d < nbins * w)
            ii, jj = np.nonzero(ok)
            rep_i = ii // nb_
            k = np.minimum((d[ii, jj] / w).astype(int), nbins - 1)
            hist += np.bincount(rep_i * nbins + k, minlength=n_rep * nbins).reshape(n_rep, nbins)
            n_prev += nb_
            if burn is not None and b >= burn:
                continue  # frozen: keep the width set after the burn-in
            cnt_le = np.concatenate([np.zeros((n_rep, 1)), np.cumsum(hist, axis=1)], axis=1)  # < edge
            edges = np.arange(nbins + 1) * w
            feasible = A_BAND * cnt_le / n_prev <= acfg.budget
            kmax = feasible.shape[1] - 1 - np.argmax(feasible[:, ::-1], axis=1)
            h_cur = np.clip(edges[kmax], acfg.h_min, acfg.h_max)
        # reorder sessions to (rep, session) order
        out = {}
        for key in ("active", "B", "A", "U", "V", "s", "p", "F", "R"):
            arrs = []
            for b, prt in enumerate(parts):
                nb_ = min(acfg.batch, N - b * acfg.batch)
                a = prt[key]
                arrs.append(a.reshape(n_rep, nb_, *a.shape[1:]))
            cat = np.concatenate(arrs, axis=1)
            out[key] = cat.reshape(n_rep * N, *cat.shape[2:])
        res, nbd = estimate_chunk(out, n_rep, N, ecfg, deltas)
        sizes = np.array([min(acfg.batch, N - b * acfg.batch) for b in range(n_bat)])
        extra = {}
        for k in OUTCOMES:
            hg, bg, mg = interp_truth(truth, k)
            bet = np.interp(hs, hg, bg)
            mm = np.interp(hs, hg, mg) * sizes
            extra[f"path_{k}"] = (mm * bet).sum(axis=1) / mm.sum(axis=1)
        if burn is not None:
            for k in OUTCOMES:
                hg, bg, _ = interp_truth(truth, k)
                extra[f"frz_{k}"] = np.interp(hs[:, burn], hg, bg)  # beta*(d_frozen)
        extra["h_final"] = h_cur
        extra["h_mean"] = (hs * sizes).sum(axis=1) / N
        fr = _frame(res, nbd, rep0)
        ex = pd.DataFrame(dict(rep=rep0 + np.arange(n_rep), **extra))
        frames.append(fr.merge(ex, on="rep"))
        hs_all.append(hs)
        rep0 += n_rep
    return pd.concat(frames, ignore_index=True), np.concatenate(hs_all, axis=0)


def run_rd(cell_id, dgp, N, R, rcfg, deltas, ns=7):
    """Sharp-threshold estimator on deterministic logs (the threshold rule blocks s >= tau)."""
    ss = seed_for(ns, cell_id)
    rc = chunk_size(N, R)
    frames, rep0 = [], 0
    for ch in ss.spawn(-(-R // rc)):
        n_rep = min(rc, R - rep0)
        rng = np.random.default_rng(ch)
        out = G.simulate(rng, n_rep * N, dgp, 0.0, 0.0, keep_features=False)
        Y = G.window_outcomes(out["U"], out["R"], deltas)
        ia, ja = np.nonzero(out["active"])
        rep_a, sess_a = ia // N, ia % N
        x = out["s"][ia, ja] - dgp.tau
        for k in rcfg.outcomes:
            y = Y[k][ia, ja]
            h, clipped = E.rd_bandwidth(x, y, rep_a, n_rep, rcfg)
            for est, deg in (("rd_conv", 1), ("rd_rob", 2)):
                b, se = E.rd_fit(x, y, h, rep_a, sess_a, n_rep, N, deg)
                frames.append(pd.DataFrame(dict(rep=rep0 + np.arange(n_rep), outcome=k, estimator=est,
                                                est=b, se=se, n_band=np.nan, h_rd=h, clipped=clipped)))
        rep0 += n_rep
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------------------------- summaries
def summarize(df, target_col="truth"):
    def f(g):
        err = g.est - g[target_col]
        cov = (np.abs(err) <= Z * g.se).mean()
        R = len(g)
        sd = g.est.std(ddof=1)
        return pd.Series(dict(truth=g[target_col].mean(), truth_sd=g[target_col].std(ddof=1),
                              mean_est=g.est.mean(), bias=err.mean(),
                              sd=sd, mean_se=g.se.mean(), se_ratio=g.se.mean() / sd,
                              rmse=np.sqrt((err ** 2).mean()), coverage=cov,
                              cov_mcse=np.sqrt(cov * (1 - cov) / R), R=R,
                              band_steps=g.n_band.mean(),
                              h_rd=g.h_rd.mean() if "h_rd" in g else np.nan,
                              clipped=g.clipped.mean() if "clipped" in g else np.nan))
    keys = [c for c in ("design", "regime", "N", "h", "outcome", "estimator") if c in df.columns]
    return df.groupby(keys, sort=False, dropna=False).apply(f, include_groups=False).reset_index()


def size_table(raw):
    """Rejection rate at 5% of the test of a zero effect, by cell, outcome and estimator.

    Wald (z) tests for single coefficients; the joint test of the moderated fit (modJ_*) uses the
    chi-square(2) critical value."""
    d = raw.copy()
    joint = d.estimator.str.startswith("modJ")
    rej = np.where(joint, d.est > CHI2_2, np.abs(d.est) > Z * d.se)
    d["reject"] = rej.astype(float)
    keys = [c for c in ("design", "regime", "N", "h", "outcome", "estimator") if c in d.columns]
    d["degenerate"] = ((d.est == 0) & (d.se == 0)).astype(float)  # outcome 0 on every band step
    out = d.groupby(keys, sort=False, dropna=False).agg(size=("reject", "mean"), R=("reject", "size"),
                                                         degenerate=("degenerate", "mean")).reset_index()
    return out


def truth_only():
    """Recompute truth.csv alone (seed namespace 1, as in the full run) and check that every column
    other than the Monte Carlo standard errors equals the saved file; writes run_log_truth.txt."""
    t0 = time.time()
    log = [f"Truth only; master seed {SEED}"]
    truth = compute_truth(Truth(), log)
    path = os.path.join(RES, "truth.csv")
    old = pd.read_csv(path, dtype=str, keep_default_na=False)
    new = pd.read_csv(io.StringIO(truth.to_csv(index=False, float_format="%.5f")), dtype=str,
                      keep_default_na=False)
    same = [c for c in old.columns if c not in ("mc_se", "mc_se_q0")]
    assert list(new.columns) == list(old.columns) and new[same].equals(old[same]), "truth changed"
    truth.to_csv(path, index=False, float_format="%.5f")
    log.append("every column other than mc_se and mc_se_q0 equals the saved truth.csv")
    log.append(f"total runtime {time.time() - t0:.1f}s")
    with open(os.path.join(RES, "run_log_truth.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


def main():
    if "--truth-only" in sys.argv:
        truth_only()
        return
    t_start = time.time()
    R = int(os.environ.get("SIM_R", Grid.R))
    gcfg, acfg, ecfg, tcfg = Grid(), Adaptive(), Estimation(), Truth()
    ncfg, tiecfg, fcfg, rcfg, mcfg = NullCells(), Ties(), Frozen(), SharpRD(), Moderator()
    os.makedirs(RES, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    log = [f"Simulation; R = {R}; master seed {SEED}"]

    t0 = time.time()
    truth = compute_truth(tcfg, log)
    truth.to_csv(os.path.join(RES, "truth.csv"), index=False, float_format="%.5f")
    log.append(f"truth total {time.time() - t0:.1f}s")

    # fixed band: RETRY and DETER grid (seed namespace 2), then NULL (4) and tied scores (5)
    raw, cell = [], 0
    for regime, dgp, Ns, hs in (("retry", RETRY, gcfg.N, gcfg.h), ("deter", DETER, gcfg.deter_N, (0.5,))):
        for h in hs:
            for N in Ns:
                t0 = time.time()
                d = run_fixed(cell, dgp, N, h, R, ecfg, gcfg.deltas, mod=mcfg.on)
                d["design"], d["regime"], d["N"], d["h"] = "fixed", regime, N, h
                d["truth"] = truth_for_rows(truth, regime, h, d)
                raw.append(d)
                log.append(f"fixed {regime} N={N} h={h}: {time.time() - t0:.1f}s")
                cell += 1
    for ns, regime, dgp, Ns, hs, mod in ((4, "null", NULL, ncfg.N, ncfg.h, mcfg.on),
                                         (5, "tied", TIED, tiecfg.N, tiecfg.h, False)):
        k = 0
        for h in hs:
            for N in Ns:
                t0 = time.time()
                d = run_fixed(k, dgp, N, h, R, ecfg, gcfg.deltas, mod=mod, ns=ns)
                d["design"], d["regime"], d["N"], d["h"] = "fixed", regime, N, h
                d["truth"] = truth_for_rows(truth, regime, h, d)
                raw.append(d)
                log.append(f"fixed {regime} N={N} h={h}: {time.time() - t0:.1f}s")
                k += 1
    fixed = pd.concat(raw, ignore_index=True)

    h_inf = h_limit(truth, acfg.budget)
    hg = {k: interp_truth(truth, k) for k in OUTCOMES}
    adap, h_paths = [], {}
    for N in acfg.N:
        t0 = time.time()
        d, hs = run_adaptive(cell, RETRY, N, R, acfg, ecfg, gcfg.deltas, truth)
        d["design"], d["regime"], d["N"], d["h"] = "adaptive", "retry", N, np.nan
        d["truth"] = [d.loc[i, f"path_{k}"] for i, k in zip(d.index, d.outcome)]
        d["truth_limit"] = [float(np.interp(h_inf, hg[k][0], hg[k][1])) for k in d.outcome]
        adap.append(d)
        h_paths[N] = hs
        log.append(f"adaptive N={N}: {time.time() - t0:.1f}s; mean final h {d.h_final.mean():.3f}")
        cell += 1
    adaptive = pd.concat(adap, ignore_index=True)

    # adaptive band frozen after a burn-in (seed namespace 6)
    frz, h_frozen = [], {}
    for k, N in enumerate(fcfg.N):
        t0 = time.time()
        d, hs = run_adaptive(k, RETRY, N, R, acfg, ecfg, gcfg.deltas, truth, burn=fcfg.burn_batches, ns=6)
        d["design"], d["regime"], d["N"], d["h"] = "frozen", "retry", N, np.nan
        d["truth"] = [d.loc[i, f"path_{o}"] for i, o in zip(d.index, d.outcome)]
        d["truth_frozen"] = [d.loc[i, f"frz_{o}"] for i, o in zip(d.index, d.outcome)]
        frz.append(d)
        h_frozen[N] = hs[:, fcfg.burn_batches]
        log.append(f"frozen N={N} (burn-in {fcfg.burn_batches} batches): {time.time() - t0:.1f}s; "
                   f"mean frozen h {h_frozen[N].mean():.3f} (SD {h_frozen[N].std(ddof=1):.3f})")
    frozen = pd.concat(frz, ignore_index=True)

    # sharp-threshold comparator on deterministic logs (seed namespace 7)
    rdr, k = [], 0
    for regime in rcfg.regimes:
        for N in rcfg.N:
            t0 = time.time()
            d = run_rd(k, DGPS[regime], N, R, rcfg, gcfg.deltas)
            d["design"], d["regime"], d["N"], d["h"] = "rd", regime, N, np.nan
            d["truth"] = [truth_lookup(truth, f"{regime}_thr", tcfg.thr_window, o, "beta_q0") for o in d.outcome]
            rdr.append(d)
            log.append(f"rd {regime} N={N}: {time.time() - t0:.1f}s; mean bandwidth "
                       f"{d[d.estimator == 'rd_conv'].h_rd.mean():.3f}; clipped {d.clipped.mean():.4f}")
            k += 1
    rd = pd.concat(rdr, ignore_index=True)

    fixed.to_parquet(os.path.join(CACHE, "raw_fixed.parquet"))
    adaptive.to_parquet(os.path.join(CACHE, "raw_adaptive.parquet"))
    frozen.to_parquet(os.path.join(CACHE, "raw_frozen.parquet"))
    rd.to_parquet(os.path.join(CACHE, "raw_rd.parquet"))
    np.savez(os.path.join(CACHE, "h_paths.npz"), **{str(k): v for k, v in h_paths.items()})

    s_fixed = summarize(fixed[~fixed.estimator.str.startswith("modJ")])
    s_adapt = summarize(adaptive)
    s_lim = summarize(adaptive.assign(truth=adaptive.truth_limit))
    s_lim["design"] = "adaptive_limit"
    s_frz = summarize(frozen)
    s_frzb = summarize(frozen.assign(truth=frozen.truth_frozen))
    s_frzb["design"] = "frozen_band"
    s_rd = summarize(rd)
    summary = pd.concat([s_fixed, s_adapt, s_lim, s_frz, s_frzb, s_rd], ignore_index=True)
    summary.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.5f")
    size = pd.concat([size_table(fixed[fixed.regime == "null"]), size_table(rd[rd.regime == "null"])],
                     ignore_index=True)
    size.to_csv(os.path.join(RES, "size_null.csv"), index=False, float_format="%.5f")

    import report  # noqa: E402  (tables, quoted numbers and the figure)
    log.append(f"h_infinity (fixed point of the adaptive rule) = {h_inf:.4f}")
    log.append(f"total runtime {time.time() - t_start:.1f}s")
    cfgs = dict(adaptive=asdict(acfg), estimation=asdict(ecfg), frozen=asdict(fcfg), rd=asdict(rcfg),
                truth=asdict(tcfg), ties=asdict(tiecfg), null=asdict(ncfg))
    report.write_all(summary, size, truth, h_paths, h_frozen, h_inf, R, log, cfgs)
    with open(os.path.join(RES, "run_log.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
