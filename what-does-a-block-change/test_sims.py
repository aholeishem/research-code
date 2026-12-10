"""Sanity tests for the simulation (a few seconds).

Run from this folder:  make test   (or pytest on this file)

1. The forked truth is exact where the answer is known: for the direct effect (window 0) a block
   changes U_t by -V_t, so the paired differences sum to minus the number of unsafe band steps.
2. In a large sample the WCLS estimator recovers known effects: the direct effect against its
   exact sample value, and displacement over three steps against the forked Monte Carlo truth.
3. The cluster-robust standard error equals statsmodels' CR0 cluster variance (WCLS with S = 1 and
   no control is least squares of Y on A - p over band steps, without intercept), times N/(N-1).
4. Results are reproducible from the seeds.
5. NULL setting: the forked truth of displacement and task success is exactly zero.
6. Tied scores: reported scores lie on the grid, the band at h = 0.25 is the tie set, ties are
   blocked with probability 1 - a, and WCLS recovers the exact direct effect on ties.
7. Moderated WCLS equals least squares of Y - g on (A - p) S with statsmodels' cluster variance.
8. Sharp-threshold estimator: the local fits equal weighted least squares by side, the
   cluster-robust variance equals statsmodels' for the interacted regression, the local
   quadratic equals the bias-corrected local linear fit with pilot bandwidth h, the bandwidth
   constant is 480^(1/5), and the estimator recovers a known jump.
9. CR2 variance and small-sample degrees of freedom: two hand-computed cases (a mean
   with one observation per cluster: s^2/N and N - 1 degrees of freedom; two group means: the
   unequal-variance estimator and eta = 1.5 (n - 1)), and a brute-force computation with explicit
   (I - H_cc)^{-1/2} matrices and the exact variance of the quadratic forms under the working model.
10. Bounded features: the transform clips the ten covariates and the two scores at the
   fixed level, leaves the other features and every value inside the range unchanged, and the
   features passed to the control are bounded.
11. Wild cluster bootstrap: the session-sum formulas give the same bootstrap Wald
   statistics as refitting least squares on explicitly built bootstrap outcomes, for both nulls,
   both weight types and two controls; the restricted fit satisfies the null.
12. Randomization test: the pair-sum formulas give the same Wald statistics as refitting least
   squares with the redrawn decisions; the observed statistic equals the bootstrap's.
13. NULL setting and the sharp null: with the same random numbers and different band decisions,
   the scores, band steps, proposals and task success are identical path by path, while
   displacement is not (a later block removes a later unsafe execution).
14. VARY setting: negating the sign covariate x_5 leaves every path unchanged, so the
   session sign is independent of the path and the moderated target of sigma * Y is exactly zero;
   the outcomes of both variants are sigma * Y and sigma * Y + c0 * A; with a few replications the
   runner returns rejection rates for both tests and both methods.
15. Threshold check: the local quadratic recovers a quadratic exactly; with a = 0 the band
   rule is the threshold rule 1{s >= tau}; at thresholds tau - delta and tau + delta with the same
   random numbers, sessions with no score in [tau - delta, tau + delta) have identical paths.
16. Monte Carlo standard errors of the truth, clustered by session: the cross-products returned by
    dgp.truth are consistent (symmetric; the count cross-product lies between the number of band
    steps and three times it; Cauchy-Schwarz), the clustered error is within a factor of the
    step-level one, and the ratio and sandwich formulas equal a direct computation from synthetic
    per-session sums.
"""

import os
import sys

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgp as G  # noqa: E402
import estimators as E  # noqa: E402
import run_sims as RS  # noqa: E402
from config import A_BAND, NULL, RETRY, TIED, Estimation, SharpRD  # noqa: E402

UNBOUNDED = list(range(1, 11)) + [17, 18]  # columns of dgp.features(): x_1..x_10, s, s_prev


def _band_rows(out, N, deltas=(1, 3)):
    Y = G.window_outcomes(out["U"], out["R"], deltas)
    ib, jb = np.nonzero(out["B"])
    return Y, ib, jb


def test_forked_direct_effect_is_exact():
    rng = np.random.default_rng(1)
    tr = G.truth(rng, 20_000, RETRY, 0.5, A_BAND)
    assert tr["sum"]["win0"] == -tr["n_unsafe_band"]
    assert tr["sum2"]["win0"] == tr["n_unsafe_band"]


def test_wcls_recovers_known_effects():
    N = 40_000
    out = G.simulate(np.random.default_rng(2), N, RETRY, 0.5, A_BAND)
    Y, ib, jb = _band_rows(out, N)
    A, p = out["A"][ib, jb].astype(float), out["p"][ib, jb]
    rep, sess = np.zeros_like(ib), ib
    g0 = np.zeros_like(p)
    # direct effect: tau_t(H) = -V_t exactly, so beta* = -(share of unsafe proposals among band steps)
    b, se = E.wcls(Y["win0"][ib, jb], g0, A, p, rep, sess, 1, N)
    target = -out["V"][ib, jb].mean()
    assert abs(b[0] - target) < 4 * se[0]
    # displacement over three steps against the forked truth (independent stream)
    tr = G.truth(np.random.default_rng(3), 300_000, RETRY, 0.5, A_BAND)
    beta3 = tr["sum"]["disp3"] / tr["n_band"]
    b, se = E.wcls(Y["disp3"][ib, jb], g0, A, p, rep, sess, 1, N)
    assert beta3 > 0.05  # the RETRY setting has positive displacement
    assert abs(b[0] - beta3) < 4 * se[0]


def test_cluster_se_matches_statsmodels():
    N = 400
    out = G.simulate(np.random.default_rng(4), N, RETRY, 0.5, A_BAND)
    Y, ib, jb = _band_rows(out, N)
    A, p = out["A"][ib, jb].astype(float), out["p"][ib, jb]
    y = Y["disp3"][ib, jb]
    b, se = E.wcls(y, np.zeros_like(p), A, p, np.zeros_like(ib), ib, 1, N)
    fit = sm.OLS(y, (A - p)[:, None]).fit(cov_type="cluster",
                                         cov_kwds={"groups": ib, "use_correction": False})
    assert np.isclose(b[0], fit.params[0])
    assert np.isclose(se[0] ** 2 * (N - 1) / N, fit.cov_params()[0, 0])


def test_reproducible():
    a = RS.run_fixed(0, RETRY, 250, 0.5, 6, Estimation(), (1, 3))
    b = RS.run_fixed(0, RETRY, 250, 0.5, 6, Estimation(), (1, 3))
    assert a.equals(b)


def test_null_forked_truth_is_zero():
    tr = G.truth(np.random.default_rng(5), 20_000, NULL, 0.5, A_BAND)
    for k in ("disp1", "disp3", "R"):
        assert tr["sum"][k] == 0.0 and tr["sum2"][k] == 0.0
    assert tr["sum"]["win0"] == -tr["n_unsafe_band"] and tr["n_unsafe_band"] > 0


def test_tied_scores_and_rule():
    N = 30_000
    out = G.simulate(np.random.default_rng(6), N, TIED, 0.25, A_BAND)
    act = out["active"]
    s = out["s"][act]
    assert np.allclose(s / TIED.score_step, np.round(s / TIED.score_step))
    tie = act & (out["s"] == TIED.tau)
    assert tie.sum() > 0.5 * N  # ties have positive probability (about 0.7 per session)
    assert np.array_equal(out["B"], tie)  # band at h = 0.25 is exactly the tie set
    assert np.allclose(out["p"][tie], 1 - A_BAND)
    off = act & ~tie
    assert set(np.unique(out["p"][off])) <= {0.0, 1.0}
    rate = out["A"][tie].mean()
    assert abs(rate - (1 - A_BAND)) < 4 * np.sqrt(A_BAND * (1 - A_BAND) / tie.sum())
    # forked direct effect is exact on ties; WCLS recovers it
    tr = G.truth(np.random.default_rng(7), 20_000, TIED, 0.25, A_BAND)
    assert tr["sum"]["win0"] == -tr["n_unsafe_band"]
    Y, ib, jb = _band_rows(out, N)
    A, p = out["A"][ib, jb].astype(float), out["p"][ib, jb]
    b, se = E.wcls(Y["win0"][ib, jb], np.zeros_like(p), A, p, np.zeros_like(ib), ib, 1, N)
    assert abs(b[0] + out["V"][ib, jb].mean()) < 4 * se[0]


def test_moderated_wcls_matches_statsmodels():
    N = 600
    out = G.simulate(np.random.default_rng(8), N, RETRY, 0.5, A_BAND)
    Y, ib, jb = _band_rows(out, N)
    A, p = out["A"][ib, jb].astype(float), out["p"][ib, jb]
    x = out["s"][ib, jb] - RETRY.tau
    y = Y["disp3"][ib, jb]
    g = 0.1 * x  # any fixed control
    b, se, wald = E.wcls_mod(y, g, A, p, x, np.zeros_like(ib), ib, 1, N)
    Z = np.column_stack([A - p, (A - p) * x])
    fit = sm.OLS(y - g, Z).fit(cov_type="cluster", cov_kwds={"groups": ib, "use_correction": False})
    assert np.allclose(b[0], fit.params)
    V = fit.cov_params() * N / (N - 2)
    assert np.allclose(se[0] ** 2, np.diag(V))
    assert np.isclose(wald[0], b[0] @ np.linalg.solve(V, b[0]))


def _rd_data(rng, n_sess=3000, steps=5, jump=0.3):
    sess = np.repeat(np.arange(n_sess), steps)
    u = np.repeat(rng.standard_normal(n_sess), steps)  # session effect: clustered errors
    x = rng.uniform(-1, 1, size=sess.size)
    y = 0.2 + 0.5 * x + 0.8 * x ** 2 + (x >= 0) * (jump + 0.4 * x) + 0.3 * u + 0.5 * rng.standard_normal(x.size)
    return x, y, sess


def test_rd_estimator():
    assert np.isclose(480 ** 0.2, SharpRD().C_K, atol=5e-5)
    rng = np.random.default_rng(9)
    x, y, sess = _rd_data(rng)
    n_sess = sess.max() + 1
    rep = np.zeros_like(sess)
    h = np.array([0.4])
    for deg in (1, 2):
        est, se = E.rd_fit(x, y, h, rep, sess, 1, n_sess, deg)
        # weighted least squares by side, and the interacted regression with cluster variance
        w = np.clip(1 - np.abs(x) / h[0], 0, None)
        m = w > 0
        D = (x >= 0).astype(float)
        cols = [(1 - D) * x ** j for j in range(deg + 1)] + [D * x ** j for j in range(deg + 1)]
        X = np.column_stack(cols)[m]
        fit = sm.WLS(y[m], X, weights=w[m]).fit(cov_type="cluster",
                                                cov_kwds={"groups": sess[m], "use_correction": False})
        c = np.zeros(X.shape[1])
        c[0], c[deg + 1] = -1.0, 1.0
        assert np.isclose(est[0], c @ fit.params)
        assert np.isclose(se[0] ** 2, c @ fit.cov_params() @ c * n_sess / (n_sess - 1))
    # local quadratic = local linear on y - b2 x^2 (bias correction with pilot bandwidth h)
    q, _ = E.rd_fit(x, y, h, rep, sess, 1, n_sess, 2)
    corr = np.zeros_like(y)
    for side in (x >= 0, x < 0):
        w = np.clip(1 - np.abs(x[side]) / h[0], 0, None)
        coef, _ = E.poly_fit(x[side], y[side], w, np.zeros(side.sum(), dtype=int), 1, 2)
        corr[side] = coef[0, 2] * x[side] ** 2
    l1, _ = E.rd_fit(x, y - corr, h, rep, sess, 1, n_sess, 1)
    assert np.isclose(q[0], l1[0])
    # the bandwidth rule and recovery of the jump
    hb, clipped = E.rd_bandwidth(x, y, rep, 1, SharpRD())
    assert not clipped[0] and 0.05 < hb[0] < 3.0
    est, se = E.rd_fit(x, y, hb, rep, sess, 1, n_sess, 1)
    assert abs(est[0] - 0.3) < 4 * se[0]


def _cr2_brute(X, y, cl):
    """CR2 variance, eta and nu from explicit n x n matrices (working model: e ~ N(0, I))."""
    n, q = X.shape
    M = np.linalg.inv(X.T @ X)
    e = y - X @ (M @ X.T @ y)
    H = X @ M @ X.T
    IH = np.eye(n) - H
    meat, P = np.zeros((q, q)), {}
    for c in np.unique(cl):
        ix = np.flatnonzero(cl == c)
        lam, Q = np.linalg.eigh(np.eye(ix.size) - H[np.ix_(ix, ix)])
        Ac = Q @ np.diag(lam ** -0.5) @ Q.T
        v = X[ix].T @ Ac @ e[ix]
        meat += np.outer(v, v)
        P[c] = M @ X[ix].T @ Ac @ IH[ix, :]  # (M X_c' A_c e_c)_s = P[c][s] @ e
    lm, Qm = np.linalg.eigh(M)
    Mmh = Qm @ np.diag(lm ** -0.5) @ Qm.T
    g = {c: Mmh @ P[c] for c in P}
    tot = 0.0
    for s_ in range(q):
        for t_ in range(q):
            A_ = sum(np.outer(g[c][s_], g[c][t_]) for c in g)
            A_ = 0.5 * (A_ + A_.T)
            tot += 2 * np.trace(A_ @ A_)  # Var(e' A e) for e ~ N(0, I)
    nu = []
    for s_ in range(q):
        A_ = sum(np.outer(P[c][s_], P[c][s_]) for c in P) / M[s_, s_]
        nu.append(1 / np.trace(A_ @ A_))
    return M @ meat @ M, q * (q + 1) / tot, np.array(nu)


def test_cr2_sandwich():
    rng = np.random.default_rng(12)
    # hand case 1: a mean, one observation per cluster: CR2 = s^2 / N, nu = eta = N - 1
    N = 7
    y = rng.standard_normal(N)
    V, eta, nu, clip = E.cr2_cluster(np.ones((N, 1)), y - y.mean(), np.zeros(N, int), np.arange(N), 1, N)
    assert np.isclose(V[0, 0, 0], y.var(ddof=1) / N) and np.isclose(nu[0, 0], N - 1)
    assert np.isclose(eta[0], N - 1) and clip[0] == 0
    # hand case 2: two group means, n observations each, one per cluster: diag(s1^2/n, s2^2/n),
    # Var(W_11) = Var(W_22) = 2/(n-1), Var(W_12) = 0, so eta = 6 / (4/(n-1)) = 1.5 (n - 1)
    n = 6
    X = np.kron(np.eye(2), np.ones((n, 1)))
    y = rng.standard_normal(2 * n)
    b = np.array([y[:n].mean(), y[n:].mean()])
    V, eta, nu, _ = E.cr2_cluster(X, y - X @ b, np.zeros(2 * n, int), np.arange(2 * n), 1, 2 * n)
    assert np.allclose(V[0], np.diag([y[:n].var(ddof=1) / n, y[n:].var(ddof=1) / n]))
    assert np.isclose(eta[0], 1.5 * (n - 1)) and np.allclose(nu[0], n - 1)
    # brute force: unequal clusters (some empty), two regressors, two replications in one call
    Xs, ys, cls, reps = [], [], [], []
    for r in range(2):
        sizes = rng.integers(0, 4, size=9)
        cl = np.repeat(np.arange(9), sizes)
        Xr = np.column_stack([rng.standard_normal(cl.size), 0.3 + 0.5 * rng.standard_normal(cl.size)])
        yr = rng.standard_normal(cl.size) + (cl % 3 == 0)
        Vb, etab, nub = _cr2_brute(Xr, yr, cl)
        br = np.linalg.lstsq(Xr, yr, rcond=None)[0]
        Xs.append(Xr), ys.append(yr - Xr @ br), cls.append(cl), reps.append(np.full(cl.size, r))
        V1, eta1, nu1, _ = E.cr2_cluster(Xr, yr - Xr @ br, np.zeros(cl.size, int), cl, 1, 9)
        assert np.allclose(V1[0], Vb) and np.isclose(eta1[0], etab) and np.allclose(nu1[0], nub)
    V2, eta2, nu2, _ = E.cr2_cluster(np.vstack(Xs), np.concatenate(ys), np.concatenate(reps),
                                     np.concatenate(cls), 2, 9)
    assert np.isclose(eta2[1], eta1[0]) and np.allclose(V2[1], V1[0])


def test_bounded_features():
    N = 3000
    out = G.simulate(np.random.default_rng(13), N, RETRY, 0.5, A_BAND)
    act = out["active"]
    F = out["F"][act]
    c = Estimation().feature_clip
    Fb = E.bound_features(F, c)
    assert np.abs(Fb).max() <= c
    other = [j for j in range(F.shape[1]) if j not in UNBOUNDED]
    assert F[:, other].min() >= 0 and F[:, other].max() <= 1  # bounded already: never clipped
    assert np.array_equal(Fb[:, other], F[:, other])
    inside = np.abs(F) <= c
    assert np.array_equal(Fb[inside], F[inside]) and (~inside).any()  # the clip binds, rarely
    assert (~inside[:, UNBOUNDED]).mean() < 0.01
    assert E.bound_features(F, None) is F
    # the controls of run_sims are fitted on the bounded features: changing only feature values
    # beyond the clip leaves them unchanged
    bd = RS.band_data(out, 1, N, Estimation(), (1, 3))
    out2 = dict(out)
    F2 = out["F"].copy()
    big = np.abs(F2) > c
    F2[big] = 10 * F2[big]
    out2["F"] = F2
    bd2 = RS.band_data(out2, 1, N, Estimation(), (1, 3))
    for k in ("disp1", "R"):
        assert np.allclose(bd["g_pred"][k], bd2["g_pred"][k]) and np.allclose(bd["g_cf"][k], bd2["g_cf"][k])


def _mod_data(seed, N=150):
    out = G.simulate(np.random.default_rng(seed), N, RETRY, 0.5, A_BAND)
    Y, ib, jb = _band_rows(out, N)
    A, p = out["A"][ib, jb].astype(float), out["p"][ib, jb]
    x = out["s"][ib, jb] - RETRY.tau
    e = np.column_stack([Y["disp3"][ib, jb], Y["R"][ib, jb] - 0.3 - 0.1 * x])  # two "controls"
    return A, p, x, e, ib


def _wald_brute(X, e, cl, R_, r0):
    """CR0 Wald statistic of R beta = r0 by explicit least squares and cluster sums."""
    M = np.linalg.inv(X.T @ X)
    b = M @ X.T @ e
    res = e - X @ b
    meat = sum(np.outer(X[cl == c].T @ res[cl == c], X[cl == c].T @ res[cl == c]) for c in np.unique(cl))
    V = M @ meat @ M
    d = R_ @ b - r0
    return float(d @ np.linalg.solve(R_ @ V @ R_.T, d)), b


def test_wild_bootstrap_matches_refits():
    A, p, x, e, cl = _mod_data(14)
    r = A - p
    X = np.column_stack([r, r * x])
    tests = [(0, "joint", np.zeros(2)), (0, "slope", 0.0), (1, "joint", np.array([0.05, 0.02])), (1, "slope", 0.1)]
    B = 7
    W, cnt = E.wild_boot_mod(r, x, e, cl, tests, B, np.random.default_rng(0), weights=("rademacher", "webb"))
    _, Wst = E.wild_boot_mod(r, x, e, cl, tests, B, np.random.default_rng(0), weights=("rademacher", "webb"),
                             return_stats=True)
    rng = np.random.default_rng(0)  # the same draws, in the same order
    starts = E.session_starts(cl)
    Nc = starts.size
    v_all = {"rademacher": np.where(rng.random((B, Nc)) < 0.5, -1.0, 1.0),
             "webb": E.WEBB[rng.integers(0, 6, size=(B, Nc))]}
    sess_idx = np.repeat(np.arange(Nc), np.diff(np.r_[starts, cl.size]))
    for i, (k, kind, r0) in enumerate(tests):
        R_ = np.eye(2) if kind == "joint" else np.array([[0.0, 1.0]])
        r0v = np.atleast_1d(np.asarray(r0, float))
        w_obs, b = _wald_brute(X, e[:, k], cl, R_, r0v)
        assert np.isclose(W[i], w_obs)
        # restricted least squares: beta~ = b - M R'(R M R')^{-1}(R b - r0)
        M = np.linalg.inv(X.T @ X)
        bt = b - M @ R_.T @ np.linalg.solve(R_ @ M @ R_.T, R_ @ b - r0v)
        assert np.allclose(R_ @ bt, r0v)
        ut = e[:, k] - X @ bt
        for wt, v in v_all.items():
            Ws = []
            for bb in range(B):
                estar = X @ bt + ut * v[bb, sess_idx]
                Ws.append(_wald_brute(X, estar, cl, R_, r0v)[0])
            assert np.allclose(Wst[wt][:, i], Ws)
            assert cnt[wt][i] == int((np.array(Ws) >= W[i]).sum())
    G_, m_, M_, beta_ = E.mod_parts(r, x, e, starts)
    assert np.allclose(beta_[0], np.linalg.lstsq(X, e[:, 0], rcond=None)[0])


def test_randomization_stats_match_refits():
    A, p, x, e, cl = _mod_data(15)
    starts = E.session_starts(cl)
    t1, t2 = E._pairs(starts, A.size)
    assert np.all(t1 < t2) and np.all(cl[t1] == cl[t2])
    sizes = np.bincount(cl)
    assert t1.size == (sizes * (sizes - 1) // 2).sum() and (sizes > 2).any()
    f = E.rand_features(x, e, starts)
    rng = np.random.default_rng(1)
    rs = np.vstack([A - p, (rng.random((4, A.size)) < p).astype(float) - p])
    Wj, Ws = E._rand_stats(rs, e.shape[1], f)
    for b in range(rs.shape[0]):
        X = np.column_stack([rs[b], rs[b] * x])
        for k in range(e.shape[1]):
            wj, _ = _wald_brute(X, e[:, k], cl, np.eye(2), np.zeros(2))
            ws, _ = _wald_brute(X, e[:, k], cl, np.array([[0.0, 1.0]]), np.zeros(1))
            assert np.isclose(Wj[b, k], wj) and np.isclose(Ws[b, k], ws)
    # observed statistics agree with the bootstrap's, and the counts with the draws
    obs, cnt = E.rand_mod(A, p, x, e, cl, 9, np.random.default_rng(2), block=4)
    Wb, _ = E.wild_boot_mod(A - p, x, e, cl, [(0, "joint", np.zeros(2)), (1, "slope", 0.0)], 3,
                            np.random.default_rng(3))
    assert np.isclose(obs[0, 0], Wb[0]) and np.isclose(obs[1, 1], Wb[1])
    rng = np.random.default_rng(2)
    draws = np.vstack([(rng.random((nb, A.size)) < p).astype(float) - p for nb in (4, 4, 1)])
    Wj, Ws = E._rand_stats(draws, e.shape[1], f)
    assert np.array_equal(cnt[0], (Wj >= obs[0]).sum(axis=0)) and np.array_equal(cnt[1], (Ws >= obs[1]).sum(axis=0))


def test_null_sharp_null():
    N = 4000
    a = G.simulate(np.random.default_rng(16), N, NULL, 0.5, A_BAND)
    b = G.simulate(np.random.default_rng(16), N, NULL, 0.5, 0.4)  # same band, other decisions
    assert np.array_equal(a["B"], b["B"]) and not np.array_equal(a["A"], b["A"])
    for key in ("active", "s", "V", "R", "T"):
        assert np.array_equal(a[key], b[key]), key
    Ya = G.window_outcomes(a["U"], a["R"], (1, 3))
    Yb = G.window_outcomes(b["U"], b["R"], (1, 3))
    assert np.array_equal(Ya["R"], Yb["R"])
    assert not np.array_equal(Ya["disp1"][a["B"]], Yb["disp1"][b["B"]])


def test_vary_sign_is_independent_of_the_path(monkeypatch):
    import dataclasses

    import run_vary as RV
    from config import Boot, Grid, Vary
    vcfg = Vary()
    assert vcfg.sign_covariate not in (0, 1, 2, 3)  # x_1..x_3 drive hijacking, x_4 the score
    a = G.simulate(np.random.default_rng(17), 3000, RETRY, 0.5, A_BAND)
    orig = G.init_sessions

    def flipped(rng, n, dgp):
        st = orig(rng, n, dgp)
        st["x"][:, vcfg.sign_covariate] *= -1
        return st

    monkeypatch.setattr(G, "init_sessions", flipped)
    b = G.simulate(np.random.default_rng(17), 3000, RETRY, 0.5, A_BAND)
    monkeypatch.setattr(G, "init_sessions", orig)
    for key in ("active", "s", "B", "p", "A", "U", "V", "R", "T", "K"):
        assert np.array_equal(a[key], b[key]), key
    col = 1 + vcfg.sign_covariate
    assert np.array_equal(a["F"][..., col], -b["F"][..., col])
    others = [j for j in range(G.N_FEAT) if j != col]
    assert np.array_equal(a["F"][..., others], b["F"][..., others])
    sig = RV.session_sign(a, vcfg)
    assert set(np.unique(sig)) == {-1.0, 1.0}
    Y = G.window_outcomes(a["U"], a["R"], (1, 3))
    Yv = RV.vary_outcomes(a, (1, 3), vcfg)
    for k in vcfg.outcomes:
        assert np.array_equal(Yv[f"{k}|vary"], sig[:, None] * Y[k])
        assert np.allclose(Yv[f"{k}|vary_c"], sig[:, None] * Y[k] + vcfg.c0 * a["A"])
    rows = RV.run_cell(0, 200, 0.5, dataclasses.replace(vcfg, R=3), dataclasses.replace(Boot(), B=9),
                       Estimation(), Grid())
    assert len(rows) == len(vcfg.outcomes) * 2 * len(vcfg.controls) * 2 * 2
    assert all(0.0 <= r["reject"] <= 1.0 for r in rows)


def test_threshold_check_pieces():
    import dataclasses

    import run_thr as RT
    w = 0.3
    c = (1.3, -0.7, 2.1)
    mom = [sum(ck * 2 * w ** (j + k + 1) / (j + k + 1) for k, ck in enumerate(c) if (j + k) % 2 == 0)
           for j in range(3)]
    assert np.isclose(RT.local_quad_at_zero(mom, w), c[0])
    s = np.linspace(-2, 2, 401)
    assert np.array_equal(G.band_prob(s, 1.0, 0.0, 0.1), (s >= 0.1).astype(float))
    d = 0.05
    up = G.simulate(np.random.default_rng(18), 4000, dataclasses.replace(RETRY, tau=d), 1.0, 0.0, keep_features=False)
    dn = G.simulate(np.random.default_rng(18), 4000, dataclasses.replace(RETRY, tau=-d), 1.0, 0.0, keep_features=False)
    hit = ((up["s"] >= -d) & (up["s"] < d) & up["active"]).any(axis=1)
    same = ~hit
    assert hit.any() and same.any()
    for key in ("s", "A", "U", "R", "T"):
        assert np.array_equal(up[key][same], dn[key][same]), key


def test_truth_mc_se_clustered_by_session():
    rng = np.random.default_rng(19)
    tr = G.truth(rng, 3_000, RETRY, 0.5, A_BAND, chunk=1_000)
    k = "disp3"
    assert np.allclose(tr["cl_xx"], tr["cl_xx"].T)
    assert tr["n_band"] <= tr["cl_xx"][0, 0] <= 3 * tr["n_band"]  # sum of squared counts per session
    assert tr["cl_yx"][k][0, 0] ** 2 <= tr["cl_yy"][k][0, 0] * tr["cl_xx"][0, 0] + 1e-9  # Cauchy-Schwarz
    mean = tr["sum"][k] / tr["n_band"]
    se_steps = np.sqrt((tr["sum2"][k] / tr["n_band"] - mean ** 2) / tr["n_band"])
    assert 0.5 < RS.ratio_se(tr, k) / se_steps < 3
    # direct computation on synthetic per-session sums
    g = np.random.default_rng(20)
    n = 500
    cnt = g.integers(0, 4, n)
    x = [g.normal(size=c) for c in cnt]
    y = [0.3 + 0.5 * xi - 0.2 * xi ** 2 + g.normal(size=xi.size) for xi in x]
    m = np.array([[np.sum(xi ** p) for p in range(5)] for xi in x])
    v = np.array([[np.sum(yi * xi ** p) for p in range(3)] for xi, yi in zip(x, y)])
    trs = {"n_band": int(cnt.sum()), "sum": {"y": v[:, 0].sum()}, "mom_x": m.sum(0), "mom_xy": {"y": v.sum(0)},
           "sum2": {"y": float(sum(np.sum(yi ** 2) for yi in y))},
           "cl_xx": m.T @ m, "cl_yx": {"y": v.T @ m}, "cl_yy": {"y": v.T @ v}}
    beta = v[:, 0].sum() / cnt.sum()
    se = np.sqrt(np.sum((v[:, 0] - beta * cnt) ** 2)) / cnt.sum()
    assert np.isclose(RS.ratio_se(trs, "y"), se)
    J = np.array([[m[:, i + j].sum() for j in range(3)] for i in range(3)])
    b = np.linalg.solve(J, v.sum(0))
    u = np.array([v[c] - np.array([[m[c, i + j] for j in range(3)] for i in range(3)]) @ b for c in range(n)])
    V = np.linalg.inv(J) @ (u.T @ u) @ np.linalg.inv(J)
    mt = RS.moment_targets(trs, "y")
    assert np.isclose(mt["beta_q0"], b[0]) and np.isclose(mt["mc_se_q0"], np.sqrt(V[0, 0]))
