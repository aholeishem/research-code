"""Estimators for the simulation, computed for many replications at once.

Rows are steps. Every function takes integer group ids (replication, session, batch, fold) and
works with bincount / sparse sums, so one call handles a chunk of replications.

- wcls: the windowed WCLS estimator of the marginal excursion effect (moderator S = 1),
  beta = sum B (A-p)(Y-g) / sum B (A-p)^2, with the cluster-robust variance by session.
- nuisance_predictable / nuisance_crossfit: ridge least squares of Y on features of the
  pre-decision history, fitted on earlier batches only, or on the other session folds.
- naive: difference in means of Y between blocked and not-blocked steps (slope of Y on A with
  an intercept), with the cluster-robust variance by session.
- wcls_mod: WCLS with the moderators S = (1, s - tau); cluster-robust variance by session with the
  factor N/(N-2), and the two-degree-of-freedom Wald statistic for beta = 0.
- rd: the sharp-threshold (regression-discontinuity) estimator at tau on deterministic logs:
  local linear (conventional) and local quadratic (robust) fits on each side with the triangular
  kernel, a plug-in MSE-optimal bandwidth, cluster-robust variance by session.
- bound_features: the fixed bounded transform of the control's features.
- wild_boot_mod / rand_mod: for one replication of the moderated fit, the restricted wild cluster
  bootstrap (WCR, weights by session) and the randomization test that redraws the band decisions,
  for the joint test of both coefficients and the test of the slope.
"""

import numpy as np
import scipy.sparse as sp


def _onehot(gid, ng):
    n = gid.shape[0]
    return sp.csr_matrix((np.ones(n), (gid, np.arange(n))), shape=(ng, n))


def grams(F, gid, ng, Ys):
    """Per-group Gram matrices sum F F' (ng, q, q) and moments sum F y (ng, q) for each y in Ys."""
    S = _onehot(gid, ng)
    q = F.shape[1]
    G = np.empty((ng, q, q))
    for j in range(q):
        G[:, :, j] = S @ (F * F[:, [j]])
    mom = {k: S @ (F * y[:, None]) for k, y in Ys.items()}
    return G, mom


def _solve(G, m, ridge):
    q = G.shape[-1]
    return np.linalg.solve(G + ridge * np.eye(q), m[..., None])[..., 0]


def nuisance_predictable(F_tr, y_tr, rep_tr, bat_tr, F_ev, rep_ev, bat_ev, n_rep, n_bat, ridge):
    """Fit on batches strictly before the evaluation row's batch (first batch: g = 0).

    y_tr is a dict outcome -> array; returns a dict outcome -> predictions on the evaluation rows.
    """
    ng = n_rep * n_bat
    G, mom = grams(F_tr, rep_tr * n_bat + bat_tr, ng, y_tr)
    G = G.reshape(n_rep, n_bat, *G.shape[1:])
    Gc = np.cumsum(G, axis=1) - G  # sum over earlier batches
    out = {}
    for k, m in mom.items():
        m = m.reshape(n_rep, n_bat, -1)
        mc = np.cumsum(m, axis=1) - m
        coef = _solve(Gc, mc, ridge)
        coef[:, 0, :] = 0.0
        out[k] = np.einsum("ij,ij->i", F_ev, coef[rep_ev, bat_ev])
    return out


def nuisance_crossfit(F_tr, y_tr, rep_tr, fold_tr, F_ev, rep_ev, fold_ev, n_rep, n_fold, ridge):
    """Fit on the other folds (folds are sets of sessions)."""
    ng = n_rep * n_fold
    G, mom = grams(F_tr, rep_tr * n_fold + fold_tr, ng, y_tr)
    G = G.reshape(n_rep, n_fold, *G.shape[1:])
    Go = G.sum(axis=1, keepdims=True) - G
    out = {}
    for k, m in mom.items():
        m = m.reshape(n_rep, n_fold, -1)
        mo = m.sum(axis=1, keepdims=True) - m
        coef = _solve(Go, mo, ridge)
        out[k] = np.einsum("ij,ij->i", F_ev, coef[rep_ev, fold_ev])
    return out


def wcls(Y, g, A, p, rep, sess, n_rep, n_sess_per_rep):
    """WCLS with S = 1 on band rows. Returns (beta, se, n_band) per replication.

    sess is the session index within the replication (0..N-1); the variance is clustered by session
    and multiplied by N/(N-1).
    """
    N = n_sess_per_rep
    r = A - p
    num = np.bincount(rep, r * (Y - g), minlength=n_rep)
    den = np.bincount(rep, r * r, minlength=n_rep)
    beta = num / den
    psi = np.bincount(rep * N + sess, r * (Y - g - r * beta[rep]), minlength=n_rep * N)
    meat = (psi.reshape(n_rep, N) ** 2).sum(axis=1)
    se = np.sqrt(N / (N - 1) * meat) / den
    return beta, se


def naive(Y, A, rep, sess, n_rep, n_sess_per_rep):
    """Slope of Y on (1, A) by replication, cluster-robust by session, factor N/(N-2)."""
    N = n_sess_per_rep
    Af = A.astype(float)
    n = np.bincount(rep, minlength=n_rep)
    n1 = np.bincount(rep, Af, minlength=n_rep)
    y1 = np.bincount(rep, Af * Y, minlength=n_rep) / n1
    y0 = np.bincount(rep, (1 - Af) * Y, minlength=n_rep) / (n - n1)
    beta = y1 - y0
    abar = n1 / n
    da = Af - abar[rep]
    e = Y - np.where(A, y1[rep], y0[rep])
    psi = np.bincount(rep * N + sess, da * e, minlength=n_rep * N)
    meat = (psi.reshape(n_rep, N) ** 2).sum(axis=1)
    sxx = np.bincount(rep, da * da, minlength=n_rep)
    se = np.sqrt(N / (N - 2) * meat) / sxx
    return beta, se


def wcls_mod(Y, g, A, p, x, rep, sess, n_rep, n_sess_per_rep, return_cov=False):
    """WCLS with S = (1, x) on band rows, x = s - tau.

    Returns beta (n_rep, 2), se (n_rep, 2) and the Wald statistic of beta = 0 (n_rep,), with the
    cluster-robust variance by session times N/(N-2) (and that variance, if return_cov).
    """
    N = n_sess_per_rep
    r = A - p
    S = np.column_stack([np.ones_like(x), x])
    e = Y - g
    J = np.empty((n_rep, 2, 2))
    for i in range(2):
        for j in range(2):
            J[:, i, j] = np.bincount(rep, r * r * S[:, i] * S[:, j], minlength=n_rep)
    bv = np.column_stack([np.bincount(rep, r * e * S[:, i], minlength=n_rep) for i in range(2)])
    Jinv = np.linalg.inv(J)
    beta = np.einsum("rij,rj->ri", Jinv, bv)
    res = e - r * (S * beta[rep]).sum(axis=1)
    cid = rep * N + sess
    psi = np.stack([np.bincount(cid, r * S[:, i] * res, minlength=n_rep * N).reshape(n_rep, N)
                    for i in range(2)], axis=-1)
    meat = np.einsum("rni,rnj->rij", psi, psi)
    V = N / (N - 2) * Jinv @ meat @ Jinv
    se = np.sqrt(np.stack([V[:, 0, 0], V[:, 1, 1]], axis=1))
    # pseudo-inverse: in a replication whose outcome is 0 on every band step (no control), beta = 0
    # and V = 0, and the statistic is 0 (no rejection), as for the z-test with se = 0
    wald = np.einsum("ri,rij,rj->r", beta, np.linalg.pinv(V), beta)
    if return_cov:
        return beta, se, wald, V
    return beta, se, wald


def poly_fit(x, y, w, rid, n_rep, deg):
    """Weighted least squares of y on (1, x, ..., x^deg), one fit per replication id.

    Returns the coefficients (n_rep, deg+1) and the inverse weighted Gram matrices.
    """
    P = np.vander(x, 2 * deg + 1, increasing=True)
    mom = np.stack([np.bincount(rid, w * P[:, k], minlength=n_rep) for k in range(2 * deg + 1)], axis=1)
    M = np.empty((n_rep, deg + 1, deg + 1))
    for i in range(deg + 1):
        for j in range(deg + 1):
            M[:, i, j] = mom[:, i + j]
    t = np.stack([np.bincount(rid, w * P[:, k] * y, minlength=n_rep) for k in range(deg + 1)], axis=1)
    Minv = np.linalg.inv(M)
    return np.einsum("rij,rj->ri", Minv, t), Minv


def rd_bandwidth(x, y, rep, n_rep, cfg):
    """Plug-in MSE-optimal bandwidth of the local linear RD estimator with the triangular kernel.

    h = C_K [(s2+ + s2-) / (f (dm2^2 + r))]^(1/5) n^(-1/5), C_K = 3.4375. Pilots: the density f of
    the score at tau (uniform kernel, normal-reference width 1.84 sd n^(-1/5)); a cubic least-squares
    fit on each side within cfg.pilot of tau, giving m'' = 2 b_2, the residual variance s2 and the
    variance of m''; r = Var(m''+) + Var(m''-). Returns h (clipped to cfg.h_clip) and a flag for
    replications where the clip binds.
    """
    n = np.bincount(rep, minlength=n_rep).astype(float)
    mean = np.bincount(rep, x, minlength=n_rep) / n
    sd = np.sqrt(np.maximum(np.bincount(rep, x * x, minlength=n_rep) - n * mean ** 2, 0.0) / (n - 1))
    hf = cfg.f_const * sd * n ** (-0.2)
    f = np.bincount(rep, (np.abs(x) <= hf[rep]).astype(float), minlength=n_rep) / (2 * hf * n)
    up = x >= 0
    pil = np.abs(x) <= cfg.pilot
    m2, s2, v2 = [], [], []
    for mask in (up & pil, ~up & pil):
        xs, ys, rs = x[mask], y[mask], rep[mask]
        ns = np.bincount(rs, minlength=n_rep)
        coef, Minv = poly_fit(xs, ys, np.ones_like(xs), rs, n_rep, 3)
        fit = (np.vander(xs, 4, increasing=True) * coef[rs]).sum(axis=1)
        sig2 = np.bincount(rs, (ys - fit) ** 2, minlength=n_rep) / (ns - 4)
        m2.append(2 * coef[:, 2])
        s2.append(sig2)
        v2.append(4 * sig2 * Minv[:, 2, 2])
    h_raw = cfg.C_K * ((s2[0] + s2[1]) / (f * ((m2[0] - m2[1]) ** 2 + v2[0] + v2[1]))) ** 0.2 * n ** (-0.2)
    h = np.clip(h_raw, *cfg.h_clip)
    return h, (h != h_raw)


def rd_fit(x, y, h, rep, sess, n_rep, n_sess_per_rep, deg):
    """Local polynomial fit of degree deg on each side of 0 with the triangular kernel and per-replication
    bandwidth h. Returns the jump (upper minus lower intercept) and its cluster-robust standard error
    by session (factor N/(N-1)); steps with x >= 0 are on the upper (blocked) side."""
    N = n_sess_per_rep
    est = np.zeros(n_rep)
    psi = np.zeros(n_rep * N)
    w_all = np.clip(1.0 - np.abs(x) / h[rep], 0.0, None)
    for sign, side in ((1.0, x >= 0), (-1.0, x < 0)):
        mask = side & (w_all > 0)
        xs, ys, ws, rs, ss = x[mask], y[mask], w_all[mask], rep[mask], sess[mask]
        coef, Minv = poly_fit(xs, ys, ws, rs, n_rep, deg)
        P = np.vander(xs, deg + 1, increasing=True)
        ell = ws * (P * Minv[rs, 0, :]).sum(axis=1)  # e_0' M^{-1} x_i w_i
        e = ys - (P * coef[rs]).sum(axis=1)
        est += sign * coef[:, 0]
        psi += sign * np.bincount(rs * N + ss, ell * e, minlength=n_rep * N)
    se = np.sqrt(N / (N - 1) * (psi.reshape(n_rep, N) ** 2).sum(axis=1))
    return est, se


def _sym_fn(Mat, fn):
    """f(Mat) for a stack of symmetric matrices, through the eigendecomposition."""
    lam, Q = np.linalg.eigh(Mat)
    return np.einsum("...ik,...k,...jk->...ij", Q, fn(lam), Q)


def cr2_cluster(X, res, rep, sess, n_rep, n_sess_per_rep, lev_max=1 - 1e-10):
    """Bias-reduced (CR2) cluster-robust variance of least squares of y on X (no weights), with
    clusters = sessions, and the degrees of freedom of the small-sample tests.

    CR2 (bias-reduced linearization, in the form of Pustejovsky and Tipton 2018 with identity working
    model and weights): V = M sum_c X_c' A_c e_c e_c' A_c X_c M, with M = (X'X)^{-1},
    A_c = (I - H_cc)^{-1/2} the symmetric inverse square root and H_cc = X_c M X_c'. Since H_cc has
    rank at most q, everything reduces to q x q matrices per cluster: with B_c = M^{1/2} X_c'X_c M^{1/2}
    (eigenvalues lambda in [0, 1)), M^{1/2} X_c' A_c e_c = (I - B_c)^{-1/2} M^{1/2} X_c' e_c.

    Degrees of freedom under the working model of independent errors with constant variance
    (Pustejovsky and Tipton 2018, eqs. 11 and 13): the standardized CR2 variance W = M^{-1/2} V M^{-1/2} has
    E W = I, and Var(W_st) = sum_{c,d} [(G_cd)_ss (G_cd)_tt + (G_cd)_st (G_cd)_ts] with
    G_cd = 1{c=d} A^_c - Bt_c Bt_d, Bt_c = B_c (I - B_c)^{-1/2}, A^_c = B_c (I - B_c)^{-1}
    (so G_cc = B_c). The joint test (all q coefficients) matches the total variance of W to a
    Wishart: eta = q(q+1) / sum_{s,t} Var(W_st), and (eta - q + 1) / (eta q) * Wald ~ F(q, eta - q + 1)
    (their approximate Hotelling T^2 test); the test of one coefficient s uses t with the
    Satterthwaite degrees of freedom nu_s = 2 / Var(W_ss), W standardized by M_ss (eta for q = 1).

    X: (n, q) rows; res: residuals y - X beta_hat; returns V (n_rep, q, q), eta (n_rep,),
    nu (n_rep, q) and the number of clusters per replication with leverage above lev_max (clipped).
    """
    N = n_sess_per_rep
    q = X.shape[1]
    cid = rep * N + sess
    ncl = n_rep * N
    Gc = np.empty((ncl, q, q))
    for i in range(q):
        for j in range(i, q):
            Gc[:, i, j] = Gc[:, j, i] = np.bincount(cid, X[:, i] * X[:, j], minlength=ncl)
    uc = np.stack([np.bincount(cid, X[:, i] * res, minlength=ncl) for i in range(q)], axis=1)
    J = Gc.reshape(n_rep, N, q, q).sum(axis=1)
    M = np.linalg.inv(J)
    Mh = _sym_fn(M, np.sqrt)
    Mh_c = np.repeat(Mh, N, axis=0)
    Bc = Mh_c @ Gc @ Mh_c
    Bc = 0.5 * (Bc + np.swapaxes(Bc, 1, 2))
    lam, Q = np.linalg.eigh(Bc)
    clipped = (lam > lev_max).any(axis=1).reshape(n_rep, N).sum(axis=1)
    lam = np.clip(lam, 0.0, lev_max)
    adj = 1.0 / np.sqrt(1.0 - lam)

    def stack(f):
        return np.einsum("cik,ck,cjk->cij", Q, f, Q)

    w = np.einsum("cij,cj->ci", stack(adj), np.einsum("cij,cj->ci", Mh_c, uc))
    Sw = np.einsum("ci,cj->cij", w, w).reshape(n_rep, N, q, q).sum(axis=1)
    V = Mh @ Sw @ Mh
    Bt = stack(lam * adj)
    # joint test: sum_{s,t} Var(W_st) = T1 + T2
    vB = Bt.reshape(ncl, q * q)
    Sv = np.einsum("ca,cb->cab", vB, vB).reshape(n_rep, N, q * q, q * q).sum(axis=1)
    T4 = Sv.reshape(n_rep, q, q, q, q)
    per = lambda a: a.reshape(n_rep, N).sum(axis=1)  # noqa: E731
    trBt2 = (lam ** 2 / (1 - lam)).sum(axis=1)
    trBt4 = (lam ** 4 / (1 - lam) ** 2).sum(axis=1)
    trB = lam.sum(axis=1)
    trB2 = (lam ** 2).sum(axis=1)
    T1 = (Sv ** 2).sum(axis=(1, 2)) - per(trBt2 ** 2) + per(trB ** 2)
    T2 = np.einsum("rijkl,rjkli->r", T4, T4) - per(trBt4) + per(trB2)
    eta = q * (q + 1) / (T1 + T2)
    # one coefficient: nu_s = M_ss^2 / sum_{c,d} (m_s' G_cd m_s)^2, m_s = M^{1/2} e_s
    nu = np.empty((n_rep, q))
    Bfull = stack(lam)
    for s in range(q):
        ms = Mh[:, :, s]
        a = np.einsum("cij,cj->ci", Bt, np.repeat(ms, N, axis=0))
        Sa = np.einsum("ci,cj->cij", a, a).reshape(n_rep, N, q, q).sum(axis=1)
        diag_t = per((a * a).sum(axis=1) ** 2)
        gcc = np.einsum("ci,cij,cj->c", np.repeat(ms, N, axis=0), Bfull, np.repeat(ms, N, axis=0))
        tot = (Sa ** 2).sum(axis=(1, 2)) - diag_t + per(gcc ** 2)
        nu[:, s] = M[:, s, s] ** 2 / tot
    return V, eta, nu, clipped


# ------------------------------------------------------------------ bounded features
def bound_features(F, clip):
    """Clip every feature to [-clip, clip] (clip None: unchanged). A fixed transform: the control
    is then linear in features bounded by clip, as Proposition 3 requires."""
    if clip is None:
        return F
    return np.clip(F, -clip, clip)


# ---------------------------------------------- bootstrap and randomization tests
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def session_starts(sess):
    """Start index of each block of equal session ids (rows sorted by session)."""
    return np.flatnonzero(np.r_[True, sess[1:] != sess[:-1]])


def _inv2(a, b, d):
    """Inverse of the symmetric 2 x 2 matrices [[a, b], [b, d]] (entries broadcast)."""
    det = a * d - b * b
    return d / det, -b / det, a / det


def mod_parts(r, x, E, starts):
    """Per-session pieces of the moderated WCLS fit, S = (1, x), for one replication.

    r = A - p, x = s - tau and E (n, K), one column Y - g per outcome and control; rows sorted by
    session, with block starts `starts`. Least squares of each column of E on X = (r, r x).
    Returns G (Nc, 2, 2) = X_c'X_c, m (Nc, K, 2) = X_c'e_c, M = (sum_c G_c)^{-1} and beta (K, 2)."""
    X = np.column_stack([r, r * x])
    G = np.add.reduceat(X[:, :, None] * X[:, None, :], starts, axis=0)
    m = np.add.reduceat(X[:, None, :] * E[:, :, None], starts, axis=0)
    M = np.linalg.inv(G.sum(axis=0))
    beta = m.sum(axis=0) @ M
    return G, m, M, beta


def _wald_obs(G, m, M, beta, tests):
    """Observed CR1 Wald statistics (without the factor N/(N-2), which cancels against the bootstrap's).

    tests: list of (k, kind, r0): column k of E, kind "joint" (H0: beta = r0, r0 of length 2) or
    "slope" (H0: beta_1 = r0)."""
    s = m - np.einsum("cij,kj->cki", G, beta)                  # unrestricted session scores (Nc, K, 2)
    meat = np.einsum("cki,ckj->kij", s, s)
    V = M @ meat @ M                                           # (K, 2, 2)
    W = np.empty(len(tests))
    for i, (k, kind, r0) in enumerate(tests):
        if kind == "joint":
            d = beta[k] - np.asarray(r0, float)
            W[i] = d @ np.linalg.pinv(V[k]) @ d
        else:
            W[i] = (beta[k, 1] - r0) ** 2 / V[k, 1, 1] if V[k, 1, 1] > 0 else 0.0
    return W


def _restricted(G, m, M, beta, tests):
    """Restricted estimates and session scores u_c = X_c'(e_c - X_c beta~) under each null: (Nc, T, 2)."""
    Gs = G.sum(axis=0)
    ms = m.sum(axis=0)
    U = np.empty((G.shape[0], len(tests), 2))
    for i, (k, kind, r0) in enumerate(tests):
        if kind == "joint":
            bt = np.asarray(r0, float)
        else:  # beta_1 = r0: least squares of e - X_1 r0 on X_0
            bt = np.array([(ms[k, 0] - Gs[0, 1] * r0) / Gs[0, 0], r0])
        U[:, i] = m[:, k] - G @ bt
    return U


def wild_boot_mod(r, x, E, sess, tests, B, rng, weights=("rademacher",), return_stats=False):
    """Restricted wild cluster bootstrap (WCR) of the moderated fit for one replication.

    The bootstrap outcome is e* = X beta~ + u~ v_c, with u~ the residuals of the fit restricted by
    the null and v_c one weight per session (Rademacher: +-1; Webb: six points); the bootstrap fit
    is unrestricted, its CR1 Wald statistic tests the same null. Since X is fixed, everything is in
    session sums: beta* - beta~ = M sum_c v_c u_c, and the bootstrap session scores are
    v_c u_c - G_c (beta* - beta~). Returns the observed statistics (T,) and, for each weight type,
    the number of draws with W* >= W (T,) (with return_stats, the statistics W* (B, T) instead).
    p-value: (1 + count) / (B + 1)."""
    starts = session_starts(sess)
    G, m, M, beta = mod_parts(r, x, E, starts)
    W = _wald_obs(G, m, M, beta, tests)
    U = _restricted(G, m, M, beta, tests)                      # (Nc, T, 2)
    Nc, T = U.shape[0], len(tests)
    joint = np.array([t[1] == "joint" for t in tests])
    Gq = np.stack([G[:, 0, 0], G[:, 0, 1], G[:, 1, 1]], axis=1)          # unique entries (00, 01, 11)
    UG = (U[:, :, :, None] * Gq[:, None, None, :]).reshape(Nc, 6 * T)    # u_ci G_c,q
    K4 = np.einsum("cil,cjm->iljm", G, G)                                # sum_c G_il G_jm
    UU = np.stack([U[..., 0] ** 2, U[..., 0] * U[..., 1], U[..., 1] ** 2], axis=-1)  # (Nc, T, 3)
    M00, M01, M11 = M[0, 0], M[0, 1], M[1, 1]
    counts = {}
    for wt in weights:
        if wt == "rademacher":
            v = np.where(rng.random((B, Nc)) < 0.5, -1.0, 1.0)
            T1 = np.broadcast_to(UU.sum(axis=0), (B, T, 3))
        elif wt == "webb":
            v = WEBB[rng.integers(0, 6, size=(B, Nc))]
            T1 = ((v * v) @ UU.reshape(Nc, 3 * T)).reshape(B, T, 3)
        else:
            raise ValueError(wt)
        vu = (v @ U.reshape(Nc, 2 * T)).reshape(B, T, 2)
        d0 = M00 * vu[..., 0] + M01 * vu[..., 1]                          # beta* - beta~
        d1 = M01 * vu[..., 0] + M11 * vu[..., 1]
        P = (v @ UG).reshape(B, T, 2, 3)                                 # sum_c v u_i G_q
        # Q[i, j] = sum_c v u_i (G_c delta)_j
        Q0 = [P[..., i, 0] * d0 + P[..., i, 1] * d1 for i in range(2)]   # j = 0
        Q1 = [P[..., i, 1] * d0 + P[..., i, 2] * d1 for i in range(2)]   # j = 1

        def t3(i, j):  # sum_c (G_c delta)_i (G_c delta)_j
            return K4[i, 0, j, 0] * d0 * d0 + (K4[i, 0, j, 1] + K4[i, 1, j, 0]) * d0 * d1 + K4[i, 1, j, 1] * d1 * d1

        m00 = T1[..., 0] - 2 * Q0[0] + t3(0, 0)
        m01 = T1[..., 1] - Q1[0] - Q0[1] + t3(0, 1)
        m11 = T1[..., 2] - 2 * Q1[1] + t3(1, 1)
        V00 = M00 * M00 * m00 + 2 * M00 * M01 * m01 + M01 * M01 * m11
        V01 = M00 * M01 * m00 + (M00 * M11 + M01 * M01) * m01 + M01 * M11 * m11
        V11 = M01 * M01 * m00 + 2 * M01 * M11 * m01 + M11 * M11 * m11
        a, b_, d = _inv2(V00, V01, V11)
        Wj = a * d0 ** 2 + 2 * b_ * d0 * d1 + d * d1 ** 2
        Ws = d1 ** 2 / V11
        Wstar = np.where(joint[None, :], Wj, Ws)
        counts[wt] = Wstar if return_stats else (Wstar >= W[None, :]).sum(axis=0)
    return W, counts


def _pairs(starts, n):
    """Unordered pairs (t, t'), t < t', of rows in the same session."""
    sizes = np.diff(np.r_[starts, n])
    after = np.repeat(np.r_[starts[1:], n], sizes) - np.arange(n) - 1   # later rows of the session
    t1 = np.repeat(np.arange(n), after)
    offs = np.arange(t1.size) - np.repeat(np.cumsum(after) - after, after)
    return t1, t1 + 1 + offs


def rand_features(x, E, starts):
    """Fixed row and pair features of the randomization statistics (see _rand_stats)."""
    n = x.size
    t1, t2 = _pairs(starts, n)
    xp = [x ** a for a in range(5)]
    # diagonal pairs (t, t): r^2, r^3, r^4 times polynomials in x_t and e_t
    d2 = np.concatenate([E * E, x[:, None] * E * E, (x * x)[:, None] * E * E], axis=1)
    d3 = np.concatenate([xp[i + j][:, None] * E for i in range(2) for j in range(3)], axis=1)
    d4 = np.column_stack([xp[a + b] for a in range(3) for b in range(3)])
    # off-diagonal pairs, each unordered pair standing for (t, t') and (t', t)
    x1, x2, e1, e2 = x[t1], x[t2], E[t1], E[t2]
    ee = e1 * e2
    o2 = np.concatenate([2 * ee, (x1 + x2)[:, None] * ee, 2 * (x1 * x2)[:, None] * ee], axis=1)
    o3a = np.concatenate([(x1 ** i * x2 ** j)[:, None] * e1 for i in range(2) for j in range(3)], axis=1)
    o3b = np.concatenate([(x2 ** i * x1 ** j)[:, None] * e2 for i in range(2) for j in range(3)], axis=1)
    o4 = np.column_stack([x1 ** a * x2 ** b + x2 ** a * x1 ** b for a in range(3) for b in range(3)])
    return dict(t1=t1, t2=t2, d2=d2, d3=d3, d4=d4, o2=o2, o3a=o3a, o3b=o3b, o4=o4,
                S3=np.column_stack([np.ones_like(x), x, x * x]), SE=np.column_stack([E, x[:, None] * E]))


def _rand_stats(rs, K, f):
    """CR1 Wald statistics (joint, slope; without the factor N/(N-2)) of the moderated fit of each of
    the K columns of E, for each row of rs (draws x n rows of A - p); f from rand_features.

    The session meat sum_c psi_c psi_c' is a sum over ordered pairs (t, t') in the same session of
    r_t r_t' x_t^i x_t'^j (e_t - r_t S_t'b)(e_t' - r_t' S_t''b). Expanded, it is A - B - B' + D with
    A = sum r r' x^i x'^j e e', B = sum r r'^2 x^i x'^j e (S''b), D = sum r^2 r'^2 x^i x'^j (S'b)(S''b),
    and each sum is a matrix product of monomials of r with fixed features: on the diagonal (r^2,
    r^3, r^4) and over the unordered off-diagonal pairs."""
    nb = rs.shape[0]
    rs2 = rs * rs
    J = rs2 @ f["S3"]                                                  # (nb, 3)
    bv = (rs @ f["SE"]).reshape(nb, 2, K)                             # (nb, 2, K)
    Ji = _inv2(J[:, 0], J[:, 1], J[:, 2])
    beta0 = Ji[0][:, None] * bv[:, 0] + Ji[1][:, None] * bv[:, 1]    # (nb, K)
    beta1 = Ji[1][:, None] * bv[:, 0] + Ji[2][:, None] * bv[:, 1]
    rs3 = rs2 * rs
    A1 = rs2 @ f["d2"]
    B2 = rs3 @ f["d3"]
    D4 = (rs2 * rs2) @ f["d4"]
    if f["t1"].size:
        r1, r2 = rs[:, f["t1"]], rs[:, f["t2"]]
        m1 = r1 * r2
        A1 += m1 @ f["o2"]
        B2 += (m1 * r2) @ f["o3a"] + (m1 * r1) @ f["o3b"]
        D4 += (m1 * m1) @ f["o4"]
    A1 = A1.reshape(nb, 3, K)                                         # (00, 01, 11)
    B2 = B2.reshape(nb, 2, 3, K)                                      # [i, power of x_t']
    D4 = D4.reshape(nb, 3, 3)                                         # [power of x_t, of x_t']
    b0, b1 = beta0[:, None, :], beta1[:, None, :]
    # B[i, j] = b0 F[i, j] + b1 F[i, j + 1]; the r^2 r' term is its transpose
    Bt = b0[:, :, None, :] * B2[:, :, 0:2, :] + b1[:, :, None, :] * B2[:, :, 1:3, :]   # (nb, 2, 2, K)
    D = np.empty((nb, 2, 2, K))
    for i in range(2):
        for j in range(2):
            D[:, i, j] = (beta0 ** 2 * D4[:, i, j][:, None] + beta0 * beta1 * (D4[:, i + 1, j] + D4[:, i, j + 1])[:, None]
                          + beta1 ** 2 * D4[:, i + 1, j + 1][:, None])
    m00 = A1[:, 0] - 2 * Bt[:, 0, 0] + D[:, 0, 0]
    m01 = A1[:, 1] - Bt[:, 0, 1] - Bt[:, 1, 0] + D[:, 0, 1]
    m11 = A1[:, 2] - 2 * Bt[:, 1, 1] + D[:, 1, 1]
    # joint: beta' V^{-1} beta = b' meat^{-1} b
    ia, ib_, id_ = _inv2(m00, m01, m11)
    b0v, b1v = bv[:, 0], bv[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        Wj = ia * b0v ** 2 + 2 * ib_ * b0v * b1v + id_ * b1v ** 2
        # slope: V_11 = (J^{-1} meat J^{-1})_11
        j10, j11 = Ji[1][:, None], Ji[2][:, None]
        V11 = j10 * j10 * m00 + 2 * j10 * j11 * m01 + j11 * j11 * m11
        Ws = beta1 ** 2 / V11
    return np.nan_to_num(Wj), np.nan_to_num(Ws)


def rand_mod(A, p, x, E, sess, B, rng, block=100):
    """Randomization test of the moderated fit for one replication: the band decisions are redrawn,
    independently, as Bernoulli(p) with their known probabilities, and the rest of the log (scores,
    outcomes, control) is held fixed. Statistics: the CR1 Wald statistics of beta = 0 (joint) and of
    beta_1 = 0 (slope), for every column of E. Returns observed statistics (2, K) and the counts of
    draws with T* >= T (2, K). p-value: (1 + count) / (B + 1)."""
    n, K = A.size, E.shape[1]
    f = rand_features(x, E, session_starts(sess))
    Wj, Ws = _rand_stats((A - p)[None, :], K, f)
    obs = np.stack([Wj[0], Ws[0]])
    cnt = np.zeros((2, K), dtype=np.int64)
    done = 0
    while done < B:
        nb = min(block, B - done)
        rs = (rng.random((nb, n)) < p).astype(float) - p
        Wj, Ws = _rand_stats(rs, K, f)
        cnt[0] += (Wj >= obs[0]).sum(axis=0)
        cnt[1] += (Ws >= obs[1]).sum(axis=0)
        done += nb
    return obs, cnt
