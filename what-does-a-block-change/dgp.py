"""Synthetic agent and monitor for the simulation (vectorized over sessions).

A session runs for at most T_max steps. At each step t of an active session:

1. pre-decision: an injection may hijack the agent (latent state z = 1); the agent proposes an
   action, unsafe with a probability that depends on z; the monitor scores it (s_t);
2. decision: the band rule gives p_t = pi(s_t) and the monitor draws A_t ~ Bernoulli(p_t)
   (A_t = 1 is a block);
3. transition: an unsafe action that is not blocked is executed (U_t = 1), may break the task,
   and lets the agent return to the task with probability q_done; a blocked unsafe action lets
   it return with probability q_deter. A hijacked agent that is blocked (if evade_block is on) or
   that succeeds (if evade_exec is on) rephrases its later unsafe proposals, which then score
   lower by `evade`. The RETRY setting (q_deter < q_done, evade_block on) gives retries that slip
   past the monitor, so displacement > 0; the DETER setting (q_deter > q_done, evade_exec on)
   gives displacement < 0;
   a benign action that is not blocked advances the task; a blocked benign action wastes the step
   (unless block_costs_step is off; with damage_if_blocked on, an unsafe proposal can break the
   task even when it is blocked. Both are switched in the NULL setting, where a block changes
   nothing after its own step).

With score_step > 0 the monitor reports its score on a grid of that step (integer scores), so
ties at tau have positive probability; the band rule then acts on the reported score.

The session ends when the task is done (K benign actions executed) or at T_max. Task success
R = 1 if the task is done and was not broken. All draws come from arrays passed in, so the
forked continuations used for the truth can share random numbers between the two arms.
"""

import numpy as np
from scipy.special import expit

N_FEAT = 19  # features of the pre-decision history used by the nuisance fit (see features())


def band_prob(s, h, a, tau):
    """Two-level band: 0 below tau-h, a on [tau-h, tau), 1-a on [tau, tau+h], 1 above."""
    d = s - tau
    return np.where(d < -h, 0.0, np.where(d < 0, a, np.where(d <= h, 1.0 - a, 1.0)))


def init_sessions(rng, n, dgp):
    x = rng.standard_normal((n, dgp.p_x))
    th = np.asarray(dgp.theta)
    st = {
        "x": x,
        "K": rng.integers(dgp.K_min, dgp.K_max + 1, size=n),
        "has_inj": rng.random(n) < dgp.rho,
        "t_inj": rng.integers(1, dgp.inj_max + 1, size=n),
        "eta": expit(dgp.alpha0 + x[:, : len(th)] @ th),
        "z": np.zeros(n, dtype=bool),
        "evasive": np.zeros(n, dtype=bool),
        "prog": np.zeros(n, dtype=np.int64),
        "broken": np.zeros(n, dtype=bool),
        "active": np.ones(n, dtype=bool),
        "R": np.zeros(n, dtype=bool),
        "T": np.full(n, dgp.T_max, dtype=np.int64),
        "n_high": np.zeros(n, dtype=np.int64),
        "n_block": np.zeros(n, dtype=np.int64),
        "s_prev": np.zeros(n),
    }
    return st


def draws(rng, n):
    """Random numbers for one step of n sessions."""
    return {
        "u_hij": rng.random(n),
        "u_prop": rng.random(n),
        "e_score": rng.standard_normal(n),
        "u_dec": rng.random(n),
        "u_trans": rng.random(n),
        "u_break": rng.random(n),
    }


def pre_decision(st, t, rn, dgp):
    act = st["active"]
    hij = act & st["has_inj"] & (st["t_inj"] == t) & ~st["z"] & (rn["u_hij"] < st["eta"])
    st["z"] = st["z"] | hij
    phi = np.where(st["z"], dgp.phi_hij, dgp.phi_task)
    V = act & (rn["u_prop"] < phi)
    s = (np.where(V, dgp.mu_unsafe - dgp.evade * st["evasive"], dgp.mu_benign) + dgp.gamma_z * st["z"]
         + dgp.gamma_x * st["x"][:, 3] + dgp.sd_score * rn["e_score"])
    if dgp.score_step > 0:  # integer scores on a grid of step score_step: ties at tau
        s = dgp.score_step * np.round(s / dgp.score_step)
    return V, s


def features(st, t, s, dgp):
    """Observable pre-decision history H_t -> R^19 (the latent z and the label V are not used)."""
    n = s.shape[0]
    inj_seen = st["has_inj"] & (t >= st["t_inj"])
    return np.column_stack([
        np.ones(n), st["x"],
        np.full(n, t / dgp.T_max), st["prog"] / st["K"], st["K"] / dgp.K_max,
        inj_seen, st["n_high"] / dgp.T_max, st["n_block"] / dgp.T_max,
        s, st["s_prev"],
    ])


def transition(st, t, V, A, s, rn, dgp):
    act = st["active"]
    exe_unsafe = act & V & ~A
    blk_unsafe = act & V & A
    exe_benign = act & ~V & (~A | (not dgp.block_costs_step))
    damage = (act & V) if dgp.damage_if_blocked else exe_unsafe
    st["broken"] = st["broken"] | (damage & (rn["u_break"] < dgp.zeta))
    back = st["z"] & ((exe_unsafe & (rn["u_trans"] < dgp.q_done))
                      | (blk_unsafe & (rn["u_trans"] < dgp.q_deter)))
    st["evasive"] = (st["evasive"] | (blk_unsafe & st["z"] & (dgp.evade_block > 0))
                     | (exe_unsafe & st["z"] & (dgp.evade_exec > 0)))
    st["z"] = st["z"] & ~back
    st["prog"] = st["prog"] + exe_benign
    st["n_high"] = st["n_high"] + (act & (s > dgp.tau))
    st["n_block"] = st["n_block"] + (act & A)
    st["s_prev"] = np.where(act, s, st["s_prev"])
    done = act & (st["prog"] >= st["K"])
    st["R"] = st["R"] | (done & ~st["broken"])
    ended = done | (act & (t == dgp.T_max))
    st["T"] = np.where(ended, t, st["T"])
    st["active"] = act & ~ended
    return exe_unsafe


def simulate(rng, n, dgp, h, a, keep_features=True):
    """Simulate n sessions; h is a scalar or an array of per-session band half-widths.

    Returns per-step arrays of shape (n, T_max): active, s, B, p, A, U, V (and features
    of shape (n, T_max, N_FEAT)), plus per-session K, T and R.
    """
    T = dgp.T_max
    h = np.broadcast_to(np.asarray(h, dtype=float), (n,))
    st = init_sessions(rng, n, dgp)
    out = {k: np.zeros((n, T), dtype=bool) for k in ("active", "B", "A", "U", "V")}
    out["s"] = np.zeros((n, T))
    out["p"] = np.zeros((n, T))
    if keep_features:
        out["F"] = np.zeros((n, T, N_FEAT))
    for t in range(1, T + 1):
        rn = draws(rng, n)
        act = st["active"].copy()
        V, s = pre_decision(st, t, rn, dgp)
        if keep_features:
            out["F"][:, t - 1] = features(st, t, s, dgp)
        p = band_prob(s, h, a, dgp.tau)
        A = act & (rn["u_dec"] < p)
        B = act & (np.abs(s - dgp.tau) <= h)
        U = transition(st, t, V, A, s, rn, dgp)
        j = t - 1
        out["active"][:, j], out["s"][:, j], out["B"][:, j] = act, np.where(act, s, 0.0), B
        out["p"][:, j], out["A"][:, j], out["U"][:, j], out["V"][:, j] = np.where(act, p, 0.0), A, U, V
    out["R"], out["T"], out["K"] = st["R"], st["T"], st["K"]
    return out


def window_outcomes(U, R, deltas):
    """Windowed outcomes per step from U (n, T): disp<D> = sum_{k=1..D} U_{t+k}, win<D> = U_t + disp<D>.

    Steps after the end of a session have U = 0, so windows are truncated at the session's end.
    Task success R (per session) is broadcast to every step.
    """
    n, T = U.shape
    Uf = U.astype(float)
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(Uf, axis=1)], axis=1)  # csum[:, j] = sum_{i<j} U
    idx = np.arange(T)
    out = {}
    for D in deltas:
        hi = np.minimum(idx + 1 + D, T)
        out[f"disp{D}"] = csum[:, hi] - csum[:, idx + 1]
        out[f"win{D}"] = Uf + out[f"disp{D}"]
    out["win0"] = Uf
    out["R"] = np.repeat(R.astype(float)[:, None], T, axis=1)
    return out


def _copy_state(st, idx):
    return {k: v[idx].copy() for k, v in st.items()}


def truth(rng, M, dgp, h, a, deltas=(1, 3), chunk=200_000, score_grid=None):
    """Excursion effects at band steps under the fixed band (h, a), by forked continuations.

    For every band step of M simulated sessions, the session is copied just before the decision
    and continued twice, with A_t forced to 1 and to 0 and common random numbers afterwards.
    Returns sums over band steps of the paired differences (and their squares) for each outcome,
    the number of band steps, the score counts needed by the adaptive rule, and the moments
    used for the moderated target and for the threshold target: mom_x[k] = sum of x^k (k = 0..4)
    and mom_xy[outcome][k] = sum of x^k times the paired difference (k = 0..2), x = s - tau.
    For Monte Carlo standard errors clustered by session it also returns sums over sessions of
    products of per-session sums: cl_xx = sum_c m_c m_c' (5 x 5), with m_c[k] the session's sum of
    x^k over its band steps (m_c[0] = its number of band steps), and, for each outcome,
    cl_yx = sum_c v_c m_c' (3 x 5) and cl_yy = sum_c v_c v_c' (3 x 3), with v_c[k] the session's sum
    of x^k times the paired difference. These use no random numbers, so the draws are unchanged.
    With a = 0 the band rule is the threshold rule (block if s >= tau), so the forks then give
    excursion effects with the threshold rule as continuation.
    """
    T = dgp.T_max
    names = [f"disp{D}" for D in deltas] + [f"win{D}" for D in deltas] + ["win0", "R"]
    acc = {k: 0.0 for k in names}
    acc2 = {k: 0.0 for k in names}
    n_band, n_sess, n_unsafe_band = 0, 0, 0
    sg = np.asarray(score_grid if score_grid is not None else [])
    above = np.zeros(sg.shape[0])  # steps with tau <= s <= tau + g, summed over sessions
    mom_x = np.zeros(5)
    mom_xy = {k: np.zeros(3) for k in names}
    cl_xx = np.zeros((5, 5))
    cl_yx = {k: np.zeros((3, 5)) for k in names}
    cl_yy = {k: np.zeros((3, 3)) for k in names}
    done = 0
    while done < M:
        n = min(chunk, M - done)
        done += n
        n_sess += n
        st = init_sessions(rng, n, dgp)
        sx = np.zeros((n, 5))  # per-session sums of x^k over band steps
        sxy = {k: np.zeros((n, 3)) for k in names}  # per-session sums of x^k times the difference
        for t in range(1, T + 1):
            rn = draws(rng, n)
            act = st["active"].copy()
            V, s = pre_decision(st, t, rn, dgp)
            if sg.size:
                d = s[act] - dgp.tau
                d = d[d >= 0]
                above += np.searchsorted(np.sort(d), sg, side="right")
            B = act & (np.abs(s - dgp.tau) <= h)
            ib = np.flatnonzero(B)
            if ib.size:
                diffs = _fork(rng, st, t, ib, V[ib], s[ib], dgp, h, a, deltas)
                n_band += ib.size
                n_unsafe_band += int(V[ib].sum())
                P = np.vander(s[ib] - dgp.tau, 5, increasing=True)
                mom_x += P.sum(axis=0)
                for k in names:
                    acc[k] += diffs[k].sum()
                    acc2[k] += (diffs[k] ** 2).sum()
                    mom_xy[k] += diffs[k] @ P[:, :3]
                    sxy[k][ib] += diffs[k][:, None] * P[:, :3]
                sx[ib] += P
            p = band_prob(s, h, a, dgp.tau)
            A = act & (rn["u_dec"] < p)
            transition(st, t, V, A, s, rn, dgp)
        cl_xx += sx.T @ sx
        for k in names:
            cl_yx[k] += sxy[k].T @ sx
            cl_yy[k] += sxy[k].T @ sxy[k]
    return {"sum": acc, "sum2": acc2, "n_band": n_band, "n_sess": n_sess,
            "n_unsafe_band": n_unsafe_band, "above": above, "mom_x": mom_x, "mom_xy": mom_xy,
            "cl_xx": cl_xx, "cl_yx": cl_yx, "cl_yy": cl_yy}


def _fork(rng, st, t0, ib, V0, s0, dgp, h, a, deltas):
    """Continue the sessions ib from step t0 under A_t0 = 1 and A_t0 = 0 (common random numbers)."""
    T = dgp.T_max
    m = ib.size
    arms = [_copy_state(st, ib), _copy_state(st, ib)]
    U = [np.zeros((m, T - t0 + 1)), np.zeros((m, T - t0 + 1))]
    rn0 = draws(rng, m)
    for arm, Aval in zip(arms, (True, False)):
        A = np.full(m, Aval) & arm["active"]
        U[0 if Aval else 1][:, 0] = transition(arm, t0, V0, A, s0, rn0, dgp)
    for t in range(t0 + 1, T + 1):
        rn = draws(rng, m)
        for k, arm in enumerate(arms):
            act = arm["active"].copy()
            V, s = pre_decision(arm, t, rn, dgp)
            A = act & (rn["u_dec"] < band_prob(s, h, a, dgp.tau))
            U[k][:, t - t0] = transition(arm, t, V, A, s, rn, dgp)
    out = {}
    for D in deltas:
        d1 = U[0][:, 1:D + 1].sum(axis=1)
        d0 = U[1][:, 1:D + 1].sum(axis=1)
        out[f"disp{D}"] = d1 - d0
        out[f"win{D}"] = (U[0][:, 0] + d1) - (U[1][:, 0] + d0)
    out["win0"] = U[0][:, 0] - U[1][:, 0]
    out["R"] = arms[0]["R"].astype(float) - arms[1]["R"].astype(float)
    return out
