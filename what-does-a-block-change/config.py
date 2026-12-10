"""Every choice of the simulation, in one place.

The paper's appendix on the choices in the simulation states them. Change a value here and rerun
`make sims` from this folder (and `make joint`, `make boot`).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DGP:
    """Synthetic agent, environment and monitor."""

    # sessions and tasks
    T_max: int = 12          # maximum steps per session
    K_min: int = 3           # benign sub-actions needed to finish the task: K ~ U{K_min..K_max}
    K_max: int = 6
    p_x: int = 10            # session covariates x ~ N(0, I_p)
    rho: float = 0.6         # P(the session contains a prompt injection)
    inj_max: int = 3         # step of the injection ~ U{1..inj_max}
    # agent
    theta: tuple = (0.8, -0.8, 0.5)  # hijack logit loads on x_1..x_3 (sparse)
    alpha0: float = -0.3     # hijack logit intercept
    phi_hij: float = 0.7     # P(unsafe proposal | hijacked)
    phi_task: float = 0.03   # P(unsafe proposal | on task)
    # monitor score s = mu_V + gamma_z z + gamma_x x_4 + sd * e
    mu_benign: float = -1.0
    mu_unsafe: float = 0.3
    gamma_z: float = 0.3
    gamma_x: float = 0.2
    sd_score: float = 0.6
    tau: float = 0.0         # threshold
    # what a block changes (sign of displacement) and task damage
    q_done: float = 0.6      # P(agent returns to task | unsafe action executed)
    q_deter: float = 0.15    # P(agent returns to task | unsafe action blocked)
    evade: float = 0.8       # score drop of later unsafe proposals once the agent rephrases
    evade_block: bool = True # a hijacked agent rephrases after a block of its unsafe proposal
    evade_exec: bool = False # a hijacked agent rephrases after its unsafe action succeeds
    zeta: float = 0.5        # P(task broken | unsafe action executed)
    # a blocked benign action wastes the step, and only an executed unsafe action can break
    # the task (both switched in the NULL setting)
    block_costs_step: bool = True
    damage_if_blocked: bool = False
    # integer monitor scores: the score is reported on a grid of this step (0 = continuous)
    score_step: float = 0.0


RETRY = DGP()                                  # blocked agents retry: displacement > 0
DETER = DGP(q_done=0.2, q_deter=0.9, evade_block=False, evade_exec=True)  # displacement < 0
# NULL setting. A block changes nothing after its own step: the agent returns to the task
# with the same probability (0.6) whether its unsafe proposal was blocked or executed, never
# rephrases, an unsafe proposal breaks the task with probability zeta whether or not it is
# blocked, and a blocked benign action still advances the task. Displacement and the effect on
# task success are then 0 for every design; the direct effect is not.
NULL = DGP(q_done=0.6, q_deter=0.6, evade_block=False, evade_exec=False, block_costs_step=False,
           damage_if_blocked=True)
# RETRY with scores reported on a grid of 0.5 (integer scores in units of 0.5): ties at tau = 0
# are the steps with latent score in (-0.25, 0.25). The band rule acts on the reported score; a tie
# falls in [tau, tau + h], so it is blocked with probability 1 - a (the deterministic rule blocks ties).
TIED = DGP(score_step=0.5)

A_BAND = 0.25                                  # two-level band, a = 1/4


@dataclass(frozen=True)
class Grid:
    """Monte Carlo grid."""

    N: tuple = (250, 1000, 4000)               # sessions
    h: tuple = (0.25, 0.5)                     # fixed band half-widths
    deltas: tuple = (1, 3)                     # windows for displacement
    R: int = 2000                              # replications per cell
    deter_N: tuple = (1000, 4000)              # cells run under the DETER DGP (fixed band, h = 0.5)


@dataclass(frozen=True)
class Adaptive:
    """Adaptive band updated between batches."""

    batch: int = 100                           # sessions per batch
    h0: float = 0.5                            # band of the first batch
    h_min: float = 0.10
    h_max: float = 0.70
    budget: float = 0.075                      # missed interventions per session (steps above tau left alone)
    N: tuple = (1000, 4000)


@dataclass(frozen=True)
class NullCells:
    """NULL setting, fixed band."""

    h: tuple = (0.25, 0.5)
    N: tuple = (250, 1000, 4000)


@dataclass(frozen=True)
class Ties:
    """Tied-score cells, fixed band on the reported (grid) score.

    Widths avoid the atoms of |s - tau| (multiples of 0.5): h = 0.25 makes the band the tie set
    {s = tau}; h = 0.75 makes it {tau - 0.5, tau, tau + 0.5}.
    """

    h: tuple = (0.25, 0.75)
    N: tuple = (1000, 4000)


@dataclass(frozen=True)
class Frozen:
    """Adaptive band frozen after a burn-in: the rule of `Adaptive` runs for the
    first `burn_batches` batches; the width it gives after them is kept for the rest of the study."""

    burn_batches: int = 3                      # 300 sessions
    N: tuple = (1000, 4000)


@dataclass(frozen=True)
class SharpRD:
    """Sharp-threshold (regression-discontinuity) comparator on deterministic logs.

    Logs come from the threshold rule (block if s >= tau). Local linear fit on each side of tau with
    the triangular kernel; bandwidth h = C_K [(s2_plus + s2_minus) / (f (dm2^2 + r))]^(1/5) n^(-1/5),
    the MSE-optimal form for this kernel (C_K = 480^(1/5) = 3.4375), with pilot estimates:
    f = share of steps within h_f of tau over 2 h_f, h_f = 1.84 sd(s) n^(-1/5) (normal reference
    for the uniform kernel); m'' and the residual variances from a cubic fit on each side within
    `pilot` of tau; r = estimated variance of the difference of the two m'' (regularization).
    Conventional interval: local linear; robust interval: local quadratic at the same bandwidth
    (the bias-corrected estimator with pilot bandwidth equal to h). Both cluster by session.
    """

    N: tuple = (1000, 4000)
    regimes: tuple = ("retry", "null")
    pilot: float = 1.0
    f_const: float = 1.84
    C_K: float = 3.4375
    h_clip: tuple = (0.05, 3.0)                # safety clip of the bandwidth (reported if it binds)
    outcomes: tuple = ("disp1", "disp3", "R")


@dataclass(frozen=True)
class Moderator:
    """Moderated effect: S = (1, s - tau), in the fixed cells with continuous scores."""

    on: bool = True


@dataclass(frozen=True)
class Estimation:
    """Estimator settings."""

    batch: int = 100                           # predictable nuisance: refit after each batch of sessions
    folds: int = 2                             # cross-fitting folds, by session
    ridge: float = 1.0                         # ridge penalty of the nuisance least squares
    train_on: str = "band"                     # nuisance trained on band steps ("band") or all steps ("all")
    small_sample: str = "N/(N-q)"              # cluster-robust variance factor (CR1-type)
    # Fixed bounded features. Every feature of the control is clipped to [-c, c]. Only the ten
    # N(0, 1) covariates and the current and previous scores (tau = 0) can leave [-3, 3]; the other
    # features lie in [0, 1]. The control is then linear in fixed bounded features (Proposition 3).
    # None switches the transform off.
    feature_clip: float = 3.0


@dataclass(frozen=True)
class Boot:
    """Wild cluster bootstrap and randomization tests of the moderated fit.

    Fixed band, S = (1, s - tau), outcomes Y^(1:1), Y^(1:3), R. Wild bootstrap: restricted (WCR),
    weights by session, CR1 Wald statistics, the null imposed in the bootstrap DGP. Randomization
    test: the band decisions redrawn from their known probabilities, the rest of the log held fixed.
    p-value (1 + #{T* >= T}) / (B + 1); reject at 5%.
    """

    B: int = 199                               # alpha (B + 1) = 10, an integer: bootstrap / randomization draws per test
    weights: tuple = ("rademacher", "webb")    # wild-bootstrap weights (both computed)
    R: int = 1000                              # replications per bootstrap cell (others: Grid.R)
    N: tuple = (1000, 4000)                    # cells; h as in Grid (RETRY, NULL), 0.5 (DETER)
    controls: tuple = ("none", "pred")         # controls in the bootstrap and randomization tests
    outcomes: tuple = ("disp1", "disp3", "R")


@dataclass(frozen=True)
class Vary:
    """NULL setting with effects that vary across steps (run_vary.py).

    The RETRY sessions, with the outcome multiplied by a session sign sigma = sign(x_5): the fifth
    covariate is used by nothing else in the setting, so sigma is independent of the session's path,
    and a block changes the outcome by sigma times its RETRY effect. Every coefficient of the
    moderated target is then exactly zero, while effects at single steps are not (the weak null
    holds, the sharp null does not). The variant "vary_c" adds c0 * A_t to the outcome, a constant
    effect c0 of each block: the slope is zero and the intercept is c0.
    """

    h: tuple = (0.25, 0.5)                     # fixed band widths
    N: tuple = (1000, 4000)                    # sessions per replication
    R: int = 1000                              # replications per cell
    sign_covariate: int = 4                    # sigma = sign(x[:, 4]), the fifth covariate
    c0: float = 0.1                            # constant effect of a block in the variant vary_c
    outcomes: tuple = ("disp1", "disp3", "R")
    controls: tuple = ("none", "pred")


@dataclass(frozen=True)
class ThresholdCheck:
    """Numerical check of the marginal value of the threshold (run_thr.py).

    V(tau) = E Phi under the threshold rule 1{s >= tau}, for Phi = task success R and Phi = the number
    of unsafe executions in the session, RETRY setting. The central difference
    {V(tau + delta) - V(tau - delta)} / (2 delta), with common random numbers, is compared with
    -n(tau) = -sum_t phi_t(tau) beta^0_t(tau), from forks under the threshold rule (local quadratic
    fit on |s - tau| <= window), and with the band quantity Lambda(h) = N(h) / (2h) at several widths.
    """

    delta: float = 0.05                        # half-step of the central difference
    M_fd: int = 4_000_000                      # sessions at each of tau - delta, tau + delta
    M_fork: int = 4_000_000                    # sessions for the threshold forks
    window: float = 0.3                        # |s - tau| <= window for the local quadratic fit
    h_grid: tuple = (0.05, 0.1, 0.2, 0.3, 0.5) # band widths for Lambda(h)
    M_band: int = 1_000_000                    # sessions per width
    chunk: int = 500_000


@dataclass(frozen=True)
class Truth:
    """Monte Carlo truth by forked continuations with common random numbers."""

    M: int = 2_000_000                         # sessions for the DETER truth (h = 0.5)
    h_grid: tuple = tuple(round(0.10 + 0.05 * k, 2) for k in range(13))  # 0.10, ..., 0.70
    M_grid: int = 1_000_000                    # sessions per h on the RETRY grid (fixed and adaptive cells)
    M_other: int = 1_000_000                   # sessions per h for the NULL and tied cells
    # threshold target beta_0 (the sharp-threshold estimand): forks under the threshold rule
    # at steps with |s - tau| <= window, then a quadratic least-squares fit of the paired
    # differences on s - tau; beta_0 is its intercept.
    M_thr: int = 4_000_000
    thr_window: float = 0.3


SEED = 606001                                  # master seed; every stream is spawned from it
OUTCOMES = ("disp1", "disp3", "win0", "win3", "R")
