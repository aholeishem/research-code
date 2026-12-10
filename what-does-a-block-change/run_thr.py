"""Numerical check of the marginal value of the threshold.

Under the threshold rule 1{s >= tau'} let V(tau') = E Phi for a bounded session utility Phi. The
paper's proposition on the threshold says V'(tau) = -n(tau), n = sum_t phi^0_t beta^0_t, where beta^0_t
is the excursion effect on Phi with the threshold rule as continuation, and that the band design
identifies Lambda(h) = N(h) / (2h) = {M(h) / (2h)} beta*(d_h), which tends to n(tau) as h -> 0;
M(h) is the expected number of band steps per session.

RETRY setting, Phi = task success R and Phi = number of unsafe executions in the session (its
excursion effect at step t is the effect on U_t + ... + U_{T_max}: the window to the end, win11).
Three estimates (config.ThresholdCheck):

1. finite difference: {V(tau + delta) - V(tau - delta)} / (2 delta), with the same random numbers at
   both thresholds (the paths differ only after a score falls in [tau - delta, tau + delta));
2. n(tau) from forks under the threshold rule at steps with |s - tau| <= window: the value at tau of
   the quadratic whose integrals against 1, x, x^2 over the window match the per-session sums of the
   paired differences times 1, x, x^2 (x = s - tau); likewise f(tau) = sum_t phi^0_t(tau);
3. Lambda(h) from forks under the band (h, a) at each width of h_grid.

Monte Carlo standard errors: by session for (1), across independent chunks for (2) and (3).
Writes, in results/: thr.csv, table_thr.tex, numbers_thr.tex and run_log_thr.txt.

Run from this folder: `make thr` (single-threaded: python run_thr.py). SIM_OUT sets the output
folder, as in run_sims.py.

Seeds: namespace 12 (finite differences), 13 (threshold forks), 14 (band forks).
"""

import dataclasses
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dgp as G  # noqa: E402
import run_sims as RS  # noqa: E402
from config import A_BAND, RETRY, ThresholdCheck  # noqa: E402

OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
PHI = (("R", "R"), ("win11", "U"))   # (fork outcome, label): task success; unsafe executions in the session
DELTAS = (11,)                         # window to the end of the session (T_max = 12)


def local_quad_at_zero(mom, w):
    """c_0 of the quadratic c_0 + c_1 x + c_2 x^2 with int_{-w}^{w} x^j (c_0 + c_1 x + c_2 x^2) dx = mom[j], j = 0, 1, 2."""
    M = np.array([[2 * w ** (j + k + 1) / (j + k + 1) if (j + k) % 2 == 0 else 0.0 for k in range(3)]
                  for j in range(3)])
    return float(np.linalg.solve(M, np.asarray(mom[:3], dtype=float))[0])


def finite_difference(tc, dgp):
    """Per-session paired differences Phi(tau + delta) - Phi(tau - delta), common random numbers."""
    up = dataclasses.replace(dgp, tau=dgp.tau + tc.delta)
    dn = dataclasses.replace(dgp, tau=dgp.tau - tc.delta)
    n_ch = -(-tc.M_fd // tc.chunk)
    s1 = {lab: 0.0 for _, lab in PHI}
    s2 = {lab: 0.0 for _, lab in PHI}
    lev = {lab: 0.0 for _, lab in PHI}
    n_tot = 0
    for i, ch in enumerate(RS.seed_for(12, 0).spawn(n_ch)):
        n = min(tc.chunk, tc.M_fd - i * tc.chunk)
        o_up = G.simulate(np.random.default_rng(ch), n, up, 1.0, 0.0, keep_features=False)
        o_dn = G.simulate(np.random.default_rng(ch), n, dn, 1.0, 0.0, keep_features=False)
        for lab, f_up, f_dn in (("R", o_up["R"].astype(float), o_dn["R"].astype(float)),
                                ("U", o_up["U"].sum(axis=1).astype(float), o_dn["U"].sum(axis=1).astype(float))):
            d = f_up - f_dn
            s1[lab] += d.sum()
            s2[lab] += (d * d).sum()
            lev[lab] += 0.5 * (f_up.sum() + f_dn.sum())
        n_tot += n
    out = {}
    for lab in s1:
        m = s1[lab] / n_tot
        se = np.sqrt(max(s2[lab] / n_tot - m * m, 0.0) / n_tot)
        out[lab] = dict(V=lev[lab] / n_tot, fd=m / (2 * tc.delta), fd_se=se / (2 * tc.delta))
    return out


def threshold_forks(tc, dgp):
    """n(tau) for each Phi and f(tau), from forks under the threshold rule, by chunk."""
    n_ch = -(-tc.M_fork // tc.chunk)
    vals = {lab: [] for _, lab in PHI}
    fs, betas = [], {lab: [] for _, lab in PHI}
    for i, ch in enumerate(RS.seed_for(13, 0).spawn(n_ch)):
        M = min(tc.chunk, tc.M_fork - i * tc.chunk)
        tr = G.truth(np.random.default_rng(ch), M, dgp, tc.window, 0.0, deltas=DELTAS, chunk=tc.chunk)
        f = local_quad_at_zero(tr["mom_x"] / tr["n_sess"], tc.window)
        fs.append(f)
        for k, lab in PHI:
            n0 = local_quad_at_zero(tr["mom_xy"][k] / tr["n_sess"], tc.window)
            vals[lab].append(n0)
            betas[lab].append(n0 / f)
    out = {"f": (np.mean(fs), np.std(fs, ddof=1) / np.sqrt(n_ch))}
    for lab in vals:
        out[lab] = (np.mean(vals[lab]), np.std(vals[lab], ddof=1) / np.sqrt(n_ch))
        out[f"beta_{lab}"] = (np.mean(betas[lab]), np.std(betas[lab], ddof=1) / np.sqrt(n_ch))
    return out


def band_lambda(tc, dgp):
    """Lambda(h) = (sum over band steps of the paired differences, per session) / (2h), by chunk."""
    rows = []
    n_ch = 8
    for j, h in enumerate(tc.h_grid):
        vals = {lab: [] for _, lab in PHI}
        beta = {lab: [] for _, lab in PHI}
        mb = []
        per = tc.M_band // n_ch
        for ch in RS.seed_for(14, j).spawn(n_ch):
            tr = G.truth(np.random.default_rng(ch), per, dgp, h, A_BAND, deltas=DELTAS, chunk=per)
            mb.append(tr["n_band"] / tr["n_sess"])
            for k, lab in PHI:
                vals[lab].append(tr["sum"][k] / tr["n_sess"] / (2 * h))
                beta[lab].append(tr["sum"][k] / tr["n_band"])
        for k, lab in PHI:
            rows.append(dict(h=h, phi=lab, Lambda=np.mean(vals[lab]), Lambda_se=np.std(vals[lab], ddof=1) / np.sqrt(n_ch),
                             beta_star=np.mean(beta[lab]), m_band=np.mean(mb), M=per * n_ch))
    return pd.DataFrame(rows)


def _f(x, d=3):
    """Fixed-point text with a typographic minus that works in text and in math mode."""
    t = f"{x:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace("-", r"\ensuremath{-}")


def table_thr(fd, fk, lam, tc):
    labs = {"R": r"task success $R$", "U": r"unsafe executions $\sum_tU_t$"}
    hs = list(tc.h_grid)
    lines = [r"\begin{tabular}{@{}l rr " + "r" * len(hs) + r"@{}}", r"\toprule",
             r" & & & \multicolumn{" + str(len(hs)) + r"}{c}{$-\Lambda(h)$, band design} \\",
             r"\cmidrule(lr){4-" + str(3 + len(hs)) + "}",
             r"$\Phi$ & $\mathcal V'(\tau)$, f.d. & $-n(\tau)$, forks & " + " & ".join(f"$h={h:.2f}$" for h in hs) + r" \\",
             r"\midrule"]
    for lab in ("R", "U"):
        L = lam[lam.phi == lab].set_index("h")
        lines.append(f"{labs[lab]} & {_f(fd[lab]['fd'])} & {_f(-fk[lab][0])} & "
                     + " & ".join(_f(-L.loc[h, 'Lambda']) for h in hs) + r" \\")
        lines.append(f"\\quad MC s.e. & {_f(fd[lab]['fd_se'], 4)} & {_f(fk[lab][1], 4)} & "
                     + " & ".join(_f(L.loc[h, 'Lambda_se'], 4) for h in hs) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def numbers_thr(fd, fk, lam, tc, runtime):
    m = {}
    m["SimThrDelta"] = f"{tc.delta:g}"
    m["SimThrMfd"] = r"4\times10^6" if tc.M_fd == 4_000_000 else f"{tc.M_fd:,}".replace(",", "{,}")
    m["SimThrWindow"] = f"{tc.window:g}"
    m["SimThrF"] = _f(fk["f"][0])
    m["SimThrFSE"] = _f(fk["f"][1], 4)
    for lab, t in (("R", "R"), ("U", "U")):
        m[f"SimThrFD{t}"] = _f(fd[lab]["fd"])
        m[f"SimThrFDSE{t}"] = _f(fd[lab]["fd_se"], 4)
        m[f"SimThrN{t}"] = _f(-fk[lab][0])
        m[f"SimThrNSE{t}"] = _f(fk[lab][1], 4)
        m[f"SimThrBeta{t}"] = _f(fk[f"beta_{lab}"][0])
        m[f"SimThrV{t}"] = _f(fd[lab]["V"])
        L = lam[lam.phi == lab].set_index("h")
        for h in tc.h_grid:
            tag = {0.05: "A", 0.1: "B", 0.2: "C", 0.3: "D", 0.5: "E"}[h]
            m[f"SimThrLam{t}{tag}"] = _f(-L.loc[h, "Lambda"])
        z = (fd[lab]["fd"] + fk[lab][0]) / np.hypot(fd[lab]["fd_se"], fk[lab][1])
        m[f"SimThrZ{t}"] = _f(z, 1)
    m["SimThrRuntimeMin"] = f"{runtime / 60:.1f}"
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


def main():
    tc = ThresholdCheck()
    os.makedirs(RES, exist_ok=True)
    t_start = time.time()
    log = [f"Threshold check: RETRY, tau = {RETRY.tau}, delta = {tc.delta}, M_fd = {tc.M_fd}, "
           f"M_fork = {tc.M_fork}, window = {tc.window}, widths {tc.h_grid}, M_band = {tc.M_band}; "
           "seeds namespaces 12-14"]
    t0 = time.time()
    fd = finite_difference(tc, RETRY)
    log.append(f"finite differences: {time.time() - t0:.1f}s")
    t0 = time.time()
    fk = threshold_forks(tc, RETRY)
    log.append(f"threshold forks: {time.time() - t0:.1f}s")
    t0 = time.time()
    lam = band_lambda(tc, RETRY)
    log.append(f"band forks: {time.time() - t0:.1f}s")
    runtime = time.time() - t_start
    log.append(f"total runtime {runtime:.1f}s")
    for lab in ("R", "U"):
        log.append(f"{lab}: V(tau) = {fd[lab]['V']:.4f}; finite difference {fd[lab]['fd']:.4f} "
                   f"(s.e. {fd[lab]['fd_se']:.4f}); -n(tau) = {-fk[lab][0]:.4f} (s.e. {fk[lab][1]:.4f}); "
                   f"beta_0 = {fk['beta_' + lab][0]:.4f}")
    log.append(f"f(tau) = {fk['f'][0]:.4f} (s.e. {fk['f'][1]:.4f})")
    rows = [dict(phi=lab, quantity=q, value=v, se=s) for lab in ("R", "U")
            for q, v, s in (("V", fd[lab]["V"], np.nan), ("finite_difference", fd[lab]["fd"], fd[lab]["fd_se"]),
                            ("minus_n_tau", -fk[lab][0], fk[lab][1]), ("beta_0", fk["beta_" + lab][0], fk["beta_" + lab][1]))]
    rows.append(dict(phi="", quantity="f_tau", value=fk["f"][0], se=fk["f"][1]))
    for _, r in lam.iterrows():
        rows.append(dict(phi=r.phi, quantity=f"minus_Lambda_h{r.h:g}", value=-r.Lambda, se=r.Lambda_se))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "thr.csv"), index=False, float_format="%.5f")
    with open(os.path.join(RES, "table_thr.tex"), "w") as fh:
        fh.write(table_thr(fd, fk, lam, tc))
    with open(os.path.join(RES, "numbers_thr.tex"), "w") as fh:
        fh.write("% generated by run_thr.py; do not edit\n" + numbers_thr(fd, fk, lam, tc, runtime))
    with open(os.path.join(RES, "run_log_thr.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
