"""Randomization and CR1 tests of the moderated fit when effects vary across steps.

The VARY setting (config.Vary) takes the RETRY sessions and multiplies the outcome by a session sign
sigma_c = sign(x_c5), where x_5 is a covariate that nothing else in the setting uses. A block then
changes the outcome by sigma_c times its RETRY effect: by the same amount, with opposite signs, in the
two halves of the sessions. Because sigma_c is independent of the path, every coefficient of the
moderated target S = (1, s - tau) is exactly zero (the weak null beta = 0 holds), while effects at
single steps are not zero (the sharp null fails). The variant vary_c adds c0 * A_t to the outcome:
the moderated target is then (c0, 0), so the slope null beta_1 = 0 holds with a non-zero intercept.

For each replication, fixed band, S = (1, s - tau), outcomes Y^(1:1), Y^(1:3), R in both variants,
no control and the predictable control: the CR1 Wald statistics of beta = 0 (chi-square(2)) and of
beta_1 = 0 (normal), and the randomization test of the same statistics (band decisions redrawn from
their known probabilities, the rest of the log held fixed; B = Boot.B draws). Writes, in
results/: vary.csv, table_vary.tex, numbers_vary.tex and run_log_vary.txt. With --tables-only,
rewrites the table and the macros from vary.csv.

Run from this folder: `make vary` (single-threaded: python run_vary.py). SIM_OUT sets the output
folder, as in run_sims.py.

Seeds: data from namespace 10 (cell index), randomization draws from namespace 11 (cell, replication).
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
import run_sims as RS  # noqa: E402
from config import A_BAND, RETRY, Boot, Estimation, Grid, Vary  # noqa: E402

OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
Z2 = RS.Z ** 2
CHI2_2 = RS.CHI2_2
VARIANTS = ("vary", "vary_c")
TESTS = ("joint", "slope")


def session_sign(out, vcfg):
    """sigma_c = sign(x_c5); column 0 of the features is the constant, columns 1..10 the covariates."""
    return np.sign(out["F"][:, 0, 1 + vcfg.sign_covariate])


def vary_outcomes(out, deltas, vcfg):
    """Per-step outcomes of both variants: sigma * Y (vary) and sigma * Y + c0 * A (vary_c)."""
    Y = G.window_outcomes(out["U"], out["R"], deltas)
    sig = session_sign(out, vcfg)[:, None]
    A = out["A"].astype(float)
    res = {}
    for k in vcfg.outcomes:
        res[f"{k}|vary"] = sig * Y[k]
        res[f"{k}|vary_c"] = sig * Y[k] + vcfg.c0 * A
    return res


def targets(vcfg):
    """Exact moderated targets (beta_0, beta_1) of the two variants."""
    return {"vary": (0.0, 0.0), "vary_c": (vcfg.c0, 0.0)}


def run_cell(i_cell, N, h, vcfg, bcfg, ecfg, gcfg):
    ss = RS.seed_for(10, i_cell)
    rc = RS.chunk_size(N, vcfg.R)
    cols = [(k, v, tag) for k in vcfg.outcomes for v in VARIANTS for tag in vcfg.controls]
    nc = len(cols)
    rej = {m: np.zeros((vcfg.R, nc, 2), dtype=bool) for m in ("cr1", "rand")}
    est = np.zeros((vcfg.R, nc, 2))
    rep0 = 0
    for ch in ss.spawn(-(-vcfg.R // rc)):
        n_rep = min(rc, vcfg.R - rep0)
        out = G.simulate(np.random.default_rng(ch), n_rep * N, RETRY, h, A_BAND)
        bd = RS.band_data(out, n_rep, N, ecfg, gcfg.deltas, Y=vary_outcomes(out, gcfg.deltas, vcfg),
                          crossfit=False)
        x_all = out["s"][bd["ib"], bd["jb"]] - RETRY.tau
        zero = np.zeros_like(bd["p"])
        for j, (k, v, tag) in enumerate(cols):
            g = zero if tag == "none" else bd["g_pred"][f"{k}|{v}"]
            b, _, _ = E.wcls_mod(bd["Y_band"][f"{k}|{v}"], g, bd["A"], bd["p"], x_all, bd["rep"], bd["sess"],
                                 n_rep, N)
            est[rep0:rep0 + n_rep, j] = b
        bounds = np.searchsorted(bd["rep"], np.arange(n_rep + 1))
        for r in range(n_rep):
            sl = slice(bounds[r], bounds[r + 1])
            A, p, x, sess = bd["A"][sl], bd["p"][sl], x_all[sl], bd["sess"][sl]
            Emat = np.column_stack([bd["Y_band"][f"{k}|{v}"][sl] - (0.0 if tag == "none" else bd["g_pred"][f"{k}|{v}"][sl])
                                    for k, v, tag in cols])
            rb = np.random.default_rng(RS.seed_for(11, i_cell, rep0 + r))
            obs, cnt = E.rand_mod(A, p, x, Emat, sess, bcfg.B, rb)
            crit = np.array([CHI2_2, Z2])[:, None]
            rej["cr1"][rep0 + r] = (obs * (N - 2) / N > crit).T
            rej["rand"][rep0 + r] = ((1 + cnt) / (bcfg.B + 1) <= 0.05).T
        rep0 += n_rep
    tg = targets(vcfg)
    rows = []
    for j, (k, v, tag) in enumerate(cols):
        for it, test in enumerate(TESTS):
            null_true = (test == "slope") or (v == "vary")
            for m in ("cr1", "rand"):
                rows.append(dict(N=N, h=h, outcome=k, variant=v, control=tag, test=test, method=m,
                                 null_true=null_true, R=vcfg.R, B=bcfg.B, reject=rej[m][:, j, it].mean(),
                                 mean_b0=est[:, j, 0].mean(), mean_b1=est[:, j, 1].mean(),
                                 sd_b0=est[:, j, 0].std(ddof=1), sd_b1=est[:, j, 1].std(ddof=1),
                                 target_b0=tg[v][0], target_b1=tg[v][1]))
    return rows


def _f(x, d=3):
    return f"{x:.{d}f}"


OUT_LABEL = {"disp1": r"$Y^{(1:1)}$", "disp3": r"$Y^{(1:3)}$", "R": r"$R$"}


def table_vary(res, vcfg):
    """Predictable control: rejection rates of the joint and slope tests in both variants."""
    lines = [r"\begin{tabular}{@{}llrr rr rr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{joint, $\beta=0$} & \multicolumn{2}{c}{slope, $\beta_1=0$} \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"target & outcome & $h$ & $N$ & CR1 & rand. & CR1 & rand. \\", r"\midrule"]
    z = res[res.control == "pred"]
    lab = {"vary": r"$(0,0)$", "vary_c": r"$(c_0,0)$"}
    for v in VARIANTS:
        first = True
        for k in vcfg.outcomes:
            for h in vcfg.h:
                for N in vcfg.N:
                    c = z[(z.variant == v) & (z.outcome == k) & (np.isclose(z.h, h)) & (z.N == N)]
                    g = lambda t, m: float(c[(c.test == t) & (c.method == m)].reject.iloc[0])  # noqa: E731
                    lines.append(f"{lab[v] if first else ''} & {OUT_LABEL[k]} & {h:.2f} & {N:,} & "
                                 f"{_f(g('joint', 'cr1'))} & {_f(g('joint', 'rand'))} & "
                                 f"{_f(g('slope', 'cr1'))} & {_f(g('slope', 'rand'))} \\\\".replace(",", "{,}"))
                    first = False
        if v != VARIANTS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _range(s):
    return _f(s.min()), _f(s.max())


def numbers_vary(res, vcfg, bcfg, runtime):
    m = {}

    def put(name, val):
        m[name] = val

    size = res[res.null_true]
    for meth, tag in (("rand", "Rand"), ("cr1", "CROne")):
        for v, vt in (("vary", "Zero"), ("vary_c", "Int")):
            for test, tt in (("joint", "Joint"), ("slope", "Slope")):
                s = size[(size.method == meth) & (size.variant == v) & (size.test == test)]
                if s.empty:
                    continue
                lo, hi = _range(s.reject)
                put(f"SimVary{tt}{vt}{tag}Min", lo)
                put(f"SimVary{tt}{vt}{tag}Max", hi)
                for N, nt in ((1000, "OneK"), (4000, "FourK")):
                    lo, hi = _range(s[s.N == N].reject)
                    put(f"SimVary{tt}{vt}{tag}Min{nt}", lo)
                    put(f"SimVary{tt}{vt}{tag}Max{nt}", hi)
    pw = res[(~res.null_true)]
    for meth, tag in (("rand", "Rand"), ("cr1", "CROne")):
        s = pw[pw.method == meth]
        lo, hi = _range(s.reject)
        put(f"SimVaryJointIntPower{tag}Min", lo)
        put(f"SimVaryJointIntPower{tag}Max", hi)
    # power loss of the randomization test against CR1 where the null is false
    a = pw[pw.method == "cr1"].set_index(["N", "h", "outcome", "control"]).reject
    b = pw[pw.method == "rand"].set_index(["N", "h", "outcome", "control"]).reject
    put("SimVaryJointIntPowerLossMax", _f((a - b).max()))
    # centring of the estimates: largest |mean - target| relative to the SD of the estimate
    one = res[(res.test == "joint") & (res.method == "cr1")]
    rel = np.maximum(np.abs(one.mean_b0 - one.target_b0) / one.sd_b0, np.abs(one.mean_b1 - one.target_b1) / one.sd_b1)
    put("SimVaryBiasRelMax", _f(rel.max(), 2))
    # mean rate over the cells where the null holds, by control and method: range over the four groups
    g = size.groupby(["control", "method"]).reject.mean()
    put("SimVaryMeanRateMin", _f(g.min()))
    put("SimVaryMeanRateMax", _f(g.max()))
    # the cell with the highest rate: its joint-test rates over both methods and both controls
    w = size.loc[size.reject.idxmax()]
    cell = size[(size.N == w.N) & np.isclose(size.h, w.h) & (size.outcome == w.outcome) & (size.variant == w.variant)
                & (size.test == w.test)]
    put("SimVaryWorstMin", _f(cell.reject.min()))
    put("SimVaryWorstMax", _f(cell.reject.max()))
    put("SimVaryWorstSE", f"{(w.reject - 0.05) / np.sqrt(0.05 * 0.95 / vcfg.R):.1f}")
    put("SimVaryWorstDesc", f"{w.test} test, {OUT_LABEL[w.outcome]}, $h={w.h:g}$, $N={int(w.N):,}$".replace(",", "{,}"))
    put("SimVaryCzero", f"{vcfg.c0:g}")
    put("SimVaryR", f"{vcfg.R:,}".replace(",", "{,}"))
    put("SimVaryMCSE", _f(np.sqrt(0.05 * 0.95 / vcfg.R), 4))
    put("SimVaryRuntimeMin", f"{runtime / 60:.1f}")
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


def main():
    vcfg, bcfg, ecfg, gcfg = Vary(), Boot(), Estimation(), Grid()
    os.makedirs(RES, exist_ok=True)
    if "--tables-only" in sys.argv:  # rewrite the table and the macros from vary.csv
        res = pd.read_csv(os.path.join(RES, "vary.csv"))
        with open(os.path.join(RES, "run_log_vary.txt")) as fh:
            runtime = float([ln for ln in fh if ln.startswith("total runtime")][0].split()[2].rstrip("s"))
        with open(os.path.join(RES, "table_vary.tex"), "w") as fh:
            fh.write(table_vary(res, vcfg))
        with open(os.path.join(RES, "numbers_vary.tex"), "w") as fh:
            fh.write("% generated by run_vary.py; do not edit\n" + numbers_vary(res, vcfg, bcfg, runtime))
        return
    t_start = time.time()
    log = [f"Varying-effects NULL; R = {vcfg.R}; B = {bcfg.B}; c0 = {vcfg.c0}; "
           f"sigma = sign(x_{vcfg.sign_covariate + 1}); controls {', '.join(vcfg.controls)}; "
           "data seeds namespace 10, randomization draws namespace 11"]
    rows, i_cell = [], 0
    for h in vcfg.h:
        for N in vcfg.N:
            t0, c0 = time.time(), time.process_time()
            rows += run_cell(i_cell, N, h, vcfg, bcfg, ecfg, gcfg)
            log.append(f"cell N={N} h={h}: {time.time() - t0:.1f}s wall, {time.process_time() - c0:.1f}s CPU")
            i_cell += 1
    res = pd.DataFrame(rows)
    runtime = time.time() - t_start
    log.append(f"total runtime {runtime:.1f}s wall")
    res.to_csv(os.path.join(RES, "vary.csv"), index=False, float_format="%.5f")
    with open(os.path.join(RES, "table_vary.tex"), "w") as fh:
        fh.write(table_vary(res, vcfg))
    with open(os.path.join(RES, "numbers_vary.tex"), "w") as fh:
        fh.write("% generated by run_vary.py; do not edit\n" + numbers_vary(res, vcfg, bcfg, runtime))
    with open(os.path.join(RES, "run_log_vary.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
