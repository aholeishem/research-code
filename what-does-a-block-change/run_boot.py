"""Wild cluster bootstrap and randomization tests of the moderated fit.

Re-runs the first Boot.R replications of the fixed-band cells with the moderator and N in Boot.N --
RETRY (h = 0.25, 0.5), DETER (h = 0.5) and NULL (h = 0.25, 0.5) -- with the seeds of run_sims.py, so
every estimate is that of run_sims.py for the same replication. For S = (1, s - tau), the outcomes
Y^(1:1), Y^(1:3), R and the controls in Boot.controls, it computes for each replication:

- the CR1 Wald statistics of the joint null beta = 0 and of the slope null beta_1 = 0, with the
  asymptotic chi-square(2) / normal references (as in Tables 3 and 7);
- the restricted wild cluster bootstrap (WCR) of each statistic: the fit restricted by the null gives
  the bootstrap outcomes X beta~ + u~ v_c, one weight v_c per session, Rademacher and Webb; under RETRY
  and DETER also the nulls beta = beta* and beta_1 = beta*_1 at the true values (size at the truth);
- the randomization test of the same statistics: the band decisions are redrawn from their known
  probabilities, the rest of the log held fixed. It is exact for the sharp null that the band
  decisions change neither the outcomes nor the rest of the log (scores, band steps, control).

p-values (1 + #{T* >= T}) / (B + 1), rejection at 5%. Writes, in results/: boot.csv (rejection
rates by cell, outcome, control, test, null and method), table_boot.tex, numbers_boot.tex and
run_log_boot.txt. Needs results/truth.csv. With --tables-only, rewrites the table and macros from
boot.csv.

Run from this folder: `make boot` (single-threaded: python run_boot.py). SIM_BOOT_R sets the number
of replications (default: config.Boot.R; at least 100, so that the replications are chunked as in
run_sims.py) and SIM_OUT the output folder, as in run_sims.py.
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
import run_joint as RJ  # noqa: E402
import run_sims as RS  # noqa: E402
from config import Boot, Estimation, Grid, NullCells  # noqa: E402

OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
Z2 = RS.Z ** 2
CHI2_2 = RS.CHI2_2
METHODS = ("cr1", "wcr_rademacher", "wcr_webb", "rand")


def boot_cells(gcfg, ncfg, bcfg):
    """The cells of run_joint.cells() with N in Boot.N, in the same order and with the same seeds."""
    return [c for c in RJ.cells(gcfg, ncfg) if c[2] in bcfg.N]


def run_cell(i_cell, regime, dgp, N, h, ns, cid, bcfg, ecfg, gcfg, truth):
    """Bootstrap and randomization tests for the first bcfg.R replications of one cell."""
    ss = RS.seed_for(ns, cid)
    rc = RS.chunk_size(N, gcfg.R)       # chunks as in run_sims (same seeds, same replications)
    assert RS.chunk_size(N, bcfg.R) == rc
    cols = [(k, tag) for k in bcfg.outcomes for tag in bcfg.controls]
    tests = []
    for kk, (k, tag) in enumerate(cols):
        tests += [(kk, "joint", np.zeros(2), "zero"), (kk, "slope", 0.0, "zero")]
        if regime != "null":
            b0 = RS.truth_lookup(truth, regime, h, k, "beta_m0")
            b1 = RS.truth_lookup(truth, regime, h, k, "beta_m1")
            tests += [(kk, "joint", np.array([b0, b1]), "truth"), (kk, "slope", b1, "truth")]
    btests = [t[:3] for t in tests]
    n_t = len(tests)
    rej = {m: np.zeros((bcfg.R, n_t), dtype=bool) for m in METHODS}
    rep0 = 0
    for ch in ss.spawn(-(-bcfg.R // rc)):
        n_rep = min(rc, bcfg.R - rep0)
        rng = np.random.default_rng(ch)
        out = G.simulate(rng, n_rep * N, dgp, h, RS.A_BAND)
        bd = RS.band_data(out, n_rep, N, ecfg, gcfg.deltas)
        x_all = out["s"][bd["ib"], bd["jb"]] - dgp.tau
        bounds = np.searchsorted(bd["rep"], np.arange(n_rep + 1))
        for r in range(n_rep):
            sl = slice(bounds[r], bounds[r + 1])
            A, p, x, sess = bd["A"][sl], bd["p"][sl], x_all[sl], bd["sess"][sl]
            Ecols = []
            for k, tag in cols:
                y = bd["Y_band"][k][sl]
                Ecols.append(y if tag == "none" else y - bd["g_pred" if tag == "pred" else "g_cf"][k][sl])
            Emat = np.column_stack(Ecols)
            rb = np.random.default_rng(RS.seed_for(9, i_cell, rep0 + r))
            W, cnt = E.wild_boot_mod(A - p, x, Emat, sess, btests, bcfg.B, rb, weights=bcfg.weights)
            obs, rcnt = E.rand_mod(A, p, x, Emat, sess, bcfg.B, rb)
            crit = np.array([CHI2_2 if t[1] == "joint" else Z2 for t in tests])
            rej["cr1"][rep0 + r] = W * (N - 2) / N > crit
            for wt in bcfg.weights:
                rej[f"wcr_{wt}"][rep0 + r] = (1 + cnt[wt]) / (bcfg.B + 1) <= 0.05
            rr = np.zeros(n_t, dtype=bool)  # randomization: nulls of a zero effect only
            for j, (kk, kind, _, null) in enumerate(tests):
                if null == "zero":
                    rr[j] = (1 + rcnt[0 if kind == "joint" else 1, kk]) / (bcfg.B + 1) <= 0.05
            rej["rand"][rep0 + r] = rr
        rep0 += n_rep
    rows = []
    for j, (kk, kind, _, null) in enumerate(tests):
        k, tag = cols[kk]
        for m in METHODS:
            if m == "rand" and null != "zero":
                continue
            rows.append(dict(regime=regime, N=N, h=h, outcome=k, control=tag, test=kind, null=null,
                             method=m, R=bcfg.R, B=bcfg.B, reject=rej[m][:, j].mean()))
    return rows


def _f(x, d=3):
    return RJ._f(x, d)


def table_boot(res):
    """Predictable control: NULL size and RETRY / DETER power of the joint and slope tests."""
    lines = [r"\begin{tabular}{@{}lllr rrrr rrrr@{}}", r"\toprule",
             r" & & & & \multicolumn{4}{c}{joint test, $\beta=0$} & \multicolumn{4}{c}{slope, $\beta_1=0$} \\",
             r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}",
             r"setting & outcome & $h$ & $N$ & CR1 & WCR-R & WCR-W & rand. & CR1 & WCR-R & WCR-W & rand. \\",
             r"\midrule"]
    z = res[(res.control == "pred") & (res.null == "zero")]
    blocks = [("null", "NULL", (0.25, 0.5)), ("retry", "RETRY", (0.25, 0.5)), ("deter", "DETER", (0.5,))]
    for bi, (regime, lab, hs) in enumerate(blocks):
        for k in ("disp1", "disp3", "R"):
            for h in hs:
                for N in sorted(z.N.unique()):
                    q = z[(z.regime == regime) & (z.outcome == k) & np.isclose(z.h, h) & (z.N == N)]
                    v = [float(q[(q.test == t) & (q.method == m)].reject.iloc[0])
                         for t in ("joint", "slope") for m in METHODS]
                    lines.append(" & ".join([lab, RJ.LABEL[k], _f(h, 2), f"{N:,}".replace(",", "{,}"),
                                             *[_f(u) for u in v]]) + r" \\")
        if bi < len(blocks) - 1:
            lines.append(r"\addlinespace[3pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers_boot(res, runtime, cpu):
    out = {}
    nul = res[(res.regime == "null") & (res.null == "zero")]
    names = {"cr1": "CROne", "wcr_rademacher": "WCRRad", "wcr_webb": "WCRWebb", "rand": "Rand"}
    for m, ml in names.items():
        for t, tl in (("joint", "Joint"), ("slope", "Slope")):
            q = nul[(nul.method == m) & (nul.test == t)]
            out[f"SimBoot{ml}{tl}SizeMin"] = _f(q.reject.min())
            out[f"SimBoot{ml}{tl}SizeMax"] = _f(q.reject.max())
            for N, nt in ((1000, "OneK"), (4000, "FourK")):
                qn = q[q.N == N]
                out[f"SimBoot{ml}{tl}SizeMin{nt}"] = _f(qn.reject.min())
                out[f"SimBoot{ml}{tl}SizeMax{nt}"] = _f(qn.reject.max())
            for c, cl in (("none", "None"), ("pred", "Pred")):
                qc = q[q.control == c]
                out[f"SimBoot{ml}{tl}SizeMin{cl}"] = _f(qc.reject.min())
                out[f"SimBoot{ml}{tl}SizeMax{cl}"] = _f(qc.reject.max())
            for k, kl in (("disp1", "DispOne"), ("disp3", "DispThree"), ("R", "Success")):
                qk = q[q.outcome == k]
                out[f"SimBoot{ml}{tl}SizeMin{kl}"] = _f(qk.reject.min())
                out[f"SimBoot{ml}{tl}SizeMax{kl}"] = _f(qk.reject.max())
                for c, cl in (("none", "None"), ("pred", "Pred")):
                    qkc = qk[qk.control == c]
                    out[f"SimBoot{ml}{tl}SizeMin{kl}{cl}"] = _f(qkc.reject.min())
                    out[f"SimBoot{ml}{tl}SizeMax{kl}{cl}"] = _f(qkc.reject.max())
    # size at the true values under RETRY and DETER (WCR), and power against beta = 0
    tru = res[res.null == "truth"]
    pw = res[(res.regime != "null") & (res.null == "zero")]
    for m, ml in names.items():
        for t, tl in (("joint", "Joint"), ("slope", "Slope")):
            q = tru[(tru.method == m) & (tru.test == t)]
            if len(q):
                out[f"SimBoot{ml}{tl}TruthMin"] = _f(q.reject.min())
                out[f"SimBoot{ml}{tl}TruthMax"] = _f(q.reject.max())
            for reg, rl in (("retry", "Retry"), ("deter", "Deter")):
                for N, nt in ((1000, "OneK"), (4000, "FourK")):
                    q = pw[(pw.method == m) & (pw.test == t) & (pw.regime == reg) & (pw.N == N)]
                    out[f"SimBoot{ml}{tl}Power{rl}Min{nt}"] = _f(q.reject.min())
                    out[f"SimBoot{ml}{tl}Power{rl}Max{nt}"] = _f(q.reject.max())
    # largest loss of power against the CR1 test (RETRY and DETER, nulls of zero)
    pv = pw.pivot_table(index=["regime", "N", "h", "outcome", "control", "test"], columns="method", values="reject")
    for m, ml in names.items():
        if m != "cr1":
            out[f"SimBoot{ml}PowerLossMax"] = _f((pv["cr1"] - pv[m]).max())
    out["SimBootR"] = f"{int(res.R.iloc[0]):,}".replace(",", "{,}")
    out["SimBootB"] = str(int(res.B.iloc[0]))
    out["SimBootMCSE"] = _f(np.sqrt(0.05 * 0.95 / int(res.R.iloc[0])), 3)
    out["SimBootRuntimeMin"] = _f(runtime / 60, 1)
    out["SimBootCPUMin"] = _f(cpu / 60, 1)
    body = ["% Generated by run_boot.py; do not edit by hand."]
    body += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()]
    return "\n".join(body) + "\n"


def write_outputs(res, runtime, cpu):
    res.to_csv(os.path.join(RES, "boot.csv"), index=False, float_format="%.5f")
    with open(os.path.join(RES, "table_boot.tex"), "w") as fh:
        fh.write(table_boot(res) + "\n")
    with open(os.path.join(RES, "numbers_boot.tex"), "w") as fh:
        fh.write(numbers_boot(res, runtime, cpu))


def main():
    if "--tables-only" in sys.argv:
        res = pd.read_csv(os.path.join(RES, "boot.csv"), keep_default_na=False, na_values=["", "nan", "NaN"])
        lines = open(os.path.join(RES, "run_log_boot.txt")).read().splitlines()
        rt = [ln for ln in lines if ln.startswith("total runtime")][0].split()
        write_outputs(res, float(rt[2].rstrip("s")), float(rt[-1].rstrip("s")))
        return
    t_start, c_start = time.time(), time.process_time()
    bcfg, gcfg, ncfg, ecfg = Boot(), Grid(), NullCells(), Estimation()
    R_env = os.environ.get("SIM_BOOT_R")
    if R_env:
        bcfg = Boot(R=int(R_env))
    truth = pd.read_csv(os.path.join(RES, "truth.csv"), keep_default_na=False, na_values=["", "nan", "NaN"])
    log = [f"Bootstrap and randomization tests of the moderated fit; R = {bcfg.R}; "
           f"B = {bcfg.B}; weights {', '.join(bcfg.weights)}; controls {', '.join(bcfg.controls)}; "
           "seeds as in run_sims.py, bootstrap draws from namespace 9"]
    rows = []
    for i_cell, (regime, dgp, N, h, ns, cid) in enumerate(boot_cells(gcfg, ncfg, bcfg)):
        t0, c0 = time.time(), time.process_time()
        rows += run_cell(i_cell, regime, dgp, N, h, ns, cid, bcfg, ecfg, gcfg, truth)
        log.append(f"cell {regime} N={N} h={h}: {time.time() - t0:.1f}s wall, {time.process_time() - c0:.1f}s CPU")
        print(log[-1], flush=True)
    res = pd.DataFrame(rows)
    runtime, cpu = time.time() - t_start, time.process_time() - c_start
    write_outputs(res, runtime, cpu)
    log.append(f"total runtime {runtime:.1f}s wall, CPU {cpu:.1f}s")
    with open(os.path.join(RES, "run_log_boot.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
