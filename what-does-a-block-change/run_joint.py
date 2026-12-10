"""Small-sample tests of the moderated fit S = (1, s - tau).

Re-runs only the fixed-band cells that carry the moderator -- the RETRY and DETER grid (seed
namespace 2) and the NULL cells (namespace 4) -- with the seeds of run_sims.py, so every estimate,
and every CR1 statistic already reported, is reproduced exactly. For the outcomes Y^(1:1), Y^(1:3)
and R and the three controls it adds:

- the bias-reduced cluster-robust variance CR2, by session, with identity working model;
- for one coefficient, the t reference with Satterthwaite degrees of freedom;
- for the joint test of both coefficients, the approximate Hotelling T^2 test of Pustejovsky and
  Tipton (2018): F = (eta - q + 1) / (eta q) * Q against F(q, eta - q + 1), q = 2, where Q is the
  Wald statistic with the CR2 variance and eta comes from a Wishart approximation under the working
  model of independent errors with constant variance (estimators.cr2_cluster).

It also counts, under NULL with N = 1,000, the band steps per replication and those followed by an
unsafe execution (seed namespace 8). Writes, in results/: joint_cr2.csv (rejection rates and
coverage by cell, outcome, control and method), null_nonzero.csv, table_joint.tex, numbers_joint.tex
and run_log_joint.txt. Needs results/truth.csv. Runtime about 17 minutes; with --tables-only,
rewrites the tables and macros from joint_cr2.csv and run_log_joint.txt in a few seconds.

Run from this folder: `make joint` (single-threaded: python run_joint.py). SIM_R sets the number
of replications (default: config.Grid.R) and SIM_OUT the output folder, as in run_sims.py.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dgp as G  # noqa: E402
import run_sims as RS  # noqa: E402
from config import DETER, NULL, RETRY, Estimation, Grid, NullCells  # noqa: E402

OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
Z = RS.Z
CHI2_2 = RS.CHI2_2
TAGS = ("none", "pred", "cf")


def cells(gcfg, ncfg):
    """(regime, dgp, N, h, seed namespace, cell id) in the order of run_sims.main()."""
    out, cell = [], 0
    for regime, dgp, Ns, hs in (("retry", RETRY, gcfg.N, gcfg.h), ("deter", DETER, gcfg.deter_N, (0.5,))):
        for h in hs:
            for N in Ns:
                out.append((regime, dgp, N, h, 2, cell))
                cell += 1
    k = 0
    for h in ncfg.h:
        for N in ncfg.N:
            out.append(("null", NULL, N, h, 4, k))
            k += 1
    return out


def _wald(b, V):
    """b' V^+ b per replication (pseudo-inverse: a replication with V = 0 gives 0)."""
    return np.einsum("ri,rij,rj->r", b, np.linalg.pinv(V), b)


def evaluate(d, truth, regime, h):
    """Rejection rates of the joint tests at beta* and coverage of the single coefficients."""
    rows = []
    for k in RS.CR2_OUTCOMES:
        tr = np.array([RS.truth_lookup(truth, regime, h, k, "beta_m0"), RS.truth_lookup(truth, regime, h, k, "beta_m1")])
        if regime == "null":
            assert np.all(tr == 0)  # exact: the paired differences are zero path by path
        for tag in TAGS:
            g = {e: d[(d.outcome == k) & (d.estimator == f"{e}_{tag}")].sort_values("rep")
                 for e in ("mod0", "mod1", "mod0c2", "mod1c2", "mod0nu", "mod1nu", "modJ", "modW2",
                           "modEta", "modC1", "modC2", "modClip")}
            b = np.column_stack([g["mod0"].est.to_numpy(), g["mod1"].est.to_numpy()])
            se1 = np.column_stack([g["mod0"].se.to_numpy(), g["mod1"].se.to_numpy()])
            se2 = np.column_stack([g["mod0c2"].se.to_numpy(), g["mod1c2"].se.to_numpy()])
            nu = np.column_stack([g["mod0nu"].est.to_numpy(), g["mod1nu"].est.to_numpy()])
            eta = g["modEta"].est.to_numpy()
            V1 = np.stack([np.stack([se1[:, 0] ** 2, g["modC1"].est.to_numpy()], 1),
                           np.stack([g["modC1"].est.to_numpy(), se1[:, 1] ** 2], 1)], 1)
            V2 = np.stack([np.stack([se2[:, 0] ** 2, g["modC2"].est.to_numpy()], 1),
                           np.stack([g["modC2"].est.to_numpy(), se2[:, 1] ** 2], 1)], 1)
            err = b - tr
            W1, W2 = _wald(err, V1), _wald(err, V2)
            if regime == "null":  # the stored statistics of beta = 0 agree with the reconstruction
                assert np.allclose(W1, g["modJ"].est.to_numpy(), rtol=1e-6, atol=1e-9)
                assert np.allclose(W2, g["modW2"].est.to_numpy(), rtol=1e-6, atol=1e-9)
            q = 2
            F = (eta - q + 1) / (eta * q) * W2
            rej_aht = stats.f.sf(F, q, eta - q + 1) < 0.05
            row = dict(regime=regime, N=int(d.N.iloc[0]), h=h, outcome=k, control=tag, R=len(b),
                       joint_cr1=(W1 > CHI2_2).mean(), joint_cr2=(W2 > CHI2_2).mean(), joint_aht=rej_aht.mean(),
                       eta_median=np.median(eta), eta_min=eta.min(), clipped=g["modClip"].est.sum())
            for i, nm in enumerate(("int", "slope")):
                deg1 = se1[:, i] == 0   # outcome 0 on every band step: estimate 0, interval {0}
                deg2 = se2[:, i] == 0
                cov1 = np.where(deg1, err[:, i] == 0, np.abs(err[:, i]) <= Z * np.where(deg1, 1, se1[:, i]))
                tcrit = stats.t.ppf(0.975, np.where(deg2, 1.0, nu[:, i]))
                cov2 = np.where(deg2, err[:, i] == 0, np.abs(err[:, i]) <= tcrit * np.where(deg2, 1, se2[:, i]))
                row[f"cov_{nm}_cr1"] = cov1.mean()
                row[f"cov_{nm}_cr2t"] = cov2.mean()
                row[f"nu_{nm}_median"] = np.median(nu[:, i])
                row[f"se_ratio_{nm}_cr1"] = se1[:, i].mean() / b[:, i].std(ddof=1)
                row[f"se_ratio_{nm}_cr2"] = se2[:, i].mean() / b[:, i].std(ddof=1)
            row["degenerate"] = (se1[:, 0] == 0).mean()
            rows.append(row)
    return rows


def _f(x, d=3):
    t = f"{x:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace("-", "$-$")


LABEL = {"disp1": r"$Y^{(1:1)}$", "disp3": r"$Y^{(1:3)}$", "R": r"$R$"}


def table_joint(res):
    """NULL setting, predictable control: size of the joint tests and of the single-coefficient tests."""
    lines = [r"\begin{tabular}{@{}llr rrr r rr rr@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{joint test} & & \multicolumn{2}{c}{intercept} & \multicolumn{2}{c}{slope} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"outcome & $h$ & $N$ & CR1, $\chi^2_2$ & CR2, $\chi^2_2$ & CR2, AHT & $\eta$ & CR1, $z$ & CR2, $t$"
             r" & CR1, $z$ & CR2, $t$ \\", r"\midrule"]
    z = res[(res.regime == "null") & (res.control == "pred")]
    for k in RS.CR2_OUTCOMES:
        for h in sorted(z.h.unique()):
            for N in sorted(z.N.unique()):
                r = z[(z.outcome == k) & np.isclose(z.h, h) & (z.N == N)].iloc[0]
                lines.append(" & ".join([
                    LABEL[k], _f(h, 2), f"{N:,}".replace(",", "{,}"), _f(r.joint_cr1), _f(r.joint_cr2),
                    _f(r.joint_aht), f"{r.eta_median:.0f}", _f(1 - r.cov_int_cr1), _f(1 - r.cov_int_cr2t),
                    _f(1 - r.cov_slope_cr1), _f(1 - r.cov_slope_cr2t)]) + r" \\")
        if k != "R":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers_joint(res, runtime):
    out = {}
    nul = res[res.regime == "null"]
    for lab, col in (("CROne", "joint_cr1"), ("CRTwo", "joint_cr2"), ("AHT", "joint_aht")):
        for N, nt in ((1000, "OneK"), (4000, "FourK")):
            q = nul[nul.N == N][col]
            out[f"SimJoint{lab}Min{nt}"] = _f(q.min())
            out[f"SimJoint{lab}Max{nt}"] = _f(q.max())
    out["SimJointEtaMinOneK"] = f"{nul[nul.N == 1000].eta_median.min():.0f}"
    out["SimJointEtaMaxOneK"] = f"{nul[nul.N == 1000].eta_median.max():.0f}"
    out["SimJointEtaMinAll"] = f"{nul.eta_min.min():.0f}"
    # single coefficients under NULL: rejection = 1 - coverage of 0
    for nm, lab in (("int", "Int"), ("slope", "Slope")):
        for meth, ml in (("cr1", "CROne"), ("cr2t", "CRTwo")):
            for N, nt in ((1000, "OneK"), (4000, "FourK")):
                q = 1 - nul[nul.N == N][f"cov_{nm}_{meth}"]
                out[f"SimNull{lab}Size{ml}Min{nt}"] = _f(q.min())
                out[f"SimNull{lab}Size{ml}Max{nt}"] = _f(q.max())
            q = nul[(nul.N == 1000) & (nul.outcome == "disp1")]
            out[f"SimNull{lab}Size{ml}DispOneMaxOneK"] = _f((1 - q[f"cov_{nm}_{meth}"]).max())
            q = nul[(nul.N == 1000) & (nul.outcome != "disp1")]
            out[f"SimNull{lab}Size{ml}OtherMaxOneK"] = _f((1 - q[f"cov_{nm}_{meth}"]).max())
    # coverage of the single coefficients and of the joint region under RETRY and DETER, N >= 1000
    for reg, rl in (("retry", "Retry"), ("deter", "Deter")):
        q = res[(res.regime == reg) & (res.N >= 1000)]
        for meth, ml in (("cr1", "CROne"), ("cr2t", "CRTwo")):
            v = pd.concat([q[f"cov_int_{meth}"], q[f"cov_slope_{meth}"]])
            out[f"SimModCov{rl}{ml}Min"] = _f(v.min())
            out[f"SimModCov{rl}{ml}Max"] = _f(v.max())
        for lab, col in (("CROne", "joint_cr1"), ("AHT", "joint_aht")):
            out[f"SimJointCov{rl}{lab}Min"] = _f(1 - q[col].max())
            out[f"SimJointCov{rl}{lab}Max"] = _f(1 - q[col].min())
    out["SimJointClipped"] = f"{int(res.clipped.sum())}"
    out["SimJointRuntimeMin"] = _f(runtime / 60, 1)
    body = ["% Generated by run_joint.py; do not edit by hand."]
    body += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()]
    return "\n".join(body) + "\n"


def nonzero_counts(ncfg, n_rep=200, N=1000):
    """NULL setting: band steps per N sessions, and those with a non-zero displacement (seed namespace 8)."""
    rows = []
    for k, h in enumerate(ncfg.h):
        rng = np.random.default_rng(RS.seed_for(8, k))
        out = G.simulate(rng, n_rep * N, NULL, h, RS.A_BAND, keep_features=False)
        Y = G.window_outcomes(out["U"], out["R"], (1, 3))
        B = out["B"]
        rows.append(dict(h=h, N=N, band=B.sum() / n_rep, nonzero_disp1=(B & (Y["disp1"] > 0)).sum() / n_rep,
                         nonzero_disp3=(B & (Y["disp3"] > 0)).sum() / n_rep))
    return pd.DataFrame(rows)


def write_outputs(res, nz, runtime):
    assert set(res["regime"]) == {"retry", "deter", "null"}, "regime labels lost"
    res.to_csv(os.path.join(RES, "joint_cr2.csv"), index=False, float_format="%.5f")
    nz.to_csv(os.path.join(RES, "null_nonzero.csv"), index=False, float_format="%.3f")
    with open(os.path.join(RES, "table_joint.tex"), "w") as fh:
        fh.write(table_joint(res) + "\n")
    body = numbers_joint(res, runtime)
    for _, r in nz.iterrows():
        ht = "Narrow" if np.isclose(r.h, 0.25) else "Wide"
        body += f"\\newcommand{{\\SimNullBandSteps{ht}OneK}}{{{r.band:.0f}}}\n"
        body += f"\\newcommand{{\\SimNullNonzeroDispOne{ht}OneK}}{{{r.nonzero_disp1:.1f}}}\n"
        body += f"\\newcommand{{\\SimNullNonzeroDispThree{ht}OneK}}{{{r.nonzero_disp3:.1f}}}\n"
    with open(os.path.join(RES, "numbers_joint.tex"), "w") as fh:
        fh.write(body)


def main():
    if "--tables-only" in sys.argv:  # rewrite tables and macros from joint_cr2.csv (no re-run of the cells)
        # the regime name "null" must not be read as a missing value
        res = pd.read_csv(os.path.join(RES, "joint_cr2.csv"), keep_default_na=False, na_values=["", "nan", "NaN"])
        rt = [ln for ln in open(os.path.join(RES, "run_log_joint.txt")) if ln.startswith("total runtime")]
        write_outputs(res, nonzero_counts(NullCells()), float(rt[0].split()[-1].rstrip("s")))
        return
    t_start = time.time()
    R = int(os.environ.get("SIM_R", Grid.R))
    gcfg, ncfg, ecfg = Grid(), NullCells(), Estimation()
    # the regime name "null" must not be read as a missing value
    truth = pd.read_csv(os.path.join(RES, "truth.csv"), keep_default_na=False, na_values=["", "nan", "NaN"])
    log = [f"Small-sample tests of the moderated fit; R = {R}; seeds as in run_sims.py"]
    rows = []
    for regime, dgp, N, h, ns, cid in cells(gcfg, ncfg):
        t0 = time.time()
        d = RS.run_fixed(cid, dgp, N, h, R, ecfg, gcfg.deltas, mod=True, ns=ns, cr2=True)
        d["N"] = N
        rows += evaluate(d, truth, regime, h)
        log.append(f"fixed {regime} N={N} h={h}: {time.time() - t0:.1f}s")
    res = pd.DataFrame(rows)
    nz = nonzero_counts(ncfg)
    runtime = time.time() - t_start
    write_outputs(res, nz, runtime)
    log.append(f"total runtime {runtime:.1f}s")
    with open(os.path.join(RES, "run_log_joint.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
