"""Tables, quoted numbers and the figure of the simulation (called by run_sims.py).

Run on its own, it redraws the tables from results/summary.csv, size_null.csv and truth.csv, and
the figure if the per-replication results of a run are in _cache/ (results/ and _cache/ of the
folder SIM_OUT, if set). `make tables` runs it on copies of these files in output/tables/results/,
so results/ is left as it is."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SIM_OUT")    # folder for all outputs, results included (default: this folder)
RES = os.path.join(OUT or HERE, "results")
WCLS = ("wcls0", "wcls_pred", "wcls_cf")
# the outcomes the tables report: displacement over one and three steps and task success; ranges
# quoted in the text are over these (not the direct effect, nor the window Y^(0:3))
MAIN = ("disp1", "disp3", "R")
LABEL = {"disp1": r"$Y^{(1:1)}$", "disp3": r"$Y^{(1:3)}$", "win0": r"$U_t$",
         "win3": r"$Y^{(0:3)}$", "R": r"$R$"}
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode); text in ink.
COL = {"wcls0": "#257de0", "wcls_pred": "#f47230", "wcls_cf": "#00b894"}
MARK = {"wcls0": "o", "wcls_pred": "s", "wcls_cf": "D"}
NAME = {"wcls0": "WCLS, no control", "wcls_pred": "WCLS, predictable control",
        "wcls_cf": "WCLS, cross-fitted control", "naive_all": "naive, whole log",
        "naive_band": "naive, band steps"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def _f(x, d=3):
    t = f"{x:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace("-", "$-$")


def _f_up(x, d=4):
    """x rounded up to d decimals, for a maximum that the text quotes as an upper bound ("at most")."""
    return _f(np.ceil(x * 10 ** d) / 10 ** d, d)


def _row(s, design, regime, N, h, outcome, est):
    q = s[(s.design == design) & (s.regime == regime) & (s.N == N) & (s.outcome == outcome)
          & (s.estimator == est)]
    if h is not None:
        q = q[np.isclose(q.h, h)]
    assert len(q) == 1, (design, regime, N, h, outcome, est, len(q))
    return q.iloc[0]


def table_fixed(s):
    lines = [r"\begin{tabular}{@{}llr r rrr rrr r rr@{}}", r"\toprule",
             r" & & & & \multicolumn{3}{c}{SD $\times100$} & \multicolumn{3}{c}{coverage} & SE ratio"
             r" & \multicolumn{2}{c}{naive, whole log} \\",
             r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){12-13}",
             r"outcome & $h$ & $N$ & $\beta^*$ & none & pred. & c.-f. & none & pred. & c.-f. & pred."
             r" & bias & cover. \\", r"\midrule"]
    for k in ("disp1", "disp3", "R"):
        for h in (0.25, 0.5):
            for N in (250, 1000, 4000):
                r = {e: _row(s, "fixed", "retry", N, h, k, e) for e in (*WCLS, "naive_all")}
                lines.append(" & ".join([
                    LABEL[k], _f(h, 2), f"{N:,}".replace(",", "{,}"), _f(r["wcls0"].truth),
                    *[_f(100 * r[e].sd, 1) for e in WCLS], *[_f(r[e].coverage) for e in WCLS],
                    _f(r["wcls_pred"].se_ratio, 2), _f(r["naive_all"].bias), _f(r["naive_all"].coverage, 2)
                ]) + r" \\")
            if not (k == "R" and h == 0.5):
                lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _other_rows(s, design, regime, lab, Ns, h=None):
    lines = []
    for k in ("disp1", "disp3", "R"):
        for N in Ns:
            r = {e: _row(s, design, regime, N, h, k, e) for e in (*WCLS, "naive_all")}
            lines.append(" & ".join([
                lab, LABEL[k], f"{N:,}".replace(",", "{,}"), _f(r["wcls0"].truth),
                *[_f(r[e].coverage) for e in WCLS], *[_f(100 * r[e].bias, 2) for e in WCLS],
                _f(r["wcls_pred"].se_ratio, 2), _f(r["naive_all"].mean_est), _f(r["naive_all"].coverage, 2)
            ]) + r" \\")
    return lines


def table_more(s):
    """Tied scores (fixed band on the grid score) and the band frozen after a burn-in."""
    lines = [r"\begin{tabular}{@{}llr r rrr rrr r rr@{}}", r"\toprule",
             r" & & & & \multicolumn{3}{c}{coverage} & \multicolumn{3}{c}{bias $\times100$} & SE ratio"
             r" & \multicolumn{2}{c}{naive, whole log} \\",
             r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){12-13}",
             r"design & outcome & $N$ & target & none & pred. & c.-f. & none & pred. & c.-f. & pred."
             r" & mean & cover. \\", r"\midrule"]
    blocks = [("fixed", "tied", r"ties, $h=0.25$", 0.25), ("fixed", "tied", r"ties, $h=0.75$", 0.75),
              ("frozen", "retry", r"frozen (path)", None), ("frozen_band", "retry", r"frozen (band)", None)]
    for i, (design, regime, lab, h) in enumerate(blocks):
        Ns = sorted(s[(s.design == design) & (s.regime == regime)].N.unique())
        lines += _other_rows(s, design, regime, lab, Ns, h)
        if i < len(blocks) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _size(size, design, regime, N, h, k, e):
    q = size[(size.design == design) & (size.regime == regime) & (size.N == N) & (size.outcome == k)
             & (size.estimator == e)]
    if h is not None:
        q = q[np.isclose(q.h, h)]
    if len(q) == 0:
        return None
    assert len(q) == 1, (design, regime, N, h, k, e, len(q))
    return float(q["size"].iloc[0])


def table_null(size):
    """Rejection rates at 5% under the NULL setting (truth 0 for displacement and task success)."""
    lines = [r"\begin{tabular}{@{}llr rrr r rr rr@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{WCLS} & moderated & \multicolumn{2}{c}{naive} &"
             r" \multicolumn{2}{c}{sharp threshold} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"outcome & $h$ & $N$ & none & pred. & c.-f. & joint & whole log & band & conv. & robust \\",
             r"\midrule"]
    Ns = sorted(size[(size.design == "fixed")].N.unique())
    hs = sorted(size[(size.design == "fixed")].h.dropna().unique())
    for k in ("disp1", "disp3", "R"):
        for h in hs:
            for N in Ns:
                v = [_size(size, "fixed", "null", N, h, k, e) for e in (*WCLS, "modJ_pred", "naive_all", "naive_band")]
                rd = [(_size(size, "rd", "null", N, None, k, e) if np.isclose(h, max(hs)) else None)
                      for e in ("rd_conv", "rd_rob")]
                cells = [_f(x) if x is not None else "--" for x in v + rd]
                lines.append(" & ".join([LABEL[k], _f(h, 2), f"{N:,}".replace(",", "{,}"), *cells]) + r" \\")
        if k != "R":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_rd(s, truth):
    """Sharp-threshold estimator on deterministic logs against its target beta_0."""
    lines = [r"\begin{tabular}{@{}llr rrr rrr rrr r r@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{targets} & \multicolumn{3}{c}{local linear (conv.)} &"
             r" \multicolumn{3}{c}{local quadratic (robust)} & & WCLS \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
             r"setting & outcome & $N$ & $\beta_0$ & $\beta^*_{0.25}$ & $\beta^*_{0.5}$ & bias & SD & cover."
             r" & bias & SD & cover. & $\bar h_{\mathrm{RD}}$ & SD \\",
             r" & & & & & & \multicolumn{2}{c}{$\times100$} & & \multicolumn{2}{c}{$\times100$} & & & $\times100$ \\",
             r"\midrule"]
    regs = [("retry", "RETRY"), ("null", "NULL")]
    for i, (regime, lab) in enumerate(regs):
        Ns = sorted(s[(s.design == "rd") & (s.regime == regime)].N.unique())
        for k in ("disp1", "disp3", "R"):
            for N in Ns:
                rc = _row(s, "rd", regime, N, None, k, "rd_conv")
                rr = _row(s, "rd", regime, N, None, k, "rd_rob")
                b25 = truth_val(truth, regime, 0.25, k)
                b50 = truth_val(truth, regime, 0.5, k)
                w = _row(s, "fixed", regime, N, 0.5, k, "wcls_pred")
                lines.append(" & ".join([
                    lab, LABEL[k], f"{N:,}".replace(",", "{,}"), _f(rc.truth), _f(b25), _f(b50),
                    _f(100 * rc.bias, 2), _f(100 * rc.sd, 1), _f(rc.coverage),
                    _f(100 * rr.bias, 2), _f(100 * rr.sd, 1), _f(rr.coverage), _f(rc.h_rd, 2),
                    _f(100 * w.sd, 1)]) + r" \\")
        if i < len(regs) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_mod(s):
    """Moderated effect, S = (1, s - tau), fixed band, RETRY."""
    lines = [r"\begin{tabular}{@{}llr rr rrr rrr rr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{target} & \multicolumn{3}{c}{coverage, intercept} &"
             r" \multicolumn{3}{c}{coverage, slope} & \multicolumn{2}{c}{slope, pred.} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-13}",
             r"outcome & $h$ & $N$ & $\beta^*_{0}$ & $\beta^*_{1}$ & none & pred. & c.-f. & none & pred. & c.-f."
             r" & SD & SE ratio \\", r"\midrule"]
    for k in ("disp1", "disp3", "R"):
        for h in (0.25, 0.5):
            for N in (250, 1000, 4000):
                r0 = {t: _row(s, "fixed", "retry", N, h, k, f"mod0_{t}") for t in ("none", "pred", "cf")}
                r1 = {t: _row(s, "fixed", "retry", N, h, k, f"mod1_{t}") for t in ("none", "pred", "cf")}
                lines.append(" & ".join([
                    LABEL[k], _f(h, 2), f"{N:,}".replace(",", "{,}"), _f(r0["none"].truth), _f(r1["none"].truth),
                    *[_f(r0[t].coverage) for t in ("none", "pred", "cf")],
                    *[_f(r1[t].coverage) for t in ("none", "pred", "cf")],
                    _f(r1["pred"].sd, 3), _f(r1["pred"].se_ratio, 2)]) + r" \\")
        if k != "R":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_other(s):
    lines = [r"\begin{tabular}{@{}llr r rrr rrr r rr@{}}", r"\toprule",
             r" & & & & \multicolumn{3}{c}{coverage} & \multicolumn{3}{c}{bias $\times100$} & SE ratio"
             r" & \multicolumn{2}{c}{naive, whole log} \\",
             r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){12-13}",
             r"design & outcome & $N$ & target & none & pred. & c.-f. & none & pred. & c.-f. & pred."
             r" & mean & cover. \\", r"\midrule"]
    cases = [("fixed", "deter", "DETER, $h=0.5$", None), ("adaptive", "retry", "adaptive", None),
             ("adaptive_limit", "retry", "adaptive (limit)", None)]
    for design, regime, lab, _ in cases:
        Ns = sorted(s[(s.design == design) & (s.regime == regime)].N.unique())
        for k in ("disp1", "disp3", "R"):
            for N in Ns:
                h = 0.5 if design == "fixed" else None
                r = {e: _row(s, design, regime, N, h, k, e) for e in (*WCLS, "naive_all")}
                lines.append(" & ".join([
                    lab, LABEL[k], f"{N:,}".replace(",", "{,}"), _f(r["wcls0"].truth),
                    *[_f(r[e].coverage) for e in WCLS], *[_f(100 * r[e].bias, 2) for e in WCLS],
                    _f(r["wcls_pred"].se_ratio, 2), _f(r["naive_all"].mean_est), _f(r["naive_all"].coverage, 2)
                ]) + r" \\")
        if design != "adaptive_limit":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers(s, size, truth, h_paths, h_frozen, h_inf, R, log, cfgs):
    acfg = cfgs["adaptive"]
    out = {}
    # coverage ranges are over the outcomes the tables report (MAIN)
    w = s[s.estimator.isin(WCLS) & s.design.isin(["fixed", "adaptive"]) & s.regime.isin(["retry", "deter"])
          & s.outcome.isin(MAIN)]
    out["SimR"] = f"{R:,}".replace(",", "{,}")
    out["SimCovMin"] = _f(w.coverage.min())
    out["SimCovMax"] = _f(w.coverage.max())
    out["SimCovMCSE"] = _f(np.sqrt(0.95 * 0.05 / R), 3)
    out["SimSERatioMin"] = _f(w.se_ratio.min(), 2)
    out["SimSERatioMax"] = _f(w.se_ratio.max(), 2)
    out["SimBiasMaxAbs"] = _f(100 * w.bias.abs().max(), 2)
    big = w[w.N >= 1000]
    out["SimCovMinBig"] = _f(big.coverage.min())
    out["SimCovMaxBig"] = _f(big.coverage.max())
    for k, tag in (("disp1", "DispOne"), ("disp3", "DispThree"), ("R", "Success"), ("win0", "Direct"),
                   ("win3", "WinThree")):
        for h, ht in ((0.25, "Narrow"), (0.5, "Wide")):
            out[f"SimTruth{tag}{ht}"] = _f(truth_val(truth, "retry", h, k))
        out[f"SimTruth{tag}Deter"] = _f(truth_val(truth, "deter", 0.5, k))
        r = _row(s, "fixed", "retry", 4000, 0.5, k, "naive_all")
        out[f"SimNaive{tag}Mean"] = _f(r.mean_est)
        out[f"SimNaive{tag}Bias"] = _f(r.bias)
        out[f"SimNaive{tag}Cov"] = _f(r.coverage, 2)
        r = _row(s, "fixed", "deter", 1000, 0.5, k, "naive_all")
        out[f"SimNaive{tag}DeterMean"] = _f(r.mean_est)
        rb = _row(s, "fixed", "retry", 4000, 0.5, k, "naive_band")
        out[f"SimNaiveBand{tag}Bias"] = _f(rb.bias)
        out[f"SimNaiveBand{tag}Cov"] = _f(rb.coverage, 2)
        sd0 = _row(s, "fixed", "retry", 4000, 0.5, k, "wcls0").sd
        sdp = _row(s, "fixed", "retry", 4000, 0.5, k, "wcls_pred").sd
        sdc = _row(s, "fixed", "retry", 4000, 0.5, k, "wcls_cf").sd
        out[f"SimSDGain{tag}Pred"] = _f(100 * (1 - sdp / sd0), 0)
        out[f"SimSDGain{tag}CF"] = _f(100 * (1 - sdc / sd0), 0)
    t = truth[(truth.regime == "retry") & (truth.outcome == "disp1")]
    out["SimBandStepsNarrow"] = _f(float(t[np.isclose(t.h, 0.25)].m_band.iloc[0]), 2)
    out["SimBandStepsWide"] = _f(float(t[np.isclose(t.h, 0.5)].m_band.iloc[0]), 2)
    out["SimUnsafeShareWide"] = _f(float(t[np.isclose(t.h, 0.5)].unsafe_share.iloc[0]), 2)
    tr = truth[(truth.regime == "retry") & (truth.outcome == "disp3")].sort_values("h")
    out["SimTruthDispThreeMin"] = _f(tr.beta.min())
    out["SimTruthDispThreeMax"] = _f(tr.beta.max())
    out["SimTruthMCSEMax"] = _f_up(truth.mc_se.max(), 4)
    out["SimHinf"] = _f(h_inf, 3)
    for N, hs in h_paths.items():
        tag = {1000: "OneK", 4000: "FourK"}[N]
        out[f"SimHfinalMean{tag}"] = _f(hs[:, -1].mean(), 3)
        out[f"SimHfinalSD{tag}"] = _f(hs[:, -1].std(ddof=1), 3)
    a = s[(s.design == "adaptive") & s.estimator.isin(WCLS) & s.outcome.isin(MAIN)]
    out["SimAdaptCovMin"] = _f(a.coverage.min())
    out["SimAdaptCovMax"] = _f(a.coverage.max())
    al = s[(s.design == "adaptive_limit") & s.estimator.isin(WCLS) & s.outcome.isin(MAIN)]
    out["SimAdaptLimCovMin"] = _f(al.coverage.min())
    out["SimAdaptLimCovMax"] = _f(al.coverage.max())
    out["SimBudget"] = _f(acfg["budget"], 3)
    out["SimBatch"] = str(acfg["batch"])
    out["SimHzero"] = _f(acfg["h0"], 2)
    out.update(numbers_added(s, size, truth, h_frozen, cfgs))
    rt = [ln for ln in log if ln.startswith("total runtime")][0].split()[-1].rstrip("s")
    out["SimRuntimeMin"] = _f(float(rt) / 60, 1)
    body = ["% Generated by report.py; do not edit by hand."]
    body += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()]
    return "\n".join(body) + "\n"


def numbers_added(s, size, truth, h_frozen, cfgs):
    """Macros for the NULL, tied, frozen, sharp-threshold and moderator results."""
    out = {}
    main = MAIN
    # NULL: size of the tests of a zero effect
    z = size[(size.design == "fixed") & size.outcome.isin(main)]
    for lab, ests in (("", WCLS), ("Joint", ("modJ_none", "modJ_pred", "modJ_cf")),
                      ("NaiveAll", ("naive_all",)), ("NaiveBand", ("naive_band",))):
        q = z[z.estimator.isin(ests)]
        out[f"SimNull{lab}SizeMin"] = _f(q["size"].min())
        out[f"SimNull{lab}SizeMax"] = _f(q["size"].max())
        qb = q[q.N >= 1000]
        out[f"SimNull{lab}SizeMinBig"] = _f(qb["size"].min())
        out[f"SimNull{lab}SizeMaxBig"] = _f(qb["size"].max())
    q = z[z.estimator.str.startswith("modJ") & (z.N == 4000)]
    out["SimNullJointSizeMaxFourK"] = _f(q["size"].max())
    zr = size[(size.design == "rd") & size.outcome.isin(main)]
    for lab, e in (("Conv", "rd_conv"), ("Rob", "rd_rob")):
        q = zr[zr.estimator == e]
        out[f"SimNullRD{lab}SizeMin"] = _f(q["size"].min())
        out[f"SimNullRD{lab}SizeMax"] = _f(q["size"].max())
    dg = size[(size.design == "fixed") & (size.estimator == "wcls0") & size.outcome.isin(main)]
    out["SimNullDegenerateMax"] = _f(100 * dg.degenerate.max(), 1)
    zs = size[(size.design == "fixed") & (size.outcome == "R") & size.estimator.isin(WCLS) & (size.N == 250)]
    out["SimNullSizeSuccessSmallMax"] = _f(zs["size"].max())
    t = truth[(truth.regime == "null") & np.isclose(truth.h, 0.5)]
    out["SimNullTruthDirectWide"] = _f(float(t[t.outcome == "win0"].beta.iloc[0]))
    # tied scores
    tw = s[(s.design == "fixed") & (s.regime == "tied") & s.estimator.isin(WCLS)]
    out["SimTiedCovMin"] = _f(tw.coverage.min())
    out["SimTiedCovMax"] = _f(tw.coverage.max())
    out["SimTiedSERatioMin"] = _f(tw.se_ratio.min(), 2)
    out["SimTiedSERatioMax"] = _f(tw.se_ratio.max(), 2)
    for h, ht in ((0.25, "Narrow"), (0.75, "Wide")):
        t = truth[(truth.regime == "tied") & np.isclose(truth.h, h)]
        out[f"SimTiedBandSteps{ht}"] = _f(float(t.m_band.iloc[0]), 2)
        for k, tag in (("disp1", "DispOne"), ("disp3", "DispThree"), ("R", "Success")):
            out[f"SimTiedTruth{tag}{ht}"] = _f(float(t[t.outcome == k].beta.iloc[0]))
    for k, tag in main_tags():
        t = truth[(truth.regime == "tied_thr") & (truth.outcome == k)]
        out[f"SimTiedThr{tag}"] = _f(float(t.beta.iloc[0]))
    gap = []
    for k, tag in main_tags():
        b_band = float(truth[(truth.regime == "tied") & np.isclose(truth.h, 0.25) & (truth.outcome == k)].beta.iloc[0])
        b_thr = float(truth[(truth.regime == "tied_thr") & (truth.outcome == k)].beta.iloc[0])
        gap.append(100 * (b_band - b_thr) / b_thr)
    out["SimTiedGapPctMin"] = _f(min(gap), 0)
    out["SimTiedGapPctMax"] = _f(max(gap), 0)
    tn = s[(s.design == "fixed") & (s.regime == "tied") & (s.estimator == "naive_band") & s.outcome.isin(main)]
    out["SimTiedNaiveBandCovMax"] = _f(tn[tn.N == 4000].coverage.max(), 2)
    # frozen band
    fc = cfgs["frozen"]
    out["SimBurn"] = str(fc["burn_batches"])
    out["SimBurnSessions"] = str(fc["burn_batches"] * cfgs["adaptive"]["batch"])
    for d, lab in (("frozen", "Frozen"), ("frozen_band", "FrozenBand")):
        q = s[(s.design == d) & s.estimator.isin(WCLS) & s.outcome.isin(main)]
        out[f"Sim{lab}CovMin"] = _f(q.coverage.min())
        out[f"Sim{lab}CovMax"] = _f(q.coverage.max())
    a = s[(s.design == "frozen") & s.estimator.isin(WCLS) & s.outcome.isin(main)].set_index(
        ["N", "outcome", "estimator"]).truth
    b = s[(s.design == "frozen_band") & s.estimator.isin(WCLS) & s.outcome.isin(main)].set_index(
        ["N", "outcome", "estimator"]).truth
    out["SimFrozenGapMax"] = _f(100 * (a - b).abs().max(), 2)
    fb = s[(s.design == "frozen_band") & s.estimator.isin(WCLS) & s.outcome.isin(main)]
    out["SimFrozenTargetSDMax"] = _f(fb.truth_sd.max(), 4)
    out["SimFrozenTargetSDRatioMax"] = _f((fb.truth_sd / fb.sd).max(), 2)
    for N, hv in h_frozen.items():
        tag = {1000: "OneK", 4000: "FourK"}[N]
        out[f"SimHfrozenMean{tag}"] = _f(hv.mean(), 3)
        out[f"SimHfrozenSD{tag}"] = _f(hv.std(ddof=1), 3)
    # sharp threshold
    r = s[(s.design == "rd") & (s.regime == "retry")]
    out["SimRDhMin"] = _f(r.h_rd.min(), 2)
    out["SimRDhMax"] = _f(r.h_rd.max(), 2)
    out["SimRDClipMax"] = _f(s[s.design == "rd"].clipped.max(), 3)
    for e, lab in (("rd_conv", "Conv"), ("rd_rob", "Rob")):
        q = r[r.estimator == e]
        out[f"SimRD{lab}CovMin"] = _f(q.coverage.min())
        out[f"SimRD{lab}CovMax"] = _f(q.coverage.max())
    rn = s[(s.design == "rd") & (s.regime == "null")]
    out["SimRDhNullMin"] = _f(rn.h_rd.min(), 2)
    out["SimRDhNullMax"] = _f(rn.h_rd.max(), 2)
    for e, lab in (("rd_conv", "Conv"), ("rd_rob", "Rob")):
        q = rn[rn.estimator == e]
        out[f"SimRD{lab}CovNullMin"] = _f(q.coverage.min())
        out[f"SimRD{lab}CovNullMax"] = _f(q.coverage.max())
    for k, tag in (("disp1", "DispOne"), ("disp3", "DispThree"), ("R", "Success"), ("win0", "Direct")):
        t = truth[(truth.regime == "retry_thr") & (truth.outcome == k)]
        out[f"SimRDTarget{tag}"] = _f(float(t.beta_q0.iloc[0]))
        out[f"SimRDTargetSE{tag}"] = _f(float(t.mc_se_q0.iloc[0]), 4)
    for k, tag in main_tags():
        rc = _row(s, "rd", "retry", 4000, None, k, "rd_conv")
        rr = _row(s, "rd", "retry", 4000, None, k, "rd_rob")
        w = _row(s, "fixed", "retry", 4000, 0.5, k, "wcls_pred")
        w25 = _row(s, "fixed", "retry", 4000, 0.25, k, "wcls_pred")
        out[f"SimRDMean{tag}"] = _f(rc.mean_est)
        out[f"SimRDSDRatio{tag}"] = _f(rc.sd / w.sd, 1)
        out[f"SimRDSDRatioNarrow{tag}"] = _f(rc.sd / w25.sd, 1)
        out[f"SimRDRobSDRatio{tag}"] = _f(rr.sd / w.sd, 1)
    out["SimRDTargetMCSEMax"] = _f_up(truth[truth.regime == "retry_thr"].mc_se_q0.max(), 4)
    # moderator
    m = s[(s.design == "fixed") & (s.regime == "retry") & s.estimator.str.match(r"mod[01]_") & s.outcome.isin(main)]
    out["SimModCovMin"] = _f(m.coverage.min())
    out["SimModCovMax"] = _f(m.coverage.max())
    mb = m[m.N >= 1000]
    out["SimModCovMinBig"] = _f(mb.coverage.min())
    out["SimModCovMaxBig"] = _f(mb.coverage.max())
    md = s[(s.design == "fixed") & (s.regime == "deter") & s.estimator.str.match(r"mod[01]_") & s.outcome.isin(main)]
    out["SimModDeterCovMin"] = _f(md.coverage.min())
    out["SimModDeterCovMax"] = _f(md.coverage.max())
    for k, tag in main_tags():
        for h, ht in ((0.25, "Narrow"), (0.5, "Wide")):
            t = truth[(truth.regime == "retry") & np.isclose(truth.h, h) & (truth.outcome == k)]
            out[f"SimModInt{tag}{ht}"] = _f(float(t.beta_m0.iloc[0]))
            out[f"SimModSlope{tag}{ht}"] = _f(float(t.beta_m1.iloc[0]))
        r1 = _row(s, "fixed", "retry", 4000, 0.5, k, "mod1_pred")
        out[f"SimModSlopeSD{tag}"] = _f(r1.sd)
        out[f"SimModSlopeSDNarrow{tag}"] = _f(_row(s, "fixed", "retry", 4000, 0.25, k, "mod1_pred").sd)
        out[f"SimModSlopeMean{tag}"] = _f(r1.mean_est)
        t = truth[(truth.regime == "deter") & (truth.outcome == k)]
        out[f"SimModSlope{tag}Deter"] = _f(float(t.beta_m1.iloc[0]))
    return out


def main_tags():
    return (("disp1", "DispOne"), ("disp3", "DispThree"), ("R", "Success"))


def truth_val(truth, regime, h, k):
    t = truth[(truth.regime == regime) & np.isclose(truth.h, h) & (truth.outcome == k)]
    return float(t.beta.iloc[0])


def figure(s, raw_path, path):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.axhspan(0.93, 0.97, color=GRID, lw=0)
    ax.axhline(0.95, color=INK2, lw=1)
    Ns = (250, 1000, 4000)
    for e in WCLS:
        for h, ls in ((0.5, "-"), (0.25, ":")):
            cov = [_row(s, "fixed", "retry", N, h, "disp3", e).coverage for N in Ns]
            ax.plot(Ns, cov, ls=ls, lw=2, color=COL[e], marker=MARK[e], ms=5, mec="white", mew=1,
                    label=NAME[e] if h == 0.5 else None)
    ax.set_xscale("log")
    ax.set_xticks(Ns, [f"{N:,}" for N in Ns])
    ax.minorticks_off()
    ax.set_ylim(0.90, 0.99)
    ax.set_xlabel("sessions $N$")
    ax.set_ylabel("coverage of 95% interval")
    ax.set_title(r"(a) displacement $Y^{(1:3)}$, fixed band" "\n" r"solid $h=0.5$, dotted $h=0.25$",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = axes[1]
    raw = pd.read_parquet(raw_path)
    cells = [("retry", r"$Y^{(1:3)}$, RETRY"), ("deter", r"$Y^{(1:3)}$, DETER")]
    y = 0
    yt, yl = [], []
    for regime, lab in cells:
        d = raw[(raw.regime == regime) & (raw.N == 1000) & np.isclose(raw.h, 0.5) & (raw.outcome == "disp3")]
        tr = d.truth.iloc[0]
        for e, c in (("wcls_pred", COL["wcls_pred"]), ("naive_all", INK2)):
            v = d[d.estimator == e].est
            lo, hi = np.quantile(v, [0.025, 0.975])
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot([v.mean()], [y], marker="o", ms=6, color=c, mec="white", mew=1)
            yt.append(y)
            yl.append(f"{lab}\n{NAME[e]}")
            y -= 1
        ax.plot([tr, tr], [y + 2.4, y + 0.6], color=INK, lw=1.2)
        y -= 0.6
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_yticks(yt, yl, fontsize=7.5)
    ax.set_xlabel("estimate: mean and 2.5–97.5% range")
    ax.set_title(r"(b) $N=1{,}000$, $h=0.5$", fontsize=9, loc="left")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_tables(summary, size, truth):
    for name, body in (("table_fixed", table_fixed(summary)), ("table_other", table_other(summary)),
                       ("table_more", table_more(summary)), ("table_null", table_null(size)),
                       ("table_rd", table_rd(summary, truth)), ("table_mod", table_mod(summary))):
        with open(os.path.join(RES, f"{name}.tex"), "w") as fh:
            fh.write(body + "\n")


def write_all(summary, size, truth, h_paths, h_frozen, h_inf, R, log, cfgs):
    write_tables(summary, size, truth)
    with open(os.path.join(RES, "numbers.tex"), "w") as fh:
        fh.write(numbers(summary, size, truth, h_paths, h_frozen, h_inf, R, log, cfgs))
    figure(summary, os.path.join(OUT or HERE, "_cache", "raw_fixed.parquet"), os.path.join(RES, "fig_coverage.pdf"))


def read_result(name):
    """A committed summary; the setting "null" is a label, not a missing value."""
    return pd.read_csv(os.path.join(RES, name), keep_default_na=False, na_values=[""])


if __name__ == "__main__":
    # Redraw the tables from the committed summaries (stored to five decimals, so a number on a
    # rounding boundary can differ in its last digit from the run's own tables), and the figure
    # from the cached replications if they are present.
    s = read_result("summary.csv")
    write_tables(s, read_result("size_null.csv"), read_result("truth.csv"))
    raw = os.path.join(OUT or HERE, "_cache", "raw_fixed.parquet")
    if os.path.exists(raw):
        figure(s, raw, os.path.join(RES, "fig_coverage.pdf"))
