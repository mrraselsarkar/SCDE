"""Figures of the revised manuscript, in the user's paper figure style
(paper_style.py: Times serif, one 9 pt text size, black text, proposed method red,
strongest baseline blue, hatched bars, frameless legend below, Elsevier width).

Reads results/analysis/*.json and writes manuscript/fig/fig_r_*.pdf (+ .png preview).
Plotting is CPU work on small arrays (gpu-compute rule 3).

Usage: python make_figures.py [names...]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paper_style as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "results", "analysis")
FIG = os.path.join(HERE, "..", "manuscript", "fig")
W = ps.TEXT_WIDTH["elsevier"]
DS = ["synthetic", "CPS_Triton", "CPS_Poseidon", "OSS_Ceto"]
SHORT = {"synthetic": "Synthetic", "CPS_Triton": "Triton", "CPS_Poseidon": "Poseidon", "OSS_Ceto": "Ceto"}
BASE = ["RawDistance", "IsolationForest", "OneClassSVM", "Autoencoder", "NBM linear", "DLinear AD",
        "PatchTST AD", "LSTM-AE", "cLSTM-AE"]
ps.apply(9.0)


def J(name):
    p = os.path.join(AN, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _err(ax, x, y, e):
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor="black", elinewidth=0.7, capsize=1.8, zorder=4)


def bars(ax, cats, series, errs, colors, hatches, rotate=0):
    ps.grouped_bars(ax, cats, series, colors=colors, hatches=hatches, rotate=rotate)
    k = len(series)
    w = 0.72 / k
    x = np.arange(len(cats))
    for i, e in enumerate(errs.values()):
        _err(ax, x + (i - (k - 1) / 2) * w, list(series.values())[i], e)


# ------------------------------------------------------------------ main bars
def fig_main():
    r = J("main")
    ds = [d for d in DS if f"{d}|SCDE" in r["agg"]]
    agg = r["agg"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75))
    for i, (me, lab) in enumerate((("auroc", "AUROC"), ("aupr", "AUPR"))):
        strongest = {d: max(BASE, key=lambda b: agg.get(f"{d}|{b}", {me: (-1, 0)})[me][0]) for d in ds}
        ser = {"SCDE": [agg[f"{d}|SCDE"][me][0] for d in ds],
               "SCDE-fixed": [agg[f"{d}|SCDE-fixed"][me][0] for d in ds],
               "Strongest baseline": [agg[f"{d}|{strongest[d]}"][me][0] for d in ds]}
        err = {k: [agg[f"{d}|{n}"][me][1] for d in ds] for k, n in
               (("SCDE", "SCDE"), ("SCDE-fixed", "SCDE-fixed"))}
        err["Strongest baseline"] = [agg[f"{d}|{strongest[d]}"][me][1] for d in ds]
        bars(axes[i], [SHORT[d] for d in ds], ser, err, [ps.RED, ps.LIGHT_RED, ps.BLUE],
             [ps.HATCHES[0], ps.HATCHES[1], ps.HATCHES[2]])
        lo = min(min(v) for v in ser.values())
        axes[i].set_ylim(max(0, lo - 0.12), 1.0)
        axes[i].set_ylabel(lab)
        ps.panel_title(axes[i], i, lab)
    fig.subplots_adjust(wspace=0.28)
    ps.bottom_legend(fig, axes, y=0.0)
    ps.save(fig, os.path.join(FIG, "fig_r_main"))


# ------------------------------------------------------------- effect sizes
def fig_effects():
    r = J("main")
    eff = r["effects"]
    ds = [d for d in DS if any(k.startswith(d + "|") for k in eff)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    for i, (me, lab) in enumerate((("auroc", r"$\Delta$AUROC"), ("aupr", r"$\Delta$AUPR"))):
        ax = axes[i]
        for j, (sel, col, mk, name) in enumerate(((f"strongest_{me}", ps.RED, "o", "SCDE minus strongest baseline"),
                                                    ("cLSTM-AE", ps.BLUE, "s", "SCDE minus cLSTM-AE"))):
            xs, ys, lo, hi = [], [], [], []
            for k, d in enumerate(ds):
                cand = [v for kk, v in eff.items() if kk.startswith(d + "|") and
                        (v.get(sel) if sel.startswith("strongest") else kk.endswith("|" + sel))]
                if not cand:
                    continue
                v = cand[0]
                xs.append(k + (j - 0.5) * 0.25)
                ys.append(v[f"d_{me}"])
                lo.append(v[f"d_{me}"] - v[f"d_{me}_ci"][0])
                hi.append(v[f"d_{me}_ci"][1] - v[f"d_{me}"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, color=col, ms=4.5, elinewidth=1.0, capsize=2.2,
                        label=name, zorder=4)
        ps.reference_line(ax, 0.0, "No difference")
        ax.set_xticks(range(len(ds)))
        ax.set_xticklabels([SHORT[d] for d in ds])
        ax.set_xlim(-0.6, len(ds) - 0.4)
        ax.set_ylabel(lab)
        ps.panel_title(ax, i, lab + " with 95% CI")
    fig.subplots_adjust(wspace=0.3)
    ps.bottom_legend(fig, axes, y=0.0)
    ps.save(fig, os.path.join(FIG, "fig_r_effects"))


# --------------------------------------------------------- K sensitivity
def fig_k():
    r = J("main")
    agg = r["agg"]
    ds = [d for d in DS if f"{d}|view:cd1" in agg]
    Ks = [1, 2, 4, 6]
    cols = [ps.RED, ps.BLUE] + ps.EXTRA
    marks = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    for i, (me, lab) in enumerate((("auroc", "AUROC"), ("aupr", "AUPR"))):
        for j, d in enumerate(ds):
            y = [agg[f"{d}|view:cd{K}" if K < 6 else f"{d}|SCDE-cd6"][me][0] for K in Ks]
            axes[i].plot(Ks, y, marker=marks[j], color=cols[j], lw=1.2, ms=4, label=SHORT[d])
        axes[i].set_xticks(Ks)
        axes[i].set_xlabel("Mixture components $K$")
        axes[i].set_ylabel(lab)
        ps.panel_title(axes[i], i, f"{lab} of cd$K$ alone")
    fig.subplots_adjust(wspace=0.3)
    ps.bottom_legend(fig, axes, y=-0.06)
    ps.save(fig, os.path.join(FIG, "fig_r_ksens"))


# --------------------------------------------------- training size and width
def fig_sens():
    r = J("sens")
    if r is None:
        return
    cols = [ps.RED, ps.BLUE] + ps.EXTRA
    marks = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    for j, d in enumerate(DS):
        xs, ys = [], []
        for f, key in ((10, "frac0.1"), (25, "frac0.25"), (50, "frac0.5"), (100, "main")):
            a = r.get(f"{d}|{key}")
            if a:
                xs.append(f)
                ys.append(a["SCDE-fixed"]["auroc"][0])
        if xs:
            axes[0].plot(xs, ys, marker=marks[j], color=cols[j], lw=1.2, ms=4, label=SHORT[d])
        xs, ys = [], []
        for dz, key in ((32, "d32"), (64, "main"), (128, "d128")):
            a = r.get(f"{d}|{key}")
            if a:
                xs.append(dz)
                ys.append(a["SCDE-fixed"]["auroc"][0])
        if xs:
            axes[1].plot(xs, ys, marker=marks[j], color=cols[j], lw=1.2, ms=4, label=SHORT[d])
    axes[0].set_xscale("log")
    axes[0].set_xticks([10, 25, 50, 100])
    axes[0].set_xticklabels(["10", "25", "50", "100"])
    axes[0].set_xlabel("Training windows used (%)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([32, 64, 128])
    axes[1].set_xticklabels(["32", "64", "128"])
    axes[1].set_xlabel("Embedding width $d$")
    for i, t in enumerate(("Size of the training set", "Width of the projection")):
        axes[i].set_ylabel("AUROC")
        ps.panel_title(axes[i], i, t)
        axes[i].minorticks_off()
    fig.subplots_adjust(wspace=0.3)
    ps.bottom_legend(fig, axes, y=-0.06)
    ps.save(fig, os.path.join(FIG, "fig_r_sens"))


# ------------------------------------------------------------------ ladder
def fig_ladder():
    r = J("ladder")
    if r is None:
        return
    ships = [d for d in DS[1:] if f"{d}|L0" in r]
    Ls = ["L0", "L1", "L2", "L3", "L4"]
    fig, axes = plt.subplots(1, len(ships), figsize=(W, 2.5), squeeze=False)
    axes = axes[0]
    for i, d in enumerate(ships):
        ax = axes[i]
        for name, col, mk, lab in (("SCDE-fixed", ps.RED, "o", "SCDE-fixed"),
                                   ("Autoencoder", ps.BLUE, "s", "Autoencoder"),
                                   ("OneClassSVM", ps.LIGHT_BLUE, "^", "OneClassSVM")):
            xs = [k for k, L in enumerate(Ls) if f"{d}|{L}" in r]
            ys = [r[f"{d}|{Ls[k]}"][name]["auroc"][0] for k in xs]
            ax.plot(xs, ys, marker=mk, color=col, lw=1.2, ms=4, label=lab)
        ax.set_xticks(range(len(Ls)))
        ax.set_xticklabels(Ls)
        ax.set_xlabel("Protocol step")
        if i == 0:
            ax.set_ylabel("AUROC")
        ps.panel_title(ax, i, SHORT[d])
    fig.subplots_adjust(wspace=0.32)
    ps.bottom_legend(fig, axes, y=-0.06)
    ps.save(fig, os.path.join(FIG, "fig_r_ladder"))


# ------------------------------------------------------------------ context
def fig_context():
    r = J("context")
    if r is None:
        return
    ds = [d for d in DS if d in r]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75))
    for i, (me, lab) in enumerate((("auroc", "AUROC"), ("aupr", "AUPR"))):
        names = [("SCDE-fixed", "SCDE-fixed"), ("SCDE-fixed-uncond", "SCDE-fixed without covariates"),
                 ("cLSTM-AE", "cLSTM-AE"), ("LSTM-AE", "LSTM-AE")]
        ser = {lab_: [r[d][n_][me][0] for d in ds] for n_, lab_ in names}
        err = {lab_: [r[d][n_][me][1] for d in ds] for n_, lab_ in names}
        bars(axes[i], [SHORT[d] for d in ds], ser, err, [ps.RED, ps.LIGHT_RED, ps.BLUE, ps.LIGHT_BLUE],
             ps.HATCHES[:4])
        axes[i].set_ylabel(lab)
        axes[i].set_ylim(0, 1.0)
        ps.panel_title(axes[i], i, lab + " on context faults")
    fig.subplots_adjust(wspace=0.28)
    ps.bottom_legend(fig, axes, ncol=2, y=0.0)
    ps.save(fig, os.path.join(FIG, "fig_r_context"))


# ------------------------------------------------------- missing covariates
def fig_missing():
    """False-alarm rate at the clean calibration threshold, mean over four datasets
    and runs 0-2: (a) values missing at random, (b) weather outages, (c) drift."""
    r = J("missing_summary")
    if r is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.5))
    F = lambda key, m: 100 * r[key][m]["far"]
    series = (("marg", "cd6", ps.RED, "o", "-", 1.3, "cd6, marginalized"),
              ("median", "cd6", ps.LIGHT_RED, "s", "-", 1.2, "cd6, median"),
              ("locf", "cd6", ps.EXTRA[0], "^", "-", 1.2, "cd6, last value"),
              ("median", "cLSTM-AE", ps.BLUE, "D", "-", 1.1, "cLSTM-AE, median"))
    qs = [0.0, 0.1, 0.3, 0.5]
    Ls = [12, 72, 288, 864]
    ps.reference_line(axes[0], 5.0, "Nominal level")
    for how, m, col, mk, ls, lw, lab in series:
        axes[0].plot([100 * q for q in qs], [F("clean", m)] + [F(f"mcar_{q}|{how}", m) for q in qs[1:]],
                     marker=mk, color=col, ls=ls, lw=lw, ms=4, label=lab)
        axes[1].plot(Ls, [F(f"outage_{L}|{how}", m) for L in Ls], marker=mk, color=col, ls=ls, lw=lw, ms=4)
    ds_ = [0.0, 0.5, 1.0, 2.0]
    for m, col, mk, lw in (("cd6", ps.RED, "o", 1.3), ("cLSTM-AE", ps.BLUE, "D", 1.1)):
        axes[2].plot(ds_, [F("clean", m)] + [F(f"drift_speed_{x}|none", m) for x in ds_[1:]],
                     marker=mk, color=col, lw=lw, ms=4)
    axes[2].plot(ds_, [F("clean", "SCDE-fixed")] + [F(f"drift_speed_{x}|none", "SCDE-fixed") for x in ds_[1:]],
                 marker="v", color=ps.EXTRA[1], lw=1.1, ms=4, label="SCDE-fixed")
    for ax in axes[1:]:
        ps.reference_line(ax, 5.0)
    axes[1].set_xscale("log")
    axes[1].set_xticks(Ls)
    axes[1].set_xticklabels(["1 h", "6 h", "1 d", "3 d"])
    axes[1].minorticks_off()
    axes[0].set_xlabel("Missing covariate values (%)")
    axes[1].set_xlabel("Length of each weather outage")
    axes[2].set_xlabel("Final drift (SD)")
    for i, t in enumerate(("Values missing at random", "Weather outages", "Speed drift")):
        axes[i].set_ylabel("False alarm rate (%)")
        ps.panel_title(axes[i], i, t)
    fig.subplots_adjust(wspace=0.42)
    ps.bottom_legend(fig, axes, ncol=3, y=-0.06)
    ps.save(fig, os.path.join(FIG, "fig_r_missing"))


# ------------------------------------------------------------ fault types
def fig_types():
    r = J("kinds")
    if r is None:
        return
    kinds = ["step", "ramp", "drift", "variance", "stuck"]
    P = r["pooled"]
    series = {"SCDE": [P["SCDE"][k] for k in kinds], "Autoencoder": [P["Autoencoder"][k] for k in kinds],
              "cLSTM-AE": [P["cLSTM-AE"][k] for k in kinds]}
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
    ps.grouped_bars(ax, [k.capitalize() for k in kinds], series, colors=[ps.RED, ps.BLUE, ps.LIGHT_BLUE],
                    hatches=["///", "...", "xxx"], rotate=0)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.0)
    ps.reference_line(ax, 0.5, label="Chance level")
    ps.bottom_legend(fig, [ax], ncol=2, y=0.04)
    ps.save(fig, os.path.join(FIG, "fig_r_types"))


ALL = {"main": fig_main, "effects": fig_effects, "k": fig_k, "sens": fig_sens, "ladder": fig_ladder,
       "context": fig_context, "missing": fig_missing, "types": fig_types}

if __name__ == "__main__":
    for nm in (sys.argv[1:] or ALL):
        try:
            ALL[nm]()
            print("ok", nm)
        except Exception as e:  # report and go on with the other figures
            print("FAILED", nm, repr(e))
