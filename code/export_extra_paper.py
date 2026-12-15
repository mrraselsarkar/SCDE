"""Tables of the additional-dataset study (paper Section "Additional Datasets").

Datasets: DataBio ship 1, ARC Gloria and the MEF test bench (results/extra_ds, exp_extra_ds.py) and the
Ro-Ro ferry (results/extra_ds2, exp_extra_ds.py --out ../results/extra_ds2).
  * SCDE-LODO uses the configuration chosen on the paper's four main datasets for every additional dataset;
  * CIs are paired circular block bootstraps (B = 1000, 288-window blocks); the non-circular version of
    metrics_gpu.paired_delta_ci is computed as a check;
  * win: mean AUROC and mean AUPR above those of every baseline and the lower bound of the 95% CI of the
    AUROC difference to the strongest baseline (by mean AUROC) above 0; loss: upper bound below 0; else tie.
Inputs: results/analysis/extra_ds.json (analyze_extra_ds.py), results/extra_ds/*.npz,
        results/analysis/extra_ds2.json (analyze_extra_ds2.py), data/extra/*_meta.json.
Outputs: results/analysis/extra_paper.json, manuscript/tables/extra_data.tex, manuscript/tables/extra.tex.
GPU: circular bootstraps (sens_extra_ds_ci.delta_ci). CPU: metrics (sklearn), file I/O, LaTeX writing.
Usage: python export_extra_paper.py [tex]   (tex: rewrite the tables from the saved JSON)
"""
import json
import os

import numpy as np

import analyze as A
import metrics_gpu as M
from gpu import env_info
from sens_extra_ds_ci import delta_ci, idx_circ, run_level

R1 = ["DB_Ship1", "ARC_Gloria", "MEF"]
R2 = "RoRo_Ferry_1min"
ORDER = R1 + [R2]
NICE = {"DB_Ship1": "DataBio ship 1", "ARC_Gloria": "ARC Gloria", "MEF": "MEF test bench", R2: "Ro-Ro ferry"}
VARIANTS = ["SCDE", "SCDE-fixed", "SCDE-LODO"]
METHODS = A.BASELINES + VARIANTS
ROOT = os.path.join(A.RES, "..")
TAB = os.path.join(ROOT, "manuscript", "tables")


def verdict(agg, v, ci):
    ok = all(agg[v][m][0] > max(agg[b][m][0] for b in A.BASELINES) for m in ("auroc", "aupr"))
    return "win" if ok and ci[0] > 0 else "loss" if ci[1] < 0 else "tie"


def round1(ds, ex, lodo4):
    runs = {k: v for k, v in A.load("extra_ds").items() if k[0] == ds}
    per, data_runs = {}, {}
    for key in sorted(runs, key=lambda k: k[1]):
        z, meta = runs[key]
        r = key[1]
        sel = ex["selected"][f"{ds}|{r}"]
        S = A.test_scores(z, ds, sel, lodo4)
        Sc = A.test_scores(z, ds, sel, lodo4, part="cal")
        k = A.keep(z, "test")
        y, t = z["y|test"][k], z["t|test"][k]
        per[r] = M.all_metrics(y, S["SCDE-LODO"][k], t) | {
            f"op_{a}": b for a, b in A.calib_point(Sc["SCDE-LODO"], S["SCDE-LODO"], z, meta["faults"]).items()}
        data_runs[r] = (y, {n: S[n][k] for n in METHODS})
    agg = {m: {me: tuple(v) for me, v in ex["agg"][f"{ds}|{m}"].items() if me != "n"} for m in METHODS if m != "SCDE-LODO"}
    agg["SCDE-LODO"] = {me: (float(np.nanmean([p[me] for p in per.values()])), float(np.nanstd([p[me] for p in per.values()])))
                        for me in next(iter(per.values()))}
    return agg, data_runs, ex["counts"][ds]


def main():
    ex = json.load(open(os.path.join(A.RES, "analysis", "extra_ds.json")))
    ex2 = json.load(open(os.path.join(A.RES, "analysis", "extra_ds2.json")))
    lodo4 = ex2["lodo"]                                   # chosen on the paper's four main datasets
    assert all(ex["lodo"][d] == lodo4 for d in R1), (ex["lodo"], lodo4)
    out = {"lodo_pool": ex2["lodo_pool"], "lodo_config": lodo4, "datasets": {}}

    for ds in ORDER:
        if ds == R2:
            agg = {m: {me: tuple(v) for me, v in ex2["agg"][f"{ds}|{m}"].items() if me != "n"} for m in METHODS}
            counts = ex2["counts"][ds]
        else:
            agg, data_runs, counts = round1(ds, ex, lodo4)
        st = max(A.BASELINES, key=lambda b: agg[b]["auroc"][0])
        st_pr = max(A.BASELINES, key=lambda b: agg[b]["aupr"][0])
        eff = {}
        for v in VARIANTS:
            if ds == R2:
                e = ex2["effects"][f"{ds}|{v}|{st}"]
                eff[v] = {"d_auroc": e["run_level"]["auroc"]["mean"], "d_aupr": e["run_level"]["aupr"]["mean"],
                          "auroc_ci": e["circ"]["auroc_ci"], "aupr_ci": e["circ"]["aupr_ci"],
                          "wins_auroc": e["run_level"]["auroc"]["wins"], "wins_aupr": e["run_level"]["aupr"]["wins"],
                          "t_ci_auroc": e["run_level"]["auroc"]["t_ci"], "auroc_ci_noncircular": e["d_auroc_ci"]}
            else:
                data = [(data_runs[r][0], data_runs[r][1][v], data_runs[r][1][st]) for r in sorted(data_runs)]
                c, rl = delta_ci(data, idx_circ, 288, B=1000, seed=0), run_level(data)
                nc = M.paired_delta_ci(data, B=1000)["d_auroc_ci"]
                eff[v] = {"d_auroc": rl["auroc"]["mean"], "d_aupr": rl["aupr"]["mean"],
                          "auroc_ci": c["auroc_ci"], "aupr_ci": c["aupr_ci"],
                          "wins_auroc": rl["auroc"]["wins"], "wins_aupr": rl["aupr"]["wins"],
                          "t_ci_auroc": rl["auroc"]["t_ci"], "auroc_ci_noncircular": nc}
            eff[v]["verdict"] = verdict(agg, v, eff[v]["auroc_ci"])
            eff[v]["verdict_noncircular"] = verdict(agg, v, eff[v]["auroc_ci_noncircular"])
        out["datasets"][ds] = {"strongest_auroc": st, "strongest_aupr": st_pr, "counts": counts,
                               "agg": {m: agg[m] for m in METHODS}, "effects": eff}
        print(ds, st, {v: (round(eff[v]["d_auroc"], 3), [round(x, 3) for x in eff[v]["auroc_ci"]], eff[v]["verdict"],
                           eff[v]["verdict_noncircular"]) for v in VARIANTS}, flush=True)
    out["env"] = env_info()
    json.dump(out, open(os.path.join(A.RES, "analysis", "extra_paper.json"), "w"), indent=1, default=float)
    write_tex(out)


def f3(x):
    s = f"{x:.3f}"
    if s == "-0.000":                     # a bound that rounds to zero keeps its sign and value visible
        s = f"{x:.4f}"
    return s.replace("-", "$-$")


def ci(c):
    return f"[{f3(c[0])}, {f3(c[1])}]"


def write_tex(out):
    os.makedirs(TAB, exist_ok=True)
    meta = {d: json.load(open(os.path.join(ROOT, "data", "extra", f"{d}_meta.json"))) for d in R1}
    D_p = {d: (meta[d]["D"], meta[d]["p"]) for d in R1} | {R2: (5, 6)}
    step = {"DB_Ship1": "5\\,min", "ARC_Gloria": "5\\,min", "MEF": "1.5\\,s", R2: "1\\,min"}
    faults = {d: "Injected" for d in ORDER} | {"MEF": "Real"}
    T = ["% Generated by code/export_extra_paper.py; do not edit by hand.",
         "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrlrrrl@{}}", "\\toprule",
         "Dataset & $D$ & $p$ & Step & Train & Test & Faulty & Faults\\\\", "\\midrule"]
    for d in ORDER:
        c = json.load(open(os.path.join(A.RES, "extra_ds2" if d == R2 else "extra_ds", f"{d}_run0.json")))["counts"]
        scored = c["test"] - c.get("test_ambiguous", 0)          # ambiguous windows are excluded from all metrics
        T.append(f"{NICE[d]} & {D_p[d][0]} & {D_p[d][1]} & {step[d]} & {c['train']:,} & {scored:,} & "
                 f"{100 * c['test_fault_windows'] / scored:.1f}\\% & {faults[d]}\\\\")
    T += ["\\bottomrule", "\\end{tabular*}", ""]
    open(os.path.join(TAB, "extra_data.tex"), "w", encoding="utf-8").write("\n".join(T))

    V = {"win": "W", "tie": "T", "loss": "L"}
    T = ["% Generated by code/export_extra_paper.py; do not edit by hand.",
         "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{AUROC} & \\multicolumn{2}{c}{$\\Delta$AUROC [95\\% CI]} & & \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
         "Dataset & Strongest baseline & Baseline & SCDE & SCDE-LODO & SCDE & SCDE-LODO & AUPR best baseline / SCDE & Verdict\\\\",
         "\\midrule"]
    for d in ORDER:
        o = out["datasets"][d]
        a, e, st = o["agg"], o["effects"], o["strongest_auroc"]
        bold = lambda v, s: f"\\textbf{{{s}}}" if e[v]["verdict"] == "win" else s
        T.append(f"{NICE[d]} & {st} & {a[st]['auroc'][0]:.3f} & {a['SCDE']['auroc'][0]:.3f} & {a['SCDE-LODO']['auroc'][0]:.3f} & "
                 f"{bold('SCDE', f3(e['SCDE']['d_auroc']) + ' ' + ci(e['SCDE']['auroc_ci']))} & "
                 f"{bold('SCDE-LODO', f3(e['SCDE-LODO']['d_auroc']) + ' ' + ci(e['SCDE-LODO']['auroc_ci']))} & "
                 f"{max(a[b]['aupr'][0] for b in A.BASELINES):.3f} / {a['SCDE']['aupr'][0]:.3f} & "
                 f"{V[e['SCDE']['verdict']]}\\,/\\,{V[e['SCDE-fixed']['verdict']]}\\,/\\,{V[e['SCDE-LODO']['verdict']]}\\\\")
    T += ["\\bottomrule", "\\end{tabular*}", ""]
    open(os.path.join(TAB, "extra.tex"), "w", encoding="utf-8").write("\n".join(T))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["tex"]:          # rewrite the tables from the saved JSON, no recomputation
        write_tex(json.load(open(os.path.join(A.RES, "analysis", "extra_paper.json"))))
    else:
        print(env_info(), flush=True)
        main()
