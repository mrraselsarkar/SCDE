"""LaTeX table bodies of the manuscript, written from results/analysis/*.json
to manuscript/tables/*.tex (tabular environments only; captions stay in the
manuscript). Numbers: mean over runs, with the SD over runs where given.

Usage: python make_tables.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "results", "analysis")
TAB = os.path.join(HERE, "..", "manuscript", "tables")
os.makedirs(TAB, exist_ok=True)
DS = ["synthetic", "CPS_Triton", "CPS_Poseidon", "OSS_Ceto"]
SHORT = {"synthetic": "Synthetic", "CPS_Triton": "Triton", "CPS_Poseidon": "Poseidon", "OSS_Ceto": "Ceto"}
BASE = ["RawDistance", "IsolationForest", "OneClassSVM", "Autoencoder", "NBM linear", "DLinear AD",
        "PatchTST AD", "LSTM-AE", "cLSTM-AE"]
SCDE = ["SCDE", "SCDE-LODO", "SCDE-fixed"]


def J(name):
    p = os.path.join(AN, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def write(name, s):
    open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8").write(s)
    print("wrote", name)


def f3(x):
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"


def ms(m, s, bold=False):
    t = f"{m:.3f}$\\pm${s:.3f}"
    return f"\\textbf{{{m:.3f}}}$\\pm${s:.3f}" if bold else t


# ------------------------------------------------------------------ main
def main_table(metrics=(("auroc", "AUROC"), ("aupr", "AUPR")), name="main_auc"):
    r = J("main")
    agg = r["agg"]
    ds = [d for d in DS if f"{d}|SCDE" in agg]
    meths = BASE + SCDE
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "c" * (len(ds) * len(metrics)) + "@{}}",
             "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{{len(metrics)}}}{{c}}{{{SHORT[d]}}}" for d in ds) + "\\\\",
             "".join(f"\\cmidrule(lr){{{2 + i * len(metrics)}-{1 + (i + 1) * len(metrics)}}}" for i in range(len(ds))),
             "Method & " + " & ".join(lab for _ in ds for _, lab in metrics) + "\\\\", "\\midrule"]
    best = {}
    for d in ds:
        for me, _ in metrics:
            vals = {m: agg[f"{d}|{m}"][me][0] for m in meths if f"{d}|{m}" in agg}
            best[(d, me)] = max(vals.values())
    for m in meths:
        if m == SCDE[0]:
            lines.append("\\midrule")
        cells = []
        for d in ds:
            for me, _ in metrics:
                a = agg.get(f"{d}|{m}")
                if a is None:
                    cells.append("--")
                else:
                    cells.append(ms(a[me][0], a[me][1], abs(a[me][0] - best[(d, me)]) < 5e-4))
        lines.append(f"{m} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write(name, "\n".join(lines) + "\n")


# ------------------------------------------------------------ ranks/tests
def tests_table():
    r = J("main")
    t = r["tests"]
    lab = {"auroc": "AUROC", "aupr": "AUPR", "best_f1": "Best F1", "event_f1": "Event F1", "pa_f1": "PA F1"}
    lines = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
             "Metric & $\\chi^2_F$ & $p$ & $F_F$ & $p$ & Rank SCDE & Best other rank\\\\", "\\midrule"]
    for me in ("auroc", "aupr", "best_f1", "event_f1", "pa_f1"):
        if me not in t:
            continue
        x = t[me]
        mr = dict(zip(x["methods"], x["mean_rank"]))
        others = {k: v for k, v in mr.items() if k != "SCDE"}
        bo = min(others, key=others.get)
        p1 = f"{x['p_chi2']:.3f}" if x["p_chi2"] >= 0.001 else "$<$0.001"
        p2 = f"{x['p_F']:.3f}" if x["p_F"] >= 0.001 else "$<$0.001"
        lines.append(f"{lab[me]} & {x['chi2']:.1f} & {p1} & {x['F']:.2f} & {p2} & {mr['SCDE']:.2f} & "
                     f"{others[bo]:.2f} ({bo})\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tests", "\n".join(lines) + "\n")
    return t


def effects_table():
    r = J("main")
    eff = r["effects"]
    lines = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
             "Dataset & Baseline & $\\Delta$AUROC [95\\% CI] & $\\Delta$AUPR [95\\% CI] & Runs won\\\\", "\\midrule"]
    def sg(x):                            # signed value with a typographic minus
        s = f"{x:+.3f}"
        return (f"{x:+.4f}" if s == "-0.000" else s).replace("-", "$-$")

    for d in DS:
        rows = [(k.split("|")[1], v) for k, v in eff.items() if k.startswith(d + "|")]
        rows.sort(key=lambda kv: (not kv[1]["strongest_auroc"], not kv[1]["strongest_aupr"], kv[0]))
        for i, (b, v) in enumerate(rows):
            tag = "$^{a}$" if v["strongest_auroc"] else ""
            tag += "$^{p}$" if v["strongest_aupr"] else ""
            lines.append(f"{SHORT[d] if i == 0 else ''} & {b}{tag} & {sg(v['d_auroc'])} [{sg(v['d_auroc_ci'][0])}, "
                         f"{sg(v['d_auroc_ci'][1])}] & {sg(v['d_aupr'])} [{sg(v['d_aupr_ci'][0])}, "
                         f"{sg(v['d_aupr_ci'][1])}] & {v['wins_auroc']}/{v['n_runs']}, {v['wins_aupr']}/{v['n_runs']}\\\\")
        if rows:
            lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    write("effects", "\n".join(lines) + "\n")


# ------------------------------------------------------- operating point
def op_table():
    r = J("main")
    agg = r["agg"]
    ds = [d for d in DS if f"{d}|SCDE" in agg]
    meths = ["SCDE", "SCDE-fixed", "OneClassSVM", "Autoencoder", "LSTM-AE", "cLSTM-AE", "NBM linear"]
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "ccc" * len(ds) + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SHORT[d]}}}" for d in ds) + "\\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ds))),
             "Method & " + " & ".join("FAR & Events & Delay" for _ in ds) + "\\\\", "\\midrule"]
    for m in meths:
        cells = []
        for d in ds:
            a = agg.get(f"{d}|{m}")
            if a is None or "op_far" not in a:
                cells += ["--"] * 3
                continue
            cells += [f"{100 * a['op_far'][0]:.1f}", f"{100 * a['op_event_recall'][0]:.0f}",
                      f"{a['op_delay_median'][0]:.0f}"]
        lines.append(f"{m} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("oppoint", "\n".join(lines) + "\n")


# ------------------------------------------------------ selection table
def selection_table():
    r = J("main")
    sel = r["selected"]
    lodo = r["lodo"]

    def fmt(w):
        order = ["cd1", "cd2", "cd4", "cd6", "hae", "ae", "cae", "knn", "ocsvm"]
        nm = {"hae": "hAE", "ae": "AE", "cae": "cAE", "knn": "kNN", "ocsvm": "OCSVM"}
        return ", ".join(nm.get(k, k) + ("" if w[k] == 1 else f"\\,({w[k]:g})") for k in order if k in w)

    sub = {"synthetic": "cd4\\,(0.5), cd6\\,(2), OCSVM\\,(2)", "CPS_Triton": "cd2",
           "CPS_Poseidon": "cd6\\,(0.5), cAE\\,(2), cAEe", "OSS_Ceto": "cd6\\,(2), AE\\,(0.5), hAE\\,(0.5)"}
    P = ">{\\raggedright\\arraybackslash}p{1.95cm}"
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + P * 7 + "@{}}", "\\toprule",
             "Dataset & Hand-chosen & Run 0 & Run 1 & Run 2 & Run 3 & Run 4 & LODO\\\\", "\\midrule"]
    for d in DS:
        runs = dict(sorted([(int(k.split("|")[1]), v) for k, v in sel.items() if k.split("|")[0] == d]))
        if not runs:
            continue
        cells = [sub[d]] + [fmt(runs[i]) if i in runs else "--" for i in range(5)] + [fmt(lodo[d]) if d in lodo else "--"]
        lines.append(f"{SHORT[d]} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("selection", "\n".join(lines) + "\n")


# ------------------------------------------------------------ encoder
def encoder_table():
    r = J("encoder")
    if r is None:
        return
    ret, det = r["retention"], r["detection"]
    nm = {"rp": "Random projection", "pca": "PCA", "ae": "MLP autoencoder"}
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc@{}}", "\\toprule",
             " & & \\multicolumn{2}{c}{Retention} & \\multicolumn{2}{c}{cd6 alone} & \\multicolumn{2}{c}{SCDE-fixed}\\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
             "Dataset & Encoder & Distance $\\rho$ & Linear $R^2$ & AUROC & AUPR & AUROC & AUPR\\\\", "\\midrule"]
    for d in DS:
        rows = []
        for k in ("rp", "pca", "ae"):
            rt = ret.get(f"{d}|{k}")
            dd = det.get(f"{d}|{k}", {})
            if rt is None or "SCDE-fixed" not in dd or "cd6" not in dd:
                continue
            rows.append((k, rt, dd))
        top = {(m, me): max(dd[m][me][0] for _, _, dd in rows) for m in ("cd6", "SCDE-fixed") for me in ("auroc", "aupr")}
        for i, (k, rt, dd) in enumerate(rows):
            cells = [ms(dd[m][me][0], dd[m][me][1], abs(dd[m][me][0] - top[(m, me)]) < 5e-4)
                     for m in ("cd6", "SCDE-fixed") for me in ("auroc", "aupr")]
            lines.append(f"{SHORT[d] if i == 0 else ''} & {nm[k]} & {rt['dist_spearman']:.3f} & {rt['linear_r2']:.3f} & "
                         + " & ".join(cells) + "\\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular*}")
    write("encoder", "\n".join(lines) + "\n")


def encseed_table():
    r = J("encseed")
    if r is None:
        return
    lines = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
             "Dataset & Seeds & AUROC & AUROC range & AUPR & AUPR range\\\\", "\\midrule"]
    for d in DS:
        if d not in r:
            continue
        a = r[d]["SCDE-fixed"]
        ra, rp = r[d]["_raw_auroc"]["SCDE-fixed"], r[d]["_raw_aupr"]["SCDE-fixed"]
        lines.append(f"{SHORT[d]} & {a['auroc'][2]} & {ms(a['auroc'][0], a['auroc'][1])} & {min(ra):.3f}--{max(ra):.3f} & "
                     f"{ms(a['aupr'][0], a['aupr'][1])} & {min(rp):.3f}--{max(rp):.3f}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("encseed", "\n".join(lines) + "\n")


# --------------------------------------------------------- conditioning
def conditioning_table():
    m = J("main")
    c = J("context")
    agg = m["agg"]
    rows = [("SCDE-cd6", "cd6", True), ("view:cd6_uncond", "cd6_uncond", False),
            ("SCDE-fixed", "SCDE-fixed", True), ("SCDE-fixed-uncond", "SCDE-fixed-uncond", False),
            ("NBM linear", "NBM linear", True), ("cLSTM-AE", "cLSTM-AE", True), ("LSTM-AE", "LSTM-AE", False),
            ("Autoencoder", "Autoencoder", False)]
    lab = {"SCDE-cd6": "cd6", "view:cd6_uncond": "cd6 without covariates", "SCDE-fixed-uncond": "SCDE-fixed without covariates"}
    ds = [d for d in DS if f"{d}|SCDE" in agg]
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lc" + "ccc" * len(ds) + "@{}}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SHORT[d]}}}" for d in ds) + "\\\\",
             "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(ds))),
             "Detector & Covariates & " + " & ".join("Standard & Swap & Load" for _ in ds) + "\\\\", "\\midrule"]
    vals = {}
    for key, ckey, cond in rows:
        for d in ds:
            a = agg.get(f"{d}|{key}")
            b = (c or {}).get(d, {}).get(ckey, {})
            vals[(key, d)] = [a["auroc"][0] if a else None,
                              b["auroc_context"][0] if "auroc_context" in b else None,
                              b["auroc_load"][0] if "auroc_load" in b else None]
    top = {(d, j): max(v[j] for (k, dd), v in vals.items() if dd == d and v[j] is not None)
           for d in ds for j in range(3) if any(v[j] is not None for (k, dd), v in vals.items() if dd == d)}
    for key, ckey, cond in rows:
        cells = []
        for d in ds:
            for j, x in enumerate(vals[(key, d)]):
                cells.append("--" if x is None else (f"\\textbf{{{x:.3f}}}" if abs(x - top[(d, j)]) < 5e-4 else f"{x:.3f}"))
        lines.append(f"{lab.get(key, key)} & {'yes' if cond else 'no'} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("conditioning", "\n".join(lines) + "\n")


def regimes_table():
    m = J("main")
    op = m.get("operational", {})
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccccccc@{}}", "\\toprule",
             " & & \\multicolumn{3}{c}{FAR, all windows (\\%)} & \\multicolumn{2}{c}{Worst $k$-means regime (\\%)} & "
             "\\multicolumn{2}{c}{Worst mixture regime (\\%)} & \\multicolumn{2}{c}{Events detected}\\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
             "Dataset & ARI & Global & $k$-means & Mixture & Global & $k$-means & Global & Mixture & Global & $k$-means\\\\",
             "\\midrule"]
    for d in DS:
        rr = [v for k, v in op.items() if k.split("|")[0] == d]
        if not rr:
            continue
        P = lambda s, key: 100 * np.mean([v[s][key] for v in rr])
        ari = np.mean([v["regime_agreement"]["ari"] for v in rr])
        cells = [f"{ari:.2f}"] + [f"{P(s, 'far'):.1f}" for s in ("global", "km", "gp")]
        cells += [f"{P('global', 'worst_km'):.1f}", f"{P('km', 'worst_km'):.1f}",
                  f"{P('global', 'worst_gp'):.1f}", f"{P('gp', 'worst_gp'):.1f}"]
        for s in ("global", "km"):
            cells.append(f"{sum(v[s]['events_detected'] for v in rr)}/{sum(v[s]['events'] for v in rr)}")
        lines.append(f"{SHORT[d]} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("regimes", "\n".join(lines) + "\n")


# -------------------------------------------------------------- ladder
def ladder_table():
    r = J("ladder")
    if r is None:
        return
    desc = {"L0": "Interleaved protocol", "L1": "+ purge gaps, windows inside one part",
            "L2": "+ gap rule (no interpolation over 1\\,h)", "L3": "+ chronological split",
            "L4": "+ five fault types (full protocol)"}
    ships = [d for d in DS[1:] if any(k.startswith(d + "|") for k in r)]
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "ccc" * len(ships) + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SHORT[d]}}}" for d in ships) + "\\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ships))),
             "Protocol step & " + " & ".join("SCDE-fixed & AE & OCSVM" for _ in ships) + "\\\\", "\\midrule"]
    for L in ("L0", "L1", "L2", "L3", "L4"):
        cells = []
        for d in ships:
            a = r.get(f"{d}|{L}")
            for mth in ("SCDE-fixed", "Autoencoder", "OneClassSVM"):
                cells.append(f"{a[mth]['auroc'][0]:.3f}" if a else "--")
        lines.append(f"{L}: {desc[L]} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("ladder", "\n".join(lines) + "\n")


# --------------------------------------------------------------- cross
def cross_table():
    r = J("cross")
    if r is None:
        return
    meths = (("cd6", "cd6"), ("SCDE-fixed", "SCDE-fixed"), ("Autoencoder", "Autoencoder"), ("OneClassSVM", "OneClassSVM"))
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ll" + "c" * (2 * len(meths)) + "@{}}", "\\toprule",
             " & & \\multicolumn{4}{c}{AUROC} & \\multicolumn{4}{c}{AUPR}\\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
             "Test vessel & Trained on & " + " & ".join(lab for _ in range(2) for _, lab in meths) + "\\\\", "\\midrule"]
    for tgt, src in (("CPS_Triton", "CPS_Poseidon"), ("CPS_Poseidon", "CPS_Triton")):
        for key, lab in ((f"in_{tgt}", SHORT[tgt]), (f"x_{src}_to_{tgt}", SHORT[src])):
            a = r.get(key)
            if a is None:
                continue
            cells = [ms(*a[m][me][:2]) for me in ("auroc", "aupr") for m, _ in meths]
            lines.append(f"{SHORT[tgt] if 'in_' in key else ''} & {lab} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("cross", "\n".join(lines) + "\n")


# ---------------------------------------------------------- sensitivity
def sens_table():
    r = J("sens")
    if r is None:
        return
    blocks = (("Most recent share of training windows", (("frac0.1", "10\\%"), ("frac0.25", "25\\%"),
                                                         ("frac0.5", "50\\%"), ("main", "100\\%"))),
              ("Embedding width $d$", (("d32", "32"), ("main", "64"), ("d128", "128"))),
              ("Faulty share of training steps", (("main", "0\\%"), ("contam0.01", "1\\%"), ("contam0.05", "5\\%"))))
    meths = (("cd6", "cd6"), ("SCDE-fixed", "Fixed"), ("Autoencoder", "AE"))
    ds = [d for d in DS if f"{d}|main" in r]
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "ccc" * len(ds) + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SHORT[d]}}}" for d in ds) + "\\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ds))),
             "Setting & " + " & ".join(lab for _ in ds for _, lab in meths) + "\\\\", "\\midrule"]
    for bi, (title, rows) in enumerate(blocks):
        lines.append(f"\\multicolumn{{{1 + 3 * len(ds)}}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
        for key, lab in rows:
            cells = []
            for d in ds:
                a = r.get(f"{d}|{key}")
                vals = [a[m]["auroc"][0] if a and m in a else float("nan") for m, _ in meths]
                top = max(vals)
                cells += [(f"\\textbf{{{v:.3f}}}" if abs(v - top) < 5e-4 else f"{v:.3f}") for v in vals]
            lines.append(f"\\quad {lab} & " + " & ".join(cells) + "\\\\")
        if bi < len(blocks) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    write("sens", "\n".join(lines) + "\n")


if __name__ == "__main__":
    for fn in (main_table, lambda: main_table((("best_f1", "Best F1"), ("event_f1", "Event F1")), "main_f1"),
               tests_table, effects_table, op_table, selection_table, encoder_table, encseed_table,
               conditioning_table, regimes_table, ladder_table, cross_table, sens_table):
        try:
            fn()
        except Exception as e:  # report and go on
            print("FAILED", getattr(fn, "__name__", "lambda"), repr(e))
