"""Analysis of the additional-dataset study (see README.md).

Selection: SCDE configuration per (dataset, run) = argmax of the validation criterion;
SCDE-LODO = argmax of the criterion averaged over all runs of the paper's four main datasets
(results/main); SCDE-fixed as in the paper.
Win rule (fixed in the protocol): a variant wins on a dataset when its mean AUROC and mean
AUPR exceed those of every baseline and the 95 % CI of the AUROC difference to the strongest
baseline (by mean AUROC) has a lower bound above 0; a loss is a CI wholly below 0; else tie.

GPU: validation criterion over the 1,944 configurations and the paired bootstrap
(analyze.val_criterion, metrics_gpu.paired_delta_ci). CPU: metrics (sklearn), operating points,
Friedman test, json and markdown writing.

Usage: python analyze_extra_ds.py
"""
import json
import os

import numpy as np

import analyze as A
import data_extra as DE
import metrics_gpu as M
from gpu import env_info

RES = A.RES
VARIANTS = ["SCDE", "SCDE-fixed", "SCDE-LODO"]
WIN_RULE = ("win: mean AUROC and mean AUPR of the variant above those of every baseline and lower "
            "bound of the 95% CI of the AUROC difference to the strongest baseline by mean AUROC "
            "above 0; loss: upper bound below 0; otherwise tie")
SHORT = {"DB_Ship1": "DB Ship 1",
         "ARC_Gloria": "ARC Gloria", "MEF": "MEF test bench"}
MET = [("auroc", "AUROC"), ("aupr", "AUPR"), ("best_f1", "Best F1"), ("event_f1", "Event F1")]


def verdict(agg, eff, d, v):
    bl = [b for b in A.BASELINES if f"{d}|{b}" in agg]
    strongest = max(bl, key=lambda b: agg[f"{d}|{b}"]["auroc"][0])
    a_ok = (agg[f"{d}|{v}"]["auroc"][0] > max(agg[f"{d}|{b}"]["auroc"][0] for b in bl) and
            agg[f"{d}|{v}"]["aupr"][0] > max(agg[f"{d}|{b}"]["aupr"][0] for b in bl))
    lo, hi = eff[f"{d}|{v}|{strongest}"]["d_auroc_ci"]
    if a_ok and lo > 0:
        return "win"
    if hi < 0:
        return "loss"
    return "tie"


def main(B=1000):
    runs = A.load("extra_ds")
    main_runs = A.load("main")
    dsets = [d for d in DE.DATASETS if any(k[0] == d for k in runs)]
    crit_new = {k: A.val_criterion(z) for k, (z, _) in runs.items() if "V|cd1|val" in z}
    crit_main = {k: A.val_criterion(z) for k, (z, _) in main_runs.items() if "V|cd1|val" in z}
    del main_runs
    sel = {k: A.GRID[int(np.argmax(c))] for k, c in crit_new.items()}
    lodo4 = A.GRID[int(np.argmax(np.mean(list(crit_main.values()), 0)))]   # the paper's four main datasets
    lodo = {d: lodo4 for d in dsets}
    res = {"selected": {f"{k[0]}|{k[1]}": v for k, v in sel.items()}, "lodo": lodo,
           "per_run": {}, "counts": {}, "params": {}, "times": {}, "operational": {},
           "win_rule": WIN_RULE, "lodo_pool": sorted({k[0] for k in crit_main})}
    per = {}
    for key, (z, meta) in runs.items():
        ds, r = key[0], key[1]
        S = A.test_scores(z, ds, sel.get(key), lodo.get(ds))
        k = A.keep(z, "test")
        y, t = z["y|test"][k], z["t|test"][k]
        m = {n_: M.all_metrics(y, s[k], t) for n_, s in S.items()}
        Sc = A.test_scores(z, ds, sel.get(key), lodo.get(ds), part="cal")
        for n_ in m:
            if n_ in Sc:
                m[n_] |= {f"op_{a}": b for a, b in A.calib_point(Sc[n_], S[n_], z, meta["faults"]).items()}
        per[key] = (S, m)
        res["per_run"][f"{ds}|{r}"] = m
        res["counts"][ds] = meta["counts"]
        res["params"][ds] = meta["gmm_params"]
        res["times"].setdefault(ds, []).append(meta["times_s"])
        if "SCDE" in S:
            s_cal = A.fuse(A.views(z, "cal"), sel[key])
            res["operational"][f"{ds}|{r}"] = A.operational(z, s_cal, S["SCDE"], meta["faults"], meta)
    methods = sorted({mm for (_, m) in per.values() for mm in m})
    agg = {}
    for d in dsets:
        for mm in methods:
            vals = [per[k][1][mm] for k in per if k[0] == d and mm in per[k][1]]
            if vals:
                mets = [me for me in vals[0] if all(me in v for v in vals)]
                agg[f"{d}|{mm}"] = {me: (float(np.nanmean([v[me] for v in vals])),
                                         float(np.nanstd([v[me] for v in vals]))) for me in mets} | {"n": len(vals)}
    res["agg"] = agg
    main_methods = [b for b in A.BASELINES if f"{dsets[0]}|{b}" in agg] + ["SCDE"]
    res["tests"] = {}
    for me in A.METRICS:
        tab = np.array([[agg[f"{d}|{mm}"][me][0] for mm in main_methods] for d in dsets])
        if len(dsets) >= 2:
            res["tests"][me] = A.friedman(tab) | {"methods": main_methods}
    res["effects"], res["verdict"], strongest_of = {}, {}, {}
    for d in dsets:
        bl = [b for b in A.BASELINES if f"{d}|{b}" in agg]
        st_au = max(bl, key=lambda b: agg[f"{d}|{b}"]["auroc"][0])
        st_pr = max(bl, key=lambda b: agg[f"{d}|{b}"]["aupr"][0])
        strongest_of[d] = (st_au, st_pr)
        for v in VARIANTS:
            if f"{d}|{v}" not in agg:
                continue
            for comp in sorted({st_au, st_pr, "Autoencoder", "cLSTM-AE"} & set(bl)):
                rr = []
                for k_, (S, _) in per.items():
                    if k_[0] != d:
                        continue
                    kk = A.keep(runs[k_][0], "test")
                    rr.append((runs[k_][0]["y|test"][kk], S[v][kk], S[comp][kk]))
                res["effects"][f"{d}|{v}|{comp}"] = M.paired_delta_ci(rr, B=B) | {
                    "strongest_auroc": comp == st_au, "strongest_aupr": comp == st_pr}
            res["verdict"][f"{d}|{v}"] = verdict(agg, res["effects"], d, v)
    res["strongest"] = {d: {"auroc": a, "aupr": b} for d, (a, b) in strongest_of.items()}
    res["env"] = env_info()
    os.makedirs(os.path.join(RES, "analysis"), exist_ok=True)
    json.dump(res, open(os.path.join(RES, "analysis", "extra_ds.json"), "w"), indent=1, default=float)
    write_summary(res, dsets, strongest_of)
    return res


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def write_summary(res, dsets, strongest_of):
    agg, L = res["agg"], []
    L += ["# Additional-dataset study: summary", "", f"Win rule: {res['win_rule']}.", "",
          "Values are mean +- SD over runs.", ""]
    for d in dsets:
        c = res["counts"][d]
        L += [f"## {SHORT[d]} ({d})", "",
              f"Windows per part: train {c.get('train')}, val {c.get('val')}, cal {c.get('cal')}, "
              f"test {c.get('test')}; faulty test windows {c['test_fault_windows']}, ambiguous test "
              f"windows {c['test_ambiguous']}; events {c['n_test_faults']}.", "",
              "| Method | " + " | ".join(n for _, n in MET) + " |", "|---|" + "---|" * len(MET)]
        for mm in A.BASELINES + VARIANTS:
            if f"{d}|{mm}" in agg:
                a = agg[f"{d}|{mm}"]
                L.append(f"| {mm} | " + " | ".join(f"{f3(a[k][0])} +- {f3(a[k][1])}" for k, _ in MET) + " |")
        st_au, st_pr = strongest_of[d]
        L += ["", f"Strongest baseline: {st_au} (mean AUROC), {st_pr} (mean AUPR).", "",
              "| Variant | vs | Delta AUROC [95% CI] | Delta AUPR [95% CI] | Verdict |", "|---|---|---|---|---|"]
        for v in VARIANTS:
            for comp in sorted({st_au, st_pr, "Autoencoder", "cLSTM-AE"}):
                e = res["effects"].get(f"{d}|{v}|{comp}")
                if e is None:
                    continue
                tag = comp + (" (strongest AUROC)" if comp == st_au else "") + (
                    " (strongest AUPR)" if comp == st_pr else "")
                vd = res["verdict"][f"{d}|{v}"] if comp == st_au else ""
                L.append(f"| {v} | {tag} | {f3(e['d_auroc'])} [{f3(e['d_auroc_ci'][0])}, {f3(e['d_auroc_ci'][1])}] | "
                         f"{f3(e['d_aupr'])} [{f3(e['d_aupr_ci'][0])}, {f3(e['d_aupr_ci'][1])}] | {vd} |")
        L.append("")
    L += ["## Win/tie/loss", "", "| Dataset | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    tot = {v: {"win": 0, "tie": 0, "loss": 0} for v in VARIANTS}
    for d in dsets:
        row = []
        for v in VARIANTS:
            vd = res["verdict"].get(f"{d}|{v}", "n/a")
            row.append(vd)
            if vd in tot[v]:
                tot[v][vd] += 1
        L.append(f"| {SHORT[d]} | " + " | ".join(row) + " |")
    L.append("| Total (W/T/L) | " + " | ".join(f"{t['win']}/{t['tie']}/{t['loss']}" for t in tot.values()) + " |")
    L += ["", "## Friedman test over the new datasets (nine baselines and SCDE)", ""]
    for me, t in res["tests"].items():
        ranks = ", ".join(f"{m} {r:.2f}" for m, r in zip(t["methods"], t["mean_rank"]))
        L.append(f"- {me}: chi2 = {t['chi2']:.3f}, p = {t['p_chi2']:.3f}, CD = {t['cd']:.3f}; mean ranks: {ranks}")
    L += ["", f"SCDE-LODO configurations were chosen on the pool {', '.join(res['lodo_pool'])}.", ""]
    open(os.path.join(RES, "extra_ds", "summary.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    print(env_info(), flush=True)
    r = main()
    print("done", len(r["per_run"]), "runs")
