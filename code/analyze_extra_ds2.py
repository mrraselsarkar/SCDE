"""Analysis of the additional-dataset study, round 2 (Ro-Ro ferry; see README.md).

Selection: SCDE configuration per (dataset, run) = argmax of the validation criterion; SCDE-LODO =
argmax of the criterion averaged over all runs of the paper's four datasets (results/main); SCDE-fixed
as in the paper. CIs: paired block bootstrap, B = 1000, 288-window blocks; circular blocks are primary,
non-circular blocks and a t-interval over the five per-run differences are reported as well.
Win rule as in round 1 (see WIN_RULE).

GPU: validation criterion over the 1,944 configurations and the paired bootstraps (analyze.val_criterion,
metrics_gpu.paired_delta_ci / batched_auroc_ap). CPU: metrics (sklearn), operating points, file I/O,
markdown writing.
Usage: python analyze_extra_ds2.py
"""
import json
import os

import numpy as np

import analyze as A
import metrics_gpu as M
from gpu import env_info
from sens_extra_ds_ci import delta_ci, idx_circ, run_level

NAME = "extra_ds2"
VARIANTS = ["SCDE", "SCDE-fixed", "SCDE-LODO"]
METHODS = A.BASELINES + VARIANTS
MET = [("auroc", "AUROC"), ("aupr", "AUPR"), ("best_f1", "Best F1"), ("event_f1", "Event F1")]
WIN_RULE = ("win: mean AUROC and mean AUPR of the variant above those of every baseline and lower bound of the "
            "95% CI (circular blocks) of the AUROC difference to the strongest baseline by mean AUROC above 0; "
            "loss: upper bound below 0; otherwise tie")


def verdict(agg, d, v, ci):
    ok = all(agg[f"{d}|{v}"][m][0] > max(agg[f"{d}|{b}"][m][0] for b in A.BASELINES) for m in ("auroc", "aupr"))
    return "win" if ok and ci[0] > 0 else "loss" if ci[1] < 0 else "tie"


def main(B=1000):
    runs = A.load(NAME)
    main_runs = A.load("main")
    crit_main = [A.val_criterion(z) for (z, _) in main_runs.values() if "V|cd1|val" in z]
    pool = sorted({k[0] for k in main_runs})
    del main_runs
    lodo = A.GRID[int(np.argmax(np.mean(crit_main, 0)))]
    sel = {k: A.GRID[int(np.argmax(A.val_criterion(z)))] for k, (z, _) in runs.items()}
    dsets = sorted({k[0] for k in runs})
    res = {"win_rule": WIN_RULE, "lodo_pool": pool, "lodo": lodo,
           "selected": {f"{k[0]}|{k[1]}": w for k, w in sel.items()}, "per_run": {}, "counts": {}, "times": {}}
    per = {}
    for key, (z, meta) in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        ds, r = key[0], key[1]
        S = A.test_scores(z, ds, sel[key], lodo)
        Sc = A.test_scores(z, ds, sel[key], lodo, part="cal")
        k = A.keep(z, "test")
        y, t = z["y|test"][k], z["t|test"][k]
        m = {n: M.all_metrics(y, S[n][k], t) for n in METHODS}
        for n in METHODS:
            m[n] |= {f"op_{a}": b for a, b in A.calib_point(Sc[n], S[n], z, meta["faults"]).items()}
        per[key] = (y, {n: S[n][k] for n in METHODS})
        res["per_run"][f"{ds}|{r}"] = m
        res["counts"][ds] = meta["counts"]
        res["times"].setdefault(ds, []).append(meta["times_s"])
    agg = {}
    for d in dsets:
        for mm in METHODS:
            vals = [res["per_run"][f"{d}|{k[1]}"][mm] for k in per if k[0] == d]
            agg[f"{d}|{mm}"] = {me: (float(np.nanmean([v[me] for v in vals])), float(np.nanstd([v[me] for v in vals])))
                                for me in vals[0]} | {"n": len(vals)}
    res["agg"] = agg
    res["effects"], res["verdict"], res["verdict_noncircular"], res["strongest"] = {}, {}, {}, {}
    for d in dsets:
        st_au = max(A.BASELINES, key=lambda b: agg[f"{d}|{b}"]["auroc"][0])
        st_pr = max(A.BASELINES, key=lambda b: agg[f"{d}|{b}"]["aupr"][0])
        res["strongest"][d] = {"auroc": st_au, "aupr": st_pr}
        keys = sorted((k for k in per if k[0] == d), key=lambda k: k[1])
        for v in VARIANTS:
            for comp in sorted({st_au, st_pr, "Autoencoder", "cLSTM-AE"}):
                data = [(per[k][0], per[k][1][v], per[k][1][comp]) for k in keys]
                e = M.paired_delta_ci(data, B=B)
                e["circ"] = delta_ci(data, idx_circ, 288, B=B)
                e["run_level"] = run_level(data)
                res["effects"][f"{d}|{v}|{comp}"] = e
            e = res["effects"][f"{d}|{v}|{st_au}"]
            res["verdict"][f"{d}|{v}"] = verdict(agg, d, v, e["circ"]["auroc_ci"])
            res["verdict_noncircular"][f"{d}|{v}"] = verdict(agg, d, v, e["d_auroc_ci"])
    res["env"] = env_info()
    os.makedirs(os.path.join(A.RES, "analysis"), exist_ok=True)
    json.dump(res, open(os.path.join(A.RES, "analysis", f"{NAME}.json"), "w"), indent=1, default=float)
    write_summary(res, dsets)
    return res


def write_summary(res, dsets):
    agg, L = res["agg"], []
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    L += ["# Additional-dataset study, round 2: summary", "",
          f"Win rule: {res['win_rule']}.", "",
          f"SCDE-LODO configuration (pool: {', '.join(res['lodo_pool'])}): {res['lodo']}.", ""]
    for d in dsets:
        c = res["counts"][d]
        L += [f"## {d}", "",
              f"Windows: train {c.get('train')}, val {c.get('val')}, cal {c.get('cal')}, test {c.get('test')}; "
              f"faulty test windows {c.get('test_fault_windows')}, ambiguous {c.get('test_ambiguous')}; "
              f"events {c.get('n_test_faults')}.", "",
              "| Method | " + " | ".join(n for _, n in MET) + " |", "|---|" + "---|" * len(MET)]
        for mm in METHODS:
            a = agg[f"{d}|{mm}"]
            L.append(f"| {mm} | " + " | ".join(f"{a[k][0]:.3f} +- {a[k][1]:.3f}" for k, _ in MET) + " |")
        st = res["strongest"][d]
        L += ["", f"Strongest baseline: {st['auroc']} (mean AUROC), {st['aupr']} (mean AUPR).", "",
              "| Variant | vs | dAUROC | CI circular | CI non-circular | t-CI runs | dAUPR | CI circular | runs won |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, e in res["effects"].items():
            dd, v, comp = k.split("|")
            if dd != d:
                continue
            L.append(f"| {v} | {comp} | {e['d_auroc']:.3f} | {ci(e['circ']['auroc_ci'])} | {ci(e['d_auroc_ci'])} | "
                     f"{ci(e['run_level']['auroc']['t_ci'])} | {e['d_aupr']:.3f} | {ci(e['circ']['aupr_ci'])} | "
                     f"{e['wins_auroc']}/5, {e['wins_aupr']}/5 |")
        L += ["", "Verdicts (circular CI, primary): " + ", ".join(f"{v} {res['verdict'][f'{d}|{v}']}" for v in VARIANTS),
              "Verdicts (non-circular CI): " + ", ".join(f"{v} {res['verdict_noncircular'][f'{d}|{v}']}" for v in VARIANTS), "",
              "| Method | FAR (%) | Events detected (%) | Median delay (windows) |", "|---|---|---|---|"]
        for mm in METHODS:
            a = agg[f"{d}|{mm}"]
            L.append(f"| {mm} | {100 * a['op_far'][0]:.1f} | {100 * a['op_event_recall'][0]:.1f} | {a['op_delay_median'][0]:.1f} |")
        L += ["", "Configurations chosen per run: " + "; ".join(
            f"run {k.split('|')[1]} {w}" for k, w in res["selected"].items() if k.startswith(d + "|")), ""]
    open(os.path.join(A.RES, NAME, "summary.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    print(env_info(), flush=True)
    r = main()
    print("verdicts", r["verdict"], "non-circular", r["verdict_noncircular"])
