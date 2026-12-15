"""POST-HOC sensitivity check of the CIs of the additional-dataset study (not part of the
pre-registered protocol; the pre-registered verdicts in results/extra_ds/summary.md stay primary).

Reason: the test series of DataBio ship 1 holds 1,069 windows, and the pre-registered
paired_delta_ci draws non-circular moving blocks of 288 windows (3-4 blocks per draw). Windows near
both ends of a series then enter few draws. This script recomputes the same paired differences with
  (a) the pre-registered bootstrap (non-circular, L = 288), as a reproduction check;
  (b) a circular block bootstrap, L = 288 (every window has the same inclusion probability);
  (c) a circular block bootstrap, L = 48 (the length of the step/ramp/variance/stuck faults);
  (d) the run level: mean and t-interval of the 5 per-run differences (fault draws vary by run).
Selections (SCDE per run, SCDE-LODO per dataset) are read from results/analysis/extra_ds.json.

GPU: bootstrap AUROC/AP (metrics_gpu.batched_auroc_ap). CPU: file I/O, t-intervals, markdown.
Usage: python sens_extra_ds_ci.py
"""
import json
import os

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import analyze as A
import metrics_gpu as M
from gpu import DEVICE, env_info

RES = A.RES
VARIANTS = ["SCDE", "SCDE-fixed", "SCDE-LODO"]


def idx_noncirc(N, B, L, seed):
    return M.block_indices(N, B, L, seed)


def idx_circ(N, B, L, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    nb = int(np.ceil(N / L))
    starts = torch.randint(0, N, (B, nb), generator=g, device=DEVICE)
    return ((starts[:, :, None] + torch.arange(L, device=DEVICE)) % N).reshape(B, -1)[:, :N]


def delta_ci(runs, idx_fn, L, B=1000, seed=0):
    dau, dap = [], []
    for k, (y, sa, sb) in enumerate(runs):
        idx = idx_fn(len(y), B, L, seed + k)
        au, ap = M.batched_auroc_ap(y, np.stack([sa, sb]), idx)
        dau.append(au[0] - au[1])
        dap.append(ap[0] - ap[1])
    dau = torch.nanmean(torch.stack(dau), 0).cpu().numpy()
    dap = torch.nanmean(torch.stack(dap), 0).cpu().numpy()
    return {"auroc_ci": np.nanpercentile(dau, [2.5, 97.5]).tolist(), "auroc_bootmean": float(np.nanmean(dau)),
            "aupr_ci": np.nanpercentile(dap, [2.5, 97.5]).tolist(), "aupr_bootmean": float(np.nanmean(dap))}


def run_level(runs):
    au = np.array([roc_auc_score(y, a) - roc_auc_score(y, b) for y, a, b in runs])
    ap = np.array([average_precision_score(y, a) - average_precision_score(y, b) for y, a, b in runs])
    out = {}
    for n, v in (("auroc", au), ("aupr", ap)):
        h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        out[n] = {"mean": float(v.mean()), "t_ci": [float(v.mean() - h), float(v.mean() + h)],
                  "per_run": v.round(4).tolist(), "wins": int((v > 0).sum())}
    return out


def main():
    ex = json.load(open(os.path.join(RES, "analysis", "extra_ds.json")))
    runs = A.load("extra_ds")
    per = {}
    for key, (z, meta) in runs.items():
        ds, r = key[0], key[1]
        S = A.test_scores(z, ds, ex["selected"][f"{ds}|{r}"], ex["lodo"][ds])
        k = A.keep(z, "test")
        per[key] = (z["y|test"][k], {n: s[k] for n, s in S.items()})
    out = {"note": "post hoc; the pre-registered verdicts stay primary", "env": env_info(), "res": {}}
    L_ = ["# Post-hoc CI sensitivity check (additional-dataset study)", "",
          "Not pre-registered. The verdicts in summary.md (non-circular moving blocks, L = 288) stay primary.",
          "Columns: point = mean of per-run differences; boot mean = mean of the bootstrap differences;",
          "(a) pre-registered non-circular L=288; (b) circular L=288; (c) circular L=48; (d) t-interval over the 5 runs.", ""]
    for d in sorted({k[0] for k in per}, key=["DB_Ship1", "ARC_Gloria", "MEF"].index):
        st = ex["strongest"][d]["auroc"]
        L_ += [f"## {d} (strongest baseline by mean AUROC: {st})", "",
               "| Variant | metric | point | (a) boot mean | (a) CI | (b) boot mean | (b) CI | (c) CI | (d) t-CI | runs won |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            rr = [(per[k][0], per[k][1][v], per[k][1][st]) for k in sorted(per) if k[0] == d]
            a = delta_ci(rr, idx_noncirc, 288)
            b = delta_ci(rr, idx_circ, 288)
            c = delta_ci(rr, idx_circ, 48)
            t = run_level(rr)
            out["res"][f"{d}|{v}|{st}"] = {"noncirc288": a, "circ288": b, "circ48": c, "run_level": t}
            for me in ("auroc", "aupr"):
                f = lambda x: f"[{x[0]:.3f}, {x[1]:.3f}]"
                L_.append(f"| {v} | {me.upper()} | {t[me]['mean']:.3f} | {a[me + '_bootmean']:.3f} | {f(a[me + '_ci'])} | "
                          f"{b[me + '_bootmean']:.3f} | {f(b[me + '_ci'])} | {f(c[me + '_ci'])} | {f(t[me]['t_ci'])} | {t[me]['wins']}/5 |")
        L_.append("")
    json.dump(out, open(os.path.join(RES, "analysis", "extra_ds_ci_sensitivity.json"), "w"), indent=1, default=float)
    open(os.path.join(RES, "extra_ds", "ci_sensitivity.md"), "w", encoding="utf-8").write("\n".join(L_))
    print("\n".join(L_))


if __name__ == "__main__":
    main()
