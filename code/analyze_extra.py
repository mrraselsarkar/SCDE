"""Analysis of the follow-up experiments: protocol ladder, encoders, projection
seeds, cross-vessel transfer, sensitivity studies and context faults.

Each job reads results/<job>/*.npz (raw scores per view and baseline), fuses the
SCDE configurations with the calibration-split normalisation of analyze.py and
writes results/analysis/<job>.json. Metric computation follows metrics_gpu.

Usage: python analyze_extra.py ladder encoder encseed cross sens context
"""
import glob
import json
import os
import re
import sys

import numpy as np

import analyze as A
import metrics_gpu as M
from gpu import env_info

RES = A.RES
OUTD = os.path.join(RES, "analysis")
os.makedirs(OUTD, exist_ok=True)


def _load(path):
    z = dict(np.load(path))
    meta = json.load(open(path.replace(".npz", ".json")))
    return z, meta


def _metrics(z, scores):
    k = A.keep(z, "test")
    y, t = z["y|test"][k], z["t|test"][k]
    return {name: M.all_metrics(y, s[k], t) for name, s in scores.items()}


def _fixed_scores(z, extra=("Autoencoder", "OneClassSVM")):
    V = A.views(z, "test")
    out = {"SCDE-fixed": A.fuse(V, A.FIXED), "cd6": V["cd6"]}
    for b in extra:
        if f"B|{b}|test" in z:
            out[b] = z[f"B|{b}|test"]
    return out


def _agg(rows):
    """rows: list of {method: {metric: value}} -> {method: {metric: [mean, sd, n]}}"""
    out = {}
    for mth in rows[0]:
        out[mth] = {me: [float(np.mean([r[mth][me] for r in rows])), float(np.std([r[mth][me] for r in rows])),
                         len(rows)] for me in A.METRICS}
    return out


def _dump(name, obj):
    json.dump(obj | {"env": env_info()}, open(os.path.join(OUTD, f"{name}.json"), "w"), indent=1, default=float)
    print(name, "written", flush=True)


# ----------------------------------------------------------------- ladder
def ladder():
    """L0 (submitted protocol) ... L3, and L4 = the main benchmark (runs 0-2)."""
    res = {}
    for f in sorted(glob.glob(os.path.join(RES, "ladder", "*.npz"))):
        z, meta = _load(f)
        L = os.path.basename(f)[:-4].split("_")[-1]
        res.setdefault(f"{meta['dataset']}|{L}", []).append(_metrics(z, _fixed_scores(z)) | {"_counts": meta["counts"]})
    for ds in A.DS_ORDER[1:]:
        for r in range(3):
            p = os.path.join(RES, "main", f"{ds}_run{r}.npz")
            if os.path.exists(p):
                z, meta = _load(p)
                res.setdefault(f"{ds}|L4", []).append(_metrics(z, _fixed_scores(z)) | {"_counts": meta["counts"]})
    out = {}
    for k, rows in res.items():
        cnt = rows[0].pop("_counts")
        for r in rows[1:]:
            r.pop("_counts", None)
        out[k] = _agg(rows) | {"counts": cnt}
    _dump("ladder", out)


# ---------------------------------------------------------------- encoders
def encoder():
    out = {"retention": json.load(open(os.path.join(RES, "encoder", "retention.json")))}
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, "encoder", "*.npz"))):
        z, meta = _load(f)
        kind = meta["encoder"]
        sc = _fixed_scores(z)
        rows.setdefault(f"{meta['dataset']}|{kind}", []).append(_metrics(z, sc))
    for ds in A.DS_ORDER:
        for r in range(3):
            p = os.path.join(RES, "main", f"{ds}_run{r}.npz")
            if os.path.exists(p):
                z, meta = _load(p)
                sc = _fixed_scores(z)
                rows.setdefault(f"{ds}|rp", []).append(_metrics(z, sc))
    out["detection"] = {k: _agg(v) for k, v in rows.items()}
    _dump("encoder", out)


def encseed():
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, "encseed", "*.npz"))):
        z, meta = _load(f)
        rows.setdefault(meta["dataset"], []).append(_metrics(z, _fixed_scores(z)))
    out = {}
    for ds, rr in rows.items():
        a = _agg(rr)
        a["_raw_auroc"] = {m: [r[m]["auroc"] for r in rr] for m in rr[0]}
        a["_raw_aupr"] = {m: [r[m]["aupr"] for r in rr] for m in rr[0]}
        out[ds] = a
    _dump("encseed", out)


# ------------------------------------------------------------------ cross
def cross():
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, "cross", "*.npz"))):
        z, meta = _load(f)
        tag = os.path.basename(f)[:-4]
        key = re.sub(r"_run\d+$", "", tag)
        rows.setdefault(key, []).append(_metrics(z, _fixed_scores(z)))
    _dump("cross", {k: _agg(v) for k, v in rows.items()})


# -------------------------------------------------------------- sensitivity
def sens():
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, "sens", "*.npz"))):
        z, meta = _load(f)
        tag = os.path.basename(f)[:-4]
        setting = tag.split("_")[-1]
        rows.setdefault(f"{meta['dataset']}|{setting}", []).append(_metrics(z, _fixed_scores(z)))
    for ds in A.DS_ORDER:                      # main setting: full data, d=64, clean, runs 0-1
        for r in (0, 1):
            p = os.path.join(RES, "main", f"{ds}_run{r}.npz")
            if os.path.exists(p):
                z, _ = _load(p)
                rows.setdefault(f"{ds}|main", []).append(_metrics(z, _fixed_scores(z)))
    out = {k: _agg(v) for k, v in rows.items()}
    kp = os.path.join(RES, "sens", "knn.json")
    if os.path.exists(kp):
        kj = json.load(open(kp))
        kn = {}
        for k, v in kj.items():
            if k == "env":
                continue
            ds, r, m = k.split("|")
            kn.setdefault(f"{ds}|{m}", []).append(v)
        out["knn"] = {k: {me: float(np.mean([x[me] for x in v])) for me in ("auroc", "aupr")} for k, v in kn.items()}
    _dump("sens", out)


# ----------------------------------------------------------------- context
def context():
    """Faults visible solely relative to the context: conditioned against
    unconditioned detectors with otherwise identical structure."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(RES, "context", "*.npz"))):
        z, meta = _load(f)
        V = A.views(z, "test")
        sc = {"SCDE-fixed": A.fuse(V, A.FIXED), "SCDE-fixed-uncond": A.fuse(V, A.UNCOND),
              "cd6": V["cd6"], "cd6_uncond": V["cd6_uncond"], "cd6_joint": V["cd6_joint"],
              "hae": V["hae"], "ae": V["ae"], "cae": V["cae"], "knn": V["knn"]}
        crit = A.val_criterion(z)
        sc["SCDE"] = A.fuse(V, A.GRID[int(np.argmax(crit))])
        for b in A.BASELINES:
            if f"B|{b}|test" in z:
                sc[b] = z[f"B|{b}|test"]
        m = _metrics(z, sc)
        # per fault kind: AUROC of faulty windows of one kind against all healthy windows
        k = A.keep(z, "test")
        y, t = z["y|test"], z["t|test"]
        kind_of = np.full(len(y), "", dtype=object)
        tpos = {int(tt): i for i, tt in enumerate(t)}
        for fl in meta["faults"]:
            for s in range(fl["start"], fl["start"] + fl["len"]):
                if s in tpos:
                    kind_of[tpos[s]] = fl["kind"]
        for kind in sorted({fl["kind"] for fl in meta["faults"]}):
            sel = k & ((y == 0) | (kind_of == kind))
            for name in ("SCDE-fixed", "SCDE-fixed-uncond", "cd6", "cd6_uncond", "cLSTM-AE", "LSTM-AE",
                         "NBM linear", "Autoencoder"):
                if name in sc:
                    from sklearn.metrics import roc_auc_score, average_precision_score
                    m[name][f"auroc_{kind}"] = float(roc_auc_score(y[sel], sc[name][sel]))
                    m[name][f"aupr_{kind}"] = float(average_precision_score(y[sel], sc[name][sel]))
        rows.setdefault(meta["dataset"], []).append(m)
    out = {}
    for ds, rr in rows.items():
        keys = set.intersection(*[set(r) for r in rr])
        agg = {}
        for mth in keys:
            mets = set.intersection(*[set(r[mth]) for r in rr])
            agg[mth] = {me: [float(np.mean([r[mth][me] for r in rr])), float(np.std([r[mth][me] for r in rr])), len(rr)]
                        for me in mets}
        out[ds] = agg
    _dump("context", out)


# ------------------------------------------------------------------ missing
def missing():
    """Average results/missing/missing.json over runs, per dataset and over datasets."""
    r = json.load(open(os.path.join(RES, "missing", "missing.json")))
    per = {}
    for key, R in r.items():
        if key == "env":
            continue
        ds = key.split("|")[0]
        for cond, mm in R.items():
            for meth, v in mm.items():
                for me, x in v.items():
                    per.setdefault(ds, {}).setdefault(cond, {}).setdefault(meth, {}).setdefault(me, []).append(x)
    out = {ds: {c: {m: {me: float(np.mean(x)) for me, x in v.items()} for m, v in cm.items()} for c, cm in dd.items()}
           for ds, dd in per.items()}
    allds = {}
    for ds, dd in out.items():
        for c, cm in dd.items():
            for m, v in cm.items():
                for me, x in v.items():
                    allds.setdefault(c, {}).setdefault(m, {}).setdefault(me, []).append(x)
    summ = {c: {m: {me: float(np.mean(x)) for me, x in v.items()} for m, v in cm.items()} for c, cm in allds.items()}
    _dump("missing", {"per_dataset": out})
    _dump("missing_summary", summ)


# ------------------------------------------------------------- fault types
def kinds():
    """Main benchmark split by fault type: AUROC of the faulty windows of one type
    against all healthy test windows, per run, averaged over runs and datasets."""
    from sklearn.metrics import roc_auc_score
    names = ("SCDE", "Autoencoder", "OneClassSVM", "cLSTM-AE", "LSTM-AE")
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "main", "*.npz"))):
        z, meta = _load(f)
        w = A.GRID[int(np.argmax(A.val_criterion(z)))]
        S = A.test_scores(z, meta["dataset"], w)
        k = A.keep(z, "test")
        y, t = z["y|test"], z["t|test"]
        kind_of = np.full(len(y), "", dtype=object)
        tpos = {int(tt): i for i, tt in enumerate(t)}
        for fl in meta["faults"]:
            for s in range(fl["start"], fl["start"] + fl["len"]):
                if s in tpos:
                    kind_of[tpos[s]] = fl["kind"]
        for kind in sorted({fl["kind"] for fl in meta["faults"]}):
            sel = k & ((y == 0) | ((y == 1) & (kind_of == kind)))
            if (y[sel] == 1).sum() == 0:
                continue
            for nm in names:
                if nm in S:
                    out.setdefault(meta["dataset"], {}).setdefault(nm, {}).setdefault(kind, []).append(
                        float(roc_auc_score(y[sel], S[nm][sel])))
    res = {d: {nm: {kd: [float(np.mean(v)), float(np.std(v)), len(v)] for kd, v in kk.items()} for nm, kk in dd.items()}
           for d, dd in out.items()}
    pooled = {}
    for d, dd in out.items():
        for nm, kk in dd.items():
            for kd, v in kk.items():
                pooled.setdefault(nm, {}).setdefault(kd, []).append(float(np.mean(v)))
    res["pooled"] = {nm: {kd: float(np.mean(v)) for kd, v in kk.items()} for nm, kk in pooled.items()}
    _dump("kinds", res)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        globals()[job]()
