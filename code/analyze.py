"""Analysis of the revision experiments: configuration selection on the validation
split, the main table (mean +- SD over runs), ranks and dataset-level tests,
paired bootstrap effect sizes, conditioning ablations, threshold schemes and
operational metrics.

Usage: python analyze.py [main|context|...]   (reads results/<name>/*.npz)
"""
import glob
import itertools
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import chi2, f as fdist, rankdata
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import metrics_gpu as M
from gpu import DEVICE, env_info

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DS_ORDER = ["synthetic", "CPS_Triton", "CPS_Poseidon", "OSS_Ceto"]
SHORT = {"synthetic": "Synthetic", "CPS_Triton": "Triton", "CPS_Poseidon": "Poseidon", "OSS_Ceto": "Ceto"}
BASELINES = ["RawDistance", "IsolationForest", "OneClassSVM", "Autoencoder", "NBM linear",
             "DLinear AD", "PatchTST AD", "LSTM-AE", "cLSTM-AE"]
SEL_VIEWS = ["cd1", "cd2", "cd4", "cd6", "hae", "ae", "cae", "knn", "ocsvm"]
FIXED = {"cd6": 1.0, "hae": 1.0, "knn": 1.0, "ocsvm": 1.0}
UNCOND = {"cd6_uncond": 1.0, "ae": 1.0, "knn": 1.0, "ocsvm": 1.0}
SUBMITTED = {"synthetic": {"cd4": .5, "cd6": 2, "ocsvm": 2}, "CPS_Triton": {"cd2": 1},
             "CPS_Poseidon": {"cd6": .5, "cae": 3}, "OSS_Ceto": {"cd6": 2, "ae": .5, "hae": .5}}
METRICS = ["auroc", "aupr", "best_f1", "pa_f1", "event_f1"]
ALPHA = 0.05


def grid():
    out = []
    for K in (1, 2, 4, 6):
        for wd in (1.0, 2.0):
            for ws in itertools.product((0.0, 0.5, 1.0), repeat=5):
                w = {f"cd{K}": wd}
                w.update({v: x for v, x in zip(["hae", "ae", "cae", "knn", "ocsvm"], ws) if x})
                out.append(w)
    return out


GRID = grid()


# ------------------------------------------------------------------ loading
def load(name="main"):
    runs = {}
    for f in sorted(glob.glob(os.path.join(RES, name, "*.npz"))):
        meta = json.load(open(f.replace(".npz", ".json")))
        runs[(meta["dataset"], meta["run"], os.path.basename(f)[:-4])] = (dict(np.load(f)), meta)
    return runs


def rnorm(cal, x):
    med = np.median(cal)
    iqr = np.subtract(*np.quantile(cal, [.75, .25])) + 1e-9
    return (x - med) / iqr


def views(z, part):
    vs = sorted({k.split("|")[1] for k in z if k.startswith("V|")})
    return {v: rnorm(z[f"V|{v}|cal"], z[f"V|{v}|{part}"]) for v in vs if f"V|{v}|{part}" in z}


def fuse(V, w):
    return sum(x * V[k] for k, x in w.items())


def keep(z, part):
    return ~z[f"amb|{part}"].astype(bool)


# ---------------------------------------------------------------- selection
def _auroc_ap_rows(y, S):
    """S (M,N) torch float64 on GPU -> auroc, ap (M,)."""
    Y = torch.as_tensor(y, device=DEVICE).double()
    n1, n0 = Y.sum(), len(Y) - Y.sum()
    r = S.argsort(1).argsort(1).double() + 1
    au = ((r * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    o = S.argsort(1, descending=True)
    ys = Y[o]
    prec = ys.cumsum(1) / torch.arange(1, len(Y) + 1, device=DEVICE)
    ap = (prec * ys).sum(1) / n1
    return au.cpu().numpy(), ap.cpu().numpy()


def val_criterion(z):
    """mean(AUROC, AP) on validation pseudo-faults for every grid configuration."""
    V = views(z, "val")
    k = keep(z, "val")
    y = z["y|val"][k]
    Vt = {v: torch.as_tensor(V[v][k], device=DEVICE).double() for v in SEL_VIEWS}
    crit = np.empty(len(GRID))
    for i0 in range(0, len(GRID), 256):
        S = torch.stack([sum(x * Vt[v] for v, x in w.items()) for w in GRID[i0:i0 + 256]])
        au, ap = _auroc_ap_rows(y, S)
        crit[i0:i0 + 256] = (au + ap) / 2
    return crit


# ------------------------------------------------------------------ metrics
def test_scores(z, ds, sel_w=None, lodo_w=None, part="test"):
    V = views(z, part)
    out = {b: z[f"B|{b}|{part}"] for b in BASELINES if f"B|{b}|{part}" in z}
    if sel_w is not None:
        out["SCDE"] = fuse(V, sel_w)
    if lodo_w is not None:
        out["SCDE-LODO"] = fuse(V, lodo_w)
    out["SCDE-fixed"] = fuse(V, FIXED)
    out["SCDE-cd6"] = V["cd6"]
    if all(k in V for k in SUBMITTED.get(ds, {"x": 0})):
        out["SCDE-submitted"] = fuse(V, SUBMITTED[ds])
    if "cd6_uncond" in V and "ae" in V:
        out["SCDE-fixed-uncond"] = fuse(V, UNCOND)
    for v in ("cd6_uncond", "cd6_joint", "ae", "hae", "cae", "knn", "ocsvm", "cd1", "cd2", "cd4"):
        if v in V:
            out[f"view:{v}"] = V[v]
    return out


def ewma(s, t, span=12):
    a = 2 / (span + 1)
    o = np.empty_like(s)
    acc = s[0]
    for i in range(len(s)):
        if i and t[i] - t[i - 1] > 1:
            acc = s[i]
        acc = a * s[i] + (1 - a) * acc
        o[i] = acc
    return o


# ------------------------------------------------------------- dataset tests
def friedman(table):
    """table: (N datasets, k methods), higher is better."""
    N, k = table.shape
    R = np.array([rankdata(-row) for row in table])
    Rm = R.mean(0)
    chi = 12 * N / (k * (k + 1)) * (np.sum(Rm ** 2) - k * (k + 1) ** 2 / 4)
    Ff = (N - 1) * chi / (N * (k - 1) - chi) if N * (k - 1) - chi > 0 else np.inf
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
           11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}[k]
    cd = q05 * np.sqrt(k * (k + 1) / (6 * N))
    return {"mean_rank": Rm.tolist(), "chi2": chi, "p_chi2": float(chi2.sf(chi, k - 1)),
            "F": Ff, "p_F": float(fdist.sf(Ff, k - 1, (k - 1) * (N - 1))), "cd": cd, "N": N, "k": k}


def calib_point(s_cal, s_test, z, faults, q=1 - ALPHA):
    """Operating point of any detector at a global threshold set on its own healthy
    calibration scores (nominal false-alarm rate ALPHA): realised FAR on healthy
    test windows, window recall, share of fault events with at least one alarm and
    the median delay (windows after onset) of the detected events."""
    thr = np.quantile(s_cal, q)
    k = keep(z, "test")
    y, t = z["y|test"], z["t|test"]
    a = s_test > thr
    tpos = {int(tt): i for i, tt in enumerate(t)}
    det, delays, n_ev = 0, [], 0
    for fl in faults:
        idx = [tpos[s] for s in range(fl["start"], fl["start"] + fl["len"]) if s in tpos]
        if not idx:
            continue
        n_ev += 1
        hit = np.where(a[idx])[0]
        if len(hit):
            det += 1
            delays.append(int(hit[0]))
    return {"far": float(a[k & (y == 0)].mean()), "recall": float(a[k & (y == 1)].mean()),
            "event_recall": det / max(n_ev, 1), "delay_median": float(np.median(delays)) if delays else np.nan}


# --------------------------------------------------------------- thresholds
def bb_quantile(s, q, block=12, B=200, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    S = torch.as_tensor(s, device=DEVICE).double()
    N = len(S)
    nb = int(np.ceil(N / block))
    st = torch.randint(0, max(1, N - block + 1), (B, nb), generator=g, device=DEVICE)
    idx = (st[:, :, None] + torch.arange(block, device=DEVICE)).reshape(B, -1)[:, :N]
    return float(torch.quantile(S[idx], q, dim=1).mean())


def thresholds(s_cal, g_cal, nmin=100):
    glob_ = bb_quantile(s_cal, 1 - ALPHA)
    per = {}
    for g in np.unique(g_cal):
        m = g_cal == g
        per[int(g)] = bb_quantile(s_cal[m], 1 - ALPHA, seed=int(g) + 1) if m.sum() >= nmin else glob_
    return glob_, per


def operational(z, s_cal, s_test, faults, meta):
    """FAR and recall at alpha under three threshold schemes; FAR spread over both
    regime partitions; per-event detection and delay (k-means scheme as submitted,
    mixture scheme as revised)."""
    k = keep(z, "test")
    y, t = z["y|test"], z["t|test"]
    out = {}
    parts = {p: (z[f"reg|{p}|cal"], z[f"reg|{p}|test"]) for p in ("km", "gp")}
    tg, _ = thresholds(s_cal, np.zeros(len(s_cal), int))
    schemes = {"global": np.full(len(s_test), tg)}
    for p, (gc, gt) in parts.items():
        _, per = thresholds(s_cal, gc)
        schemes[p] = np.array([per.get(int(g), tg) for g in gt])
    h = k & (y == 0)
    for sc, thr in schemes.items():
        a = s_test > thr
        o = {"far": float(a[h].mean()), "recall": float(a[k & (y == 1)].mean())}
        for p, (_, gt) in parts.items():
            fr = [a[h & (gt == g)].mean() for g in np.unique(gt) if (h & (gt == g)).sum() >= 50]
            o[f"spread_{p}"] = float(max(fr) - min(fr))
            o[f"worst_{p}"] = float(max(fr))
        # events
        det, delays, kinds = 0, [], {}
        tpos = {int(tt): i for i, tt in enumerate(t)}
        for fl in faults:
            idx = [tpos[s] for s in range(fl["start"], fl["start"] + fl["len"]) if s in tpos]
            if not idx:
                continue
            hit = np.where(a[idx])[0]
            kd = kinds.setdefault(fl["kind"], [0, 0])
            kd[1] += 1
            if len(hit):
                det += 1
                kd[0] += 1
                delays.append(int(hit[0]))
        o.update({"events_detected": det, "events": sum(v[1] for v in kinds.values()),
                  "delay_mean": float(np.mean(delays)) if delays else None,
                  "delay_median": float(np.median(delays)) if delays else None, "by_kind": kinds})
        out[sc] = o
    gcal_km, gcal_gp = parts["km"][0], parts["gp"][0]
    out["regime_agreement"] = {"ari": float(adjusted_rand_score(gcal_km, gcal_gp)),
                               "nmi": float(normalized_mutual_info_score(gcal_km, gcal_gp))}
    return out


# --------------------------------------------------------------------- main
def analyze(name="main", B=1000):
    runs = load(name)
    dsets = [d for d in DS_ORDER if any(k[0] == d for k in runs)]
    crit = {k: val_criterion(z) for k, (z, _) in runs.items() if "V|cd1|val" in z}
    sel = {k: GRID[int(np.argmax(c))] for k, c in crit.items()}
    lodo = {}
    for d in dsets:
        others = [c for k, c in crit.items() if k[0] != d]
        if others:
            lodo[d] = GRID[int(np.argmax(np.mean(others, 0)))]
    res = {"selected": {f"{k[0]}|{k[1]}": v for k, v in sel.items()}, "lodo": lodo,
           "per_run": {}, "counts": {}, "params": {}, "times": {}}
    per = {}
    for key, (z, meta) in runs.items():
        ds, r = key[0], key[1]
        S = test_scores(z, ds, sel.get(key), lodo.get(ds))
        k = keep(z, "test")
        y, t = z["y|test"][k], z["t|test"][k]
        m = {name_: M.all_metrics(y, s[k], t) for name_, s in S.items()}
        Sc = test_scores(z, ds, sel.get(key), lodo.get(ds), part="cal")
        for name_ in m:
            if name_ in Sc:
                m[name_] |= {f"op_{a}": b for a, b in calib_point(Sc[name_], S[name_], z, meta["faults"]).items()}
        # temporal smoothing (Reviewer 1, comment 5)
        for name_ in ("SCDE", "Autoencoder", "LSTM-AE", "cLSTM-AE", "OneClassSVM"):
            if name_ in S:
                ss = ewma(S[name_], z["t|test"])
                m[name_ + "+EWMA"] = M.all_metrics(y, ss[k], t)
        per[key] = (S, m)
        res["per_run"][f"{ds}|{r}"] = m
        res["counts"][ds] = meta["counts"]
        res["params"][ds] = meta["gmm_params"]
        res["times"].setdefault(ds, []).append(meta["times_s"])
        if "SCDE" in S:
            Vc = views(z, "cal")
            s_cal = fuse(Vc, sel[key])
            res.setdefault("operational", {})[f"{ds}|{r}"] = operational(z, s_cal, S["SCDE"], meta["faults"], meta)
    # aggregate
    methods = sorted({mm for (_, m) in per.values() for mm in m})
    agg = {}
    for d in dsets:
        for mm in methods:
            vals = [per[k][1][mm] for k in per if k[0] == d and mm in per[k][1]]
            if vals:
                mets = [me for me in vals[0] if all(me in v for v in vals)]
                agg[f"{d}|{mm}"] = {me: (float(np.nanmean([v[me] for v in vals])), float(np.nanstd([v[me] for v in vals])))
                                    for me in mets} | {"n": len(vals)}
    res["agg"] = agg
    # ranks and tests on run-averaged values, SCDE (selected) + baselines
    main_methods = [b for b in BASELINES if f"{dsets[0]}|{b}" in agg] + (["SCDE"] if f"{dsets[0]}|SCDE" in agg else [])
    res["tests"] = {}
    for me in METRICS:
        tab = np.array([[agg[f"{d}|{mm}"][me][0] for mm in main_methods] for d in dsets])
        if len(dsets) >= 2:
            res["tests"][me] = friedman(tab) | {"methods": main_methods}
    # effect sizes vs strongest baseline (by mean AUROC) and vs selected others
    res["effects"] = {}
    for d in dsets:
        if f"{d}|SCDE" not in agg:
            continue
        bl = [b for b in BASELINES if f"{d}|{b}" in agg]
        strongest = max(bl, key=lambda b: agg[f"{d}|{b}"]["auroc"][0])
        strongest_pr = max(bl, key=lambda b: agg[f"{d}|{b}"]["aupr"][0])
        for comp in sorted({strongest, strongest_pr, "Autoencoder", "cLSTM-AE"} & set(bl)):
            rr = []
            for k_, (S, _) in per.items():
                if k_[0] != d:
                    continue
                z = runs[k_][0]
                kk = keep(z, "test")
                rr.append((z["y|test"][kk], S["SCDE"][kk], S[comp][kk]))
            res["effects"][f"{d}|{comp}"] = M.paired_delta_ci(rr, B=B) | {
                "strongest_auroc": comp == strongest, "strongest_aupr": comp == strongest_pr}
    res["env"] = env_info()
    os.makedirs(os.path.join(RES, "analysis"), exist_ok=True)
    json.dump(res, open(os.path.join(RES, "analysis", f"{name}.json"), "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    for nm in (sys.argv[1:] or ["main"]):
        r = analyze(nm)
        print(nm, "done", len(r["per_run"]), "runs")
