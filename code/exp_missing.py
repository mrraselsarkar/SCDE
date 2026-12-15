"""Missing and drifting covariates at test time (Reviewer 1, comment 5).

Perturbations of the test-part covariate stream (standardized units):
  mcar_q    : every covariate value missing at random with probability q
              (q = 0.1, 0.3, 0.5; the submitted experiment);
  outage_L  : the weather covariates (wave, wind, temperature, pressure; all three
              covariates of the synthetic stream) are missing in blocks of L steps
              (L = 12, 72, 288, 864, i.e. 1 h to 3 days) that cover ~30 % of the
              test part;
  drift_v_d : a linear bias grows from 0 to d SD over the test part on one
              covariate (v = operating speed or wave height; d = 0.5, 1, 2).
Missing values are handled by training-median imputation ("median", the
submitted choice), last observation carried forward ("locf"), or exact
marginalisation in the mixture ("marg", conditional density view; the neural
views fall back to the median there).

Reported per method: AUROC, AUPR and the healthy false-alarm rate at the clean
calibration threshold (alpha = 0.05).

Usage: python exp_missing.py
"""
import json
import os

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import data_v2 as DV
import detectors as DT
import encoders as EN
from gpu import DEVICE, env_info, free, n, seed_all

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "missing")
os.makedirs(OUT, exist_ok=True)
MAIN = os.path.join(HERE, "..", "results", "main")
DATASETS = ["synthetic", "CPS_Triton", "CPS_Poseidon", "OSS_Ceto"]
SPEED = {"CPS_Triton": "Ship_SpeedOverGround", "CPS_Poseidon": "Ship_SpeedOverGround",
         "OSS_Ceto": "Ship_SpeedOverGround", "synthetic": "c0"}
WAVE = {"CPS_Triton": "Weather_WaveHeight", "CPS_Poseidon": "Weather_WaveHeight",
        "OSS_Ceto": "Weather_WaveHeight", "synthetic": "c1"}


def perturbations(d, rng):
    Cs, part = d["Cs"], d["part"]
    T, p = Cs.shape
    te = part == 3
    cov = d["cov"]
    weather = [i for i, c in enumerate(cov) if c.startswith("Weather_")] or list(range(p))
    out = {}
    for q in (0.1, 0.3, 0.5):
        A = Cs.copy()
        m = (rng.random(A.shape) < q) & te[:, None]
        A[m] = np.nan
        out[f"mcar_{q}"] = A
    tidx = np.where(te)[0]
    for L in (12, 72, 288, 864):
        A = Cs.copy()
        nb = max(1, int(0.3 * len(tidx) / L))
        starts = rng.choice(np.arange(tidx[0], tidx[-1] - L), size=nb, replace=False)
        for s in starts:
            A[s:s + L, weather] = np.nan
        out[f"outage_{L}"] = A
    for vname, col in (("speed", SPEED[d["name"]]), ("wave", WAVE[d["name"]])):
        j = cov.index(col)
        for dd in (0.5, 1.0, 2.0):
            A = Cs.copy()
            A[tidx, j] += np.linspace(0, dd, len(tidx))
            out[f"drift_{vname}_{dd}"] = A
    return out


def fill(A, med, how):
    B = A.copy()
    if how == "locf":
        for j in range(B.shape[1]):
            col = B[:, j]
            idx = np.where(~np.isnan(col), np.arange(len(col)), 0)
            np.maximum.accumulate(idx, out=idx)
            col = col[idx]
            col[np.isnan(col)] = med[j]
            B[:, j] = col
    B = np.where(np.isnan(B), med[None, :], B)
    return B


def main(runs=3):
    res = {}
    for r in range(runs):
        for ds in DATASETS:
            seed_all(r)
            d = DV.build(ds, r)
            enc = EN.Encoder("rp", DV.W, d["D"], seed=1000 + r).fit(d["train"]["X"])
            Z = {k: enc.encode(d[k]["X"]) for k in ("train", "cal", "test")}
            C = {k: d[k]["c"] for k in ("train", "cal", "test")}
            tt = d["test"]["t"]
            y, keep = d["test"]["y"], ~d["test"]["amb"]
            mainz = np.load(os.path.join(MAIN, f"{ds}_run{r}.npz"))
            gs = DT.cd_fit(Z["train"], C["train"], 6, (10 * r, 10 * r + 1, 10 * r + 2))
            hae_s, hae_m = DT.hae_view(Z["train"], C["train"], [(Z["cal"], C["cal"]), (Z["test"], C["test"])], r)
            Xtr, Cwtr = d["train"]["X"], d["train"]["Cw"]
            torch.manual_seed(r)
            cl = DT._train(DT._LSTMAE(d["D"], d["p"]).to(DEVICE),
                           lambda m, b: torch.nn.functional.mse_loss(m(b[0], b[1]), b[0]),
                           [Xtr, Cwtr], 15, r)

            def scores(c_end, Cw, obs=None):
                cd = DT.cd_scores(gs, [(Z["test"], c_end)], None if obs is None else [obs])[0]
                hae = DT.hae_score(hae_m, Z["test"], c_end)
                clstm = DT._recon_scores(cl, [(d["test"]["X"], Cw)], True)[0]
                nbm = DT.nbm_linear(Z["train"], C["train"], [(Z["test"], c_end)])[0]
                return {"cd6": cd, "hae": hae, "cLSTM-AE": clstm, "NBM linear": nbm}

            clean = scores(C["test"], d["test"]["Cw"])
            # calibration thresholds (clean)
            cal = {"cd6": DT.cd_scores(gs, [(Z["cal"], C["cal"])])[0],
                   "hae": DT.hae_score(hae_m, Z["cal"], C["cal"]),
                   "cLSTM-AE": DT._recon_scores(cl, [(d["cal"]["X"], d["cal"]["Cw"])], True)[0],
                   "NBM linear": DT.nbm_linear(Z["train"], C["train"], [(Z["cal"], C["cal"])])[0]}
            # fixed-configuration fusion pieces that ignore covariates
            other = {v: (mainz[f"V|{v}|cal"], mainz[f"V|{v}|test"]) for v in ("knn", "ocsvm")}

            def rn(c_, x):
                med = np.median(c_)
                return (x - med) / (np.subtract(*np.quantile(c_, [.75, .25])) + 1e-9)

            def evaluate(sc):
                out = {}
                fixed_cal = rn(cal["cd6"], cal["cd6"]) + rn(cal["hae"], cal["hae"]) + \
                    sum(rn(a, a) for a, _ in other.values())
                fixed = rn(cal["cd6"], sc["cd6"]) + rn(cal["hae"], sc["hae"]) + \
                    sum(rn(a, b) for a, b in other.values())
                allm = dict(sc) | {"SCDE-fixed": fixed}
                calm = dict(cal) | {"SCDE-fixed": fixed_cal}
                for k, s in allm.items():
                    thr = np.quantile(calm[k], 0.95)
                    out[k] = {"auroc": roc_auc_score(y[keep], s[keep]),
                              "aupr": average_precision_score(y[keep], s[keep]),
                              "far": float((s[keep & (y == 0)] > thr).mean())}
                return out

            R = {"clean": evaluate(clean)}
            rng = np.random.default_rng(500 + r)
            med = d["c_train_median"]
            for pname, A in perturbations(d, rng).items():
                obs_t = ~np.isnan(A[tt])
                for how in (("median", "locf", "marg") if not pname.startswith("drift") else ("none",)):
                    B = fill(A, med, "locf" if how == "locf" else "median")
                    c_end = torch.as_tensor(B[tt], dtype=torch.float32, device=DEVICE)
                    Cw = torch.as_tensor(B[tt[:, None] + np.arange(-DV.W + 1, 1)], dtype=torch.float32, device=DEVICE)
                    sc = scores(c_end, Cw)
                    if how == "marg":
                        sc["cd6"] = DT.cd_scores(gs, [(Z["test"], c_end)],
                                                 [torch.as_tensor(obs_t, device=DEVICE)])[0]
                    R[f"{pname}|{how}"] = evaluate(sc)
            res[f"{ds}|{r}"] = R
            print("done", ds, r, {k: round(v["auroc"], 3) for k, v in R["clean"].items()}, flush=True)
            json.dump(res | {"env": env_info()}, open(os.path.join(OUT, "missing.json"), "w"), indent=1, default=float)
            del d, Z, C
            free()


if __name__ == "__main__":
    main()
