"""Main benchmark of the revision: 4 datasets x 5 runs, every SCDE view and every
baseline, raw scores saved for the validation, calibration and test splits.

Each run r changes the encoder seed (1000 + r), the model and EM seeds, the test
fault seed (r) and the validation pseudo-fault seed (100 + r) (Reviewer 2,
comments 1 and 2). Selection of the SCDE configuration happens afterwards in
analyze.py and uses the validation split alone (Reviewer 1, comment 3).

Usage: python exp_main.py [--datasets ...] [--runs 5]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.cluster import KMeans

import data_v2 as DV
import detectors as DT
import encoders as EN
import gmm_torch as G
from gpu import DEVICE, env_info, free, n, seed_all

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "main")
os.makedirs(OUT, exist_ok=True)
DATASETS = ["synthetic", "CPS_Triton", "CPS_Poseidon", "OSS_Ceto"]
EVAL = ("val", "cal", "test")


def timed(times, key, f, *a, **k):
    torch.cuda.synchronize()
    t0 = time.time()
    r = f(*a, **k)
    torch.cuda.synchronize()
    times[key] = round(time.time() - t0, 2)
    return r


def run_one(ds, run, enc_kind="rp", out_dir=OUT, views_only=False, enc_seed=None,
            view_set="all", build_kw=None, tag=None, d=None, dz=64):
    tag = tag or (f"{ds}_run{run}" + ("" if enc_kind == "rp" and enc_seed is None
                                       else f"_{enc_kind}{'' if enc_seed is None else enc_seed}"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, tag + ".npz")
    if os.path.exists(path):
        print("skip", tag, flush=True)
        return
    seed_all(run)
    times = {}
    d = d if d is not None else DV.build(ds, run, **(build_kw or {}))
    es = 1000 + run if enc_seed is None else enc_seed
    enc = timed(times, "encoder_fit", EN.Encoder(enc_kind, DV.W, d["D"], d=dz, seed=es).fit, d["train"]["X"])
    parts = [k for k in DV.PARTS if k in d]
    ev_parts = tuple(k for k in EVAL if k in d)
    Z = {k: enc.encode(d[k]["X"]) for k in parts}
    C = {k: d[k]["c"] for k in parts}
    ev = [(Z[k], C[k]) for k in ev_parts]
    zev = [Z[k] for k in ev_parts]
    nidx = ev_parts.index("cal")
    S = {}
    eseeds = (10 * run, 10 * run + 1, 10 * run + 2)
    params = {}
    Ks = (1, 2, 4, 6) if view_set == "all" else (6,)
    for K in Ks:
        gs = timed(times, f"cd{K}_fit", DT.cd_fit, Z["train"], C["train"], K, eseeds)
        S[f"cd{K}"] = DT.cd_scores(gs, ev)
        params[f"cd{K}"] = gs[0].n_params()
        if K == 6:
            gs6 = gs
            S["cd6_joint"] = DT.cd_joint(gs, ev)
    if view_set == "all":
        S["cd6_uncond"] = timed(times, "cd6_uncond", DT.cd_uncond, Z["train"], ev, 6, eseeds)
        S["ae"] = timed(times, "ae", DT.ae_view, Z["train"], zev, nidx, 10 * run)
        S["cae"] = timed(times, "cae", DT.cae_view, Z["train"], C["train"], ev, run)[0]
    S["hae"] = timed(times, "hae", DT.hae_view, Z["train"], C["train"], ev, run)[0]
    S["knn"] = timed(times, "knn", DT.knn_view, Z["train"], zev, 5, 8000, run)
    S["ocsvm"] = timed(times, "ocsvm", DT.ocsvm_view, Z["train"], zev, run)
    EV = ev_parts

    Bl = {}
    if views_only == "ae":
        Bl["Autoencoder"] = DT.autoencoder(Z["train"], zev, run)
        Bl["OneClassSVM"] = S["ocsvm"]
    elif views_only == "context":
        # baselines that matter for context faults (conditioned vs unconditioned);
        # IsolationForest, DLinear and PatchTST are left out to save time on a shared GPU
        X = {k: d[k]["X"] for k in parts}
        Cw = {k: d[k]["Cw"] for k in parts}
        Bl["RawDistance"] = DT.raw_distance(Z["train"], zev)
        Bl["OneClassSVM"] = S["ocsvm"]
        Bl["Autoencoder"] = DT.autoencoder(Z["train"], zev, run)
        Bl["NBM linear"] = DT.nbm_linear(Z["train"], C["train"], ev)
        Bl["LSTM-AE"] = DT.lstm_ae(X["train"], [X[k] for k in EV], run)
        Bl["cLSTM-AE"] = DT.clstm_ae(X["train"], Cw["train"], [(X[k], Cw[k]) for k in EV], run)
    elif not views_only:
        X = {k: d[k]["X"] for k in parts}
        Cw = {k: d[k]["Cw"] for k in parts}
        Bl["RawDistance"] = DT.raw_distance(Z["train"], zev)
        Bl["IsolationForest"] = timed(times, "isoforest", DT.isoforest, Z["train"], zev, run)
        Bl["OneClassSVM"] = S["ocsvm"]
        Bl["Autoencoder"] = timed(times, "autoencoder", DT.autoencoder, Z["train"], zev, run)
        Bl["NBM linear"] = DT.nbm_linear(Z["train"], C["train"], ev)
        Bl["DLinear AD"] = timed(times, "dlinear", DT.dlinear, X["train"], [X[k] for k in EV], DV.W, run)
        Bl["PatchTST AD"] = timed(times, "patchtst", DT.patchtst, X["train"], [X[k] for k in EV], DV.W, run)
        Bl["LSTM-AE"] = timed(times, "lstm_ae", DT.lstm_ae, X["train"], [X[k] for k in EV], run)
        Bl["cLSTM-AE"] = timed(times, "clstm_ae", DT.clstm_ae, X["train"], Cw["train"],
                               [(X[k], Cw[k]) for k in EV], run)

    # regimes: k-means on calibration covariates (submitted) and the posterior of
    # the cd6 mixture (revision)
    km = KMeans(4, n_init=10, random_state=run).fit(n(C["cal"]))
    reg = {f"km_{k}": km.predict(n(C[k])) for k in EV}
    for k in EV:
        reg[f"gp_{k}"] = n(G.regime_posterior(gs6[0], C[k], Z[k].shape[1]))

    arr = {}
    for name, lst in S.items():
        for k, v in zip(EV, lst):
            arr[f"V|{name}|{k}"] = np.asarray(v, np.float64)
    for name, lst in Bl.items():
        for k, v in zip(EV, lst):
            arr[f"B|{name}|{k}"] = np.asarray(v, np.float64)
    for k in EV:
        arr[f"y|{k}"], arr[f"amb|{k}"], arr[f"t|{k}"] = d[k]["y"], d[k]["amb"], d[k]["t"]
        arr[f"c|{k}"] = n(C[k])
        arr[f"reg|km|{k}"], arr[f"reg|gp|{k}"] = reg[f"km_{k}"], reg[f"gp_{k}"]
    np.savez_compressed(path, **arr)
    meta = {"dataset": ds, "run": run, "encoder": enc_kind, "encoder_seed": es, "counts": DV.counts(d), "build_kw": build_kw or {}, "view_set": view_set,
            "D": d["D"], "p": d["p"], "d": enc.d, "gmm_params": params, "faults": d["faults"],
            "times_s": times, "env": env_info(), "cov_names": d["cov"],
            "muC": np.asarray(d.get("muC", np.zeros(d["p"]))).tolist(),
            "sdC": np.asarray(d.get("sdC", np.ones(d["p"]))).tolist()}
    json.dump(meta, open(path.replace(".npz", ".json"), "w"), indent=1, default=float)
    print(f"done {tag} counts={meta['counts']} t={sum(times.values()):.0f}s", flush=True)
    del d, Z, C, S, Bl
    free()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    print(env_info(), flush=True)
    for r in range(a.runs):
        for ds in a.datasets:
            run_one(ds, r)
