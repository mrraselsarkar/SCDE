"""Sensitivity studies under the revised protocol (2 runs each), so that every
number of the revised paper comes from one protocol (Reviewer 2, comment 1).

trainfrac : the most recent 10, 25 or 50 % of the training windows (Reviewer 2,
            comment 2: sample-size sensitivity, windows per mixture parameter).
width     : encoder width d = 16, 32, 128 (64 is the main setting).
contam    : 1 % and 5 % of the training steps carry injected faults; SCDE and the
            Autoencoder and one-class SVM baselines are all trained on the same
            contaminated data.
knn       : neighbour count m = 1, 3, 10, 20 of the kNN view (5 is the main setting).

Views computed: the fixed set (cd6, hae, knn, ocsvm) plus the Autoencoder baseline.

Usage: python exp_sens.py trainfrac width contam knn
"""
import json
import os
import sys

import numpy as np
import torch

import data_v2 as DV
import detectors as DT
import encoders as EN
from exp_main import DATASETS, run_one
from gpu import DEVICE, env_info, n

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "sens")
RUNS = (0, 1)


def _subset(part, idx):
    out = {}
    for k, v in part.items():
        if torch.is_tensor(v):
            out[k] = v[torch.as_tensor(idx, device=v.device)]
        else:
            out[k] = np.asarray(v)[idx]
    return out


def trainfrac():
    for r in RUNS:
        for ds in DATASETS:
            d = DV.build(ds, r)
            N = len(d["train"]["y"])
            for f in (0.1, 0.25, 0.5):
                dd = dict(d)
                dd["train"] = _subset(d["train"], np.arange(N - int(f * N), N))
                run_one(ds, r, out_dir=OUT, views_only="ae", view_set="fixed", d=dd, tag=f"{ds}_run{r}_frac{f}")


def width():
    for r in RUNS:
        for ds in DATASETS:
            d = DV.build(ds, r)
            for dz in (32, 128):
                run_one(ds, r, out_dir=OUT, views_only="ae", view_set="fixed", d=d, dz=dz, tag=f"{ds}_run{r}_d{dz}")


def contam():
    for r in RUNS:
        for ds in DATASETS:
            for c in (0.01, 0.05):
                run_one(ds, r, out_dir=OUT, views_only="ae", view_set="fixed", build_kw={"contam": c},
                        tag=f"{ds}_run{r}_contam{c}")


def knn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    res = {}
    for r in RUNS:
        for ds in DATASETS:
            d = DV.build(ds, r)
            enc = EN.Encoder("rp", DV.W, d["D"], seed=1000 + r).fit(d["train"]["X"])
            zt, zz = enc.encode(d["train"]["X"]), enc.encode(d["test"]["X"])
            y, k = d["test"]["y"], ~d["test"]["amb"]
            for m in (1, 3, 5, 10, 20):
                s = DT.knn_view(zt, [zz], m, 8000, r)[0]
                res[f"{ds}|{r}|{m}"] = {"auroc": roc_auc_score(y[k], s[k]), "aupr": average_precision_score(y[k], s[k])}
            print(ds, r, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res | {"env": env_info()}, open(os.path.join(OUT, "knn.json"), "w"), indent=1)


if __name__ == "__main__":
    print(env_info(), flush=True)
    for job in sys.argv[1:]:
        globals()[job]()
