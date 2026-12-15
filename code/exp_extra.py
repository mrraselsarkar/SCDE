"""Follow-up experiments of the revision.

encoder : learned encoders (PCA, MLP autoencoder) against the random projection,
          4 datasets x 3 runs, plus information retention (Reviewer 1, comment 1).
encseed : 10 random-projection seeds with fixed faults and model seeds (Reviewer 2,
          comment 2).
context : faults visible only relative to the operating context, 4 datasets x 3
          runs, all views and baselines (Reviewer 1, comment 4).
ladder  : protocol ladder from the submitted protocol to the revised one, one
          change at a time, 3 vessels x 3 runs (Reviewer 1, comment 2).

Usage: python exp_extra.py encoder|encseed|context|ladder
"""
import json
import os
import sys

import torch

import data_v2 as DV
import encoders as EN
from exp_main import DATASETS, run_one
from gpu import DEVICE, env_info

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

LADDER = {
    "L0": dict(policy="orig", split="block", purge=0, strict=False, faults="orig"),
    "L1": dict(policy="orig", split="block", purge=24, strict=True, faults="orig"),
    "L2": dict(policy="v2", split="block", purge=24, strict=True, faults="orig"),
    "L3": dict(policy="v2", split="chrono", purge=24, strict=True, faults="orig"),
}


def encoder():
    out = os.path.join(RES, "encoder")
    ret = {}
    for ds in DATASETS:
        d = DV.build(ds, 0)
        healthy = torch.as_tensor(d["test"]["y"] == 0, device=DEVICE)
        for kind in ("rp", "pca", "ae"):
            e = EN.Encoder(kind, DV.W, d["D"], seed=1000).fit(d["train"]["X"])
            ret[f"{ds}|{kind}"] = EN.retention(e, d["train"]["X"], d["test"]["X"][healthy])
            print(ds, kind, ret[f"{ds}|{kind}"], flush=True)
        del d
    os.makedirs(out, exist_ok=True)
    json.dump(ret | {"env": env_info()}, open(os.path.join(out, "retention.json"), "w"), indent=1)
    for r in range(3):
        for ds in DATASETS:
            for kind in ("pca", "ae"):
                run_one(ds, r, enc_kind=kind, out_dir=out, views_only="ae", view_set="fixed")


def encseed():
    out = os.path.join(RES, "encseed")
    for ds in DATASETS:
        for s in range(2000, 2005 if ds == "CPS_Poseidon" else 2010):
            run_one(ds, 0, out_dir=out, views_only="ae", enc_seed=s, view_set="fixed",
                    tag=f"{ds}_seed{s}")


def context():
    out = os.path.join(RES, "context")
    for r in range(3):
        for ds in DATASETS:
            run_one(ds, r, out_dir=out, views_only="context", build_kw={"faults": "context"})


def ladder():
    out = os.path.join(RES, "ladder")
    for r in range(2):
        for ds in DV.SHIPS:
            for L, kw in LADDER.items():
                run_one(ds, r, out_dir=out, views_only="ae", view_set="fixed", build_kw=kw,
                        tag=f"{ds}_run{r}_{L}")


if __name__ == "__main__":
    print(env_info(), flush=True)
    for job in sys.argv[1:]:
        globals()[job]()
