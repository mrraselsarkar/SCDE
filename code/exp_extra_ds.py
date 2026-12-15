"""Additional-dataset study: SCDE and the nine baselines on DB_Ship1, ARC_Gloria and
the MEF test bench, and with --datasets RoRo_Ferry_1min --out ../results/extra_ds2 on the
Ro-Ro ferry (see README.md).

Same pipeline as exp_main.py: for run r the encoder seed is 1000 + r, the model seeds
follow exp_main.run_one, test faults use seed r and validation pseudo-faults 100 + r
(vessels), MEF keeps its real test labels. Results go to results/extra_ds/; existing
results are skipped, so the script is resumable.

GPU: window gathering, encoder, mixture models (EM), autoencoder, LSTM-AE, cLSTM-AE,
DLinear, PatchTST, NBM, k-NN, OCSVM and score computation (as in exp_main). CPU:
reading the npz files, gap interpolation, split masks, fault bookkeeping, k-means for
the regimes, IsolationForest (sklearn) and the json/npz writing.

Usage: python exp_extra_ds.py [--datasets DB_Ship1 ...] [--runs 5]
"""
import argparse
import os

import data_extra as DE
import exp_main as EM
from gpu import env_info

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "extra_ds")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DE.DATASETS)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default=OUT, help="result folder (round 2: results/extra_ds2)")
    a = ap.parse_args()
    OUT = a.out
    print(env_info(), flush=True)
    os.makedirs(OUT, exist_ok=True)
    for r in range(a.runs):
        for ds in a.datasets:
            if os.path.exists(os.path.join(OUT, f"{ds}_run{r}.npz")):
                print("skip", ds, r, flush=True)
                continue
            d = DE.build(ds, r)
            EM.run_one(ds, r, out_dir=OUT, d=d)
            del d
