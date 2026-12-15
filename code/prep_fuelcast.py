"""Read the FuelCast parquet files in a separate process (pyarrow and torch clash on
this machine) and cache the raw machinery and covariate arrays WITH their missing
values, plus gap statistics. CPU only: file input/output and run-length counting.

Usage: python prep_fuelcast.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "fuelcast")
from fuelcast_channels import MACHINERY, COVARIATES  # noqa: E402  (FuelCast channel lists)

SHIPS = ["CPS_Triton", "CPS_Poseidon", "OSS_Ceto"]


def runs(na):
    d = np.diff(np.r_[0, na.astype(int), 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return en - st


def main():
    stats = {}
    for s in SHIPS:
        df = pd.read_parquet(os.path.join(DATA, s + ".parquet"))
        df = df[df["index"].notna()].reset_index(drop=True)      # trailing rows without an index
        mach = [c for c in MACHINERY if c in df.columns]
        cov = [c for c in COVARIATES if c in df.columns]
        X = df[mach].apply(pd.to_numeric, errors="coerce").values.astype("float64")
        C = df[cov].apply(pd.to_numeric, errors="coerce").values.astype("float64")
        np.savez(os.path.join(DATA, s + "_raw.npz"), X=X, C=C,
                 mach=np.array(mach), cov=np.array(cov))
        st = {"rows": int(len(df)), "D": len(mach), "p": len(cov), "channels": {}}
        for name, col in list(zip(mach, X.T)) + list(zip(cov, C.T)):
            na = np.isnan(col)
            L = runs(na)
            st["channels"][name] = {
                "missing_pct": round(100 * float(na.mean()), 2),
                "n_gaps": int(len(L)),
                "max_gap_steps": int(L.max()) if len(L) else 0,
                "gaps_over_12_steps": int((L > 12).sum()),
                "steps_in_gaps_over_12": int(L[L > 12].sum()),
            }
        anyna = np.isnan(X).any(1) | np.isnan(C).any(1)
        L = runs(anyna)
        st["any_channel"] = {"missing_pct": round(100 * float(anyna.mean()), 2),
                             "n_gaps": int(len(L)), "max_gap_steps": int(L.max()) if len(L) else 0,
                             "gaps_over_12_steps": int((L > 12).sum())}
        stats[s] = st
        print(f"{s}: rows={len(df)} D={len(mach)} p={len(cov)} any-missing={st['any_channel']}")
    json.dump(stats, open(os.path.join(DATA, "gap_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
