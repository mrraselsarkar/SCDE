"""Prepare the Marine Engine Fault (MEF) test-bench dataset at its native sampling rate.
CPU only. The files are NOT resampled.

Usage (downloads are untrusted data; run with -I and pass the unzipped folder):
  python -I prep_extra_mef.py <raw_dir>/Marine_Engine_Fault_Data
Writes data/extra/MEF_raw.npz and data/extra/MEF_meta.json.
"""
import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_extra_common import EXTRA, dump_json, greedy_dedupe, runs, valid_and_windows  # noqa: E402

SENTINEL = 999.0   # logger error value in several temperature channels

X_CAND = {  # full name -> reason it is a measured machinery channel
    "Engine Speed": "measured (pick-up), rpm",
    "Max. In-Cylinder Press. No.1": "measured cylinder pressure, peak per cycle",
    "Max. In-Cylinder Press. No.2": "measured cylinder pressure, peak per cycle",
    "Max. In-Cylinder Press. No.3": "measured cylinder pressure, peak per cycle",
    "Charge Air Press.": "measured", "Fuel Flow": "measured (flow meter)",
    "No.1 Exh.Gas Temp.": "measured", "No.2 Exh.Gas Temp.": "measured", "No.3 Exh.Gas Temp.": "measured",
    "Exh.Gas Temp. Turbine In": "measured", "Exh.Gas Temp. Turbine Out": "measured",
    "Cooling Water Temp. Engine In": "measured", "Cooling Water Temp. Engine Out I": "measured",
    "Cooling Water Temp. Engine Out II": "measured", "Cooling Water Temp. Engine Out III": "measured",
    "LO Temp. Engine In": "measured", "LO Temp. Engine Out": "measured",
    "Charge Air IC Air Temp. In": "measured", "Charge Air IC Air Temp. Out": "measured",
    "Charge Air IC Cooling Water Temp. Out": "measured", "Fuel Temp.": "measured",
    "LO Temp. TCH In": "measured", "LO Temp. TCH Out": "measured", "Fuel Oil Temp. Flow meter In": "measured",
    "LO Circulating Pump Press.": "measured (raw voltage, V)", "Fuel transfer pump Press.": "measured (raw voltage, V)",
    "Fresh Cooling Water Press.": "measured (raw voltage, V)", "Sea Cooling Water Press.": "measured (raw voltage, V)",
    "TCH LO pump Press.": "measured (raw voltage, V)", "Fuel Injector Cooling Oil Press.": "measured (raw voltage, V)",
    "Engine Cooling water flow": "measured", "LO Cooling water flow": "measured",
    "Charge Air IC Cooling water flow": "measured", "TCH LO Cooling water flow": "measured",
}
C_CAND = {
    "Water Brake Weight": "load: water-brake weight (kgf)",
    "Engine room Temp.": "ambient: engine room air temperature",
    "LO Cooling Water Temp. In": "cooling water inlet temperature (LO cooler circuit)",
    "Charge Air IC Cooling Water Temp. In": "cooling water inlet temperature (charge-air cooler circuit)",
}
EXCLUDED = {
    "Min. In-Cylinder Press. No.1": "constant (0.101 MPa) in every file",
    "Min. In-Cylinder Press. No.2": "constant (0.101 MPa) in every file",
    "Min. In-Cylinder Press. No.3": "constant (0.101 MPa) in every file",
    "Compressor Filter Loss": "not recorded (empty) in 5 of 15 scenario files and in the baseline file; would invalidate those files",
    "Turbine Back Pressure": "not recorded (empty) in 5 of 15 scenario files and in the baseline file; would invalidate those files",
    "LO Cooling Water Temp. Out": "logger error value 999 in 3.2% of rows and implausible values (-188 to 673 C)",
    "Total Input Energy": "derived (fuel flow times heating value)",
    "Indicated Work No.1": "derived from cylinder pressure", "Indicated Work No.2": "derived", "Indicated Work No.3": "derived",
    "Total Indicated work": "derived", "Effective Work No.1": "derived", "Effective Work No.2": "derived",
    "Effective Work No.3": "derived", "Total Effective Work": "derived",
    "Shaft Torque": "derived (brake weight times lever arm)", "Shaft Power": "derived (torque times speed)",
    "Mechanical Loss": "derived", "Loss with cooling water": "derived", "Loss with LO": "derived",
    "Loss in Charge Air IC": "derived", "Loss with TCH LO": "derived (constant zero)",
    "Total Heat Loss in Heat Exchangers": "derived", "Exh.Gas Vol. Flow (From Engine Speed)": "derived from engine speed",
    "Exh. Gas Mass Flow": "derived", "Exh.Gas Total Power": "derived", "TCH Power": "derived",
    "Exh.Gas Power": "derived", "Other Loss": "derived (constant zero)", "Mechanical Efficiency": "derived",
    "Indicated Efficiency": "derived", "Effective Efficiency": "derived",
    "Time_abs": "time", "Time_rel": "time", "Time": "time", "Anomaly State": "label",
}


def read3(path):
    """CSV with a 3-row header (names, symbols, units). Returns DataFrame, units dict."""
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        names = next(r)
        next(r)
        units = dict(zip(names, next(r)))
    df = pd.read_csv(path, header=0, skiprows=[1, 2], encoding="utf-8")
    return df, units


def main(root):
    idx = pd.read_csv(os.path.join(root, "dataset_index.csv"))
    files = ["Reference_Data.csv"] + [f for f in idx.file_name if f != "Reference_Data.csv"]
    ix = idx.set_index("file_name")
    scen_of = {"AC_Fouling": "Air-cooler fouling", "AF_Clogging": "Compressor air-filter clogging",
               "Injector_Nozzle": "Injection-valve nozzle clogging", "Pump_Cavitation": "Cooling-water pump cavitation",
               "Turbine_Degradation": "Turbine degradation"}
    Xs, Cs, ys, segs, ts = [], [], [], [], []
    seg_names, scenario, load, load_label, files_info = [], [], [], [], []
    units = {}
    mach, cov = list(X_CAND), list(C_CAND)
    for k, fn in enumerate(files):
        df, un = read3(os.path.join(root, fn))
        units.update(un)
        df = df.copy()
        sent = {}
        for c in mach + cov:
            m = df[c] >= SENTINEL
            if m.any():
                sent[c] = int(m.sum())
                df.loc[m, c] = np.nan
        tcol = "Time_rel" if "Time_rel" in df else "Time"
        t = df[tcol].values.astype("float64")
        y = df["Anomaly State"].values.astype("int8") if "Anomaly State" in df else np.zeros(len(df), "int8")
        Xs.append(df[mach].values.astype("float64"))
        Cs.append(df[cov].values.astype("float64"))
        ys.append(y)
        segs.append(np.full(len(df), k, "int16"))
        ts.append(t)
        stem = os.path.splitext(os.path.basename(fn))[0]
        seg_names.append(stem)
        top = fn.split("/")[0]
        scenario.append("Baseline (reference)" if fn == "Reference_Data.csv" else scen_of[top])
        nom = str(ix.loc[fn, "nominal_load"])
        if nom.endswith("%") and "," not in nom:
            load.append(float(nom[:-1]))
        else:
            load.append(np.nan)
        load_label.append(nom)
        dt = np.diff(t)
        files_info.append({
            "index": k, "file": fn, "scenario": scenario[-1], "nominal_load": nom,
            "severity_or_program": None if pd.isna(ix.loc[fn, "severity_or_program"]) else str(ix.loc[fn, "severity_or_program"]),
            "rows": int(len(df)), "rows_anomaly_state_0": int((y == 0).sum()), "rows_anomaly_state_1": int((y == 1).sum()),
            "first_anomaly_row": int(np.argmax(y == 1)) if (y == 1).any() and (y == 0).any() else None,
            "duration_s": float(t[-1] - t[0]), "mean_step_s": round(float(dt.mean()), 3),
            "step_share_1s_2s_3s": [round(float((dt == v).mean()), 3) for v in (1, 2, 3)],
            "brake_weight_kgf_p5_p50_p95": [round(float(v), 1) for v in np.nanpercentile(df["Water Brake Weight"], [5, 50, 95])],
            "engine_speed_rpm_p5_p50_p95": [round(float(v), 1) for v in np.nanpercentile(df["Engine Speed"], [5, 50, 95])],
            "sentinel_999_rows_set_to_nan": sent,
            "dPf_dPex_recorded": bool(df["Compressor Filter Loss"].notna().any()) if "Compressor Filter Loss" in df else False,
        })
    X, C = np.concatenate(Xs), np.concatenate(Cs)
    # near duplicates among X (|corr| > 0.999); the first channel of a pair is kept
    df_all = pd.DataFrame(X, columns=mach)
    kept, dropped = greedy_dedupe(df_all, mach)
    excl = dict(EXCLUDED)
    for c, (k, r) in dropped.items():
        excl[c] = f"near-duplicate of {k} (|corr|={r:.5f})"
    keep_ix = [mach.index(c) for c in kept]
    X = X[:, keep_ix]
    mach = kept
    y, seg, t = np.concatenate(ys), np.concatenate(segs), np.concatenate(ts)
    np.savez(os.path.join(EXTRA, "MEF_raw.npz"), X=X, C=C, y_real=y.astype("int8"), seg=seg,
             seg_names=np.array(seg_names), scenario=np.array(scenario), load=np.array(load, dtype="float64"),
             mach=np.array(mach), cov=np.array(cov), load_label=np.array(load_label), t_s=t)
    # gap rule inside every file (rows are the steps; no resampling)
    tot_valid = tot_win = tot_win_y = 0
    for fi, info in enumerate(files_info):
        m = seg == fi
        valid, nv, nw, nb = valid_and_windows(X[m], C[m])
        # windows that contain at least one anomaly row
        yy = y[m]
        cv = np.r_[0, np.cumsum(~valid)]
        cy = np.r_[0, np.cumsum(yy)]
        e = np.arange(23, m.sum())
        ok = (cv[e + 1] - cv[e - 23]) == 0
        nwy = int((ok & ((cy[e + 1] - cy[e - 23]) > 0)).sum()) if m.sum() >= 24 else 0
        info.update({"valid_rows_after_gap_rule": nv, "windows_24": nw, "windows_24_with_anomaly_row": nwy,
                     "missing_pct_any_channel": round(100 * float(np.isnan(np.c_[X[m], C[m]]).any(1).mean()), 2)})
        tot_valid += nv
        tot_win += nw
        tot_win_y += nwy
    miss = {c: round(100 * float(np.isnan(col).mean()), 3) for c, col in zip(mach + cov, list(X.T) + list(C.T))}
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    meta = {
        "name": "MEF", "dataset": "Marine Engine Fault Dataset (Matsui Iron Works MU323DGSC test-bench engine)",
        "source_url": "https://zenodo.org/api/records/19857425/files/Marine_Engine_Fault_Data_v1.zip/content",
        "record": "https://zenodo.org/records/19857425", "doi": "10.5281/zenodo.19857425", "license": "CC BY 4.0",
        "md5_zip": "f4d246c1bb46e05b26e56221acc2606c (verified)",
        "native_sampling": "logged about every 1.5 s (Time_rel in whole seconds: steps of 1 s and 2 s alternate, "
                           "occasionally 3 s); no resampling applied",
        "rows_total": int(len(y)), "files": len(files), "rows_anomaly_0": n0, "rows_anomaly_1": n1,
        "baseline_file_label": "Reference_Data.csv has no Anomaly State column: y_real set to 0 for all its rows",
        "injector_files": "two Injector_Nozzle files are anomalous only (y_real = 1 for all rows)",
        "D": len(mach), "p": len(cov), "machinery_channels": [{"name": c, "unit": units.get(c, ""), "kind": X_CAND[c]} for c in mach],
        "covariate_channels": [{"name": c, "unit": units.get(c, ""), "kind": C_CAND[c]} for c in cov],
        "excluded": excl,
        "nan_rules": [f"values >= {SENTINEL:g} in X and C channels set to NaN (logger error value); counts per file in files[*].sentinel_999_rows_set_to_nan"],
        "engine_off_rule": "not applicable: the bench engine ran at 260-405 rpm in all rows (no engine-off rows)",
        "missing_pct_per_channel": miss,
        "valid_rows_after_gap_rule_total": tot_valid, "windows_24_total": tot_win,
        "windows_24_with_anomaly_row_total": tot_win_y,
        "files_detail": files_info,
        "notes": ["Pressure channels Pl_* are raw voltages, not engineering units.",
                  "Water Brake Weight is the load covariate; Engine Speed stays in X (it responds to load on the bench).",
                  "Pmax cylinder pressures are peak values extracted from the cylinder pressure trace and are kept as measured."],
    }
    dump_json(meta, os.path.join(EXTRA, "MEF_meta.json"))
    print(f"MEF rows={len(y)} D={len(mach)} p={len(cov)} y0={n0} y1={n1} valid={tot_valid} windows24={tot_win}")
    print("dropped dup:", dropped)
    print("missing>0:", {k: v for k, v in miss.items() if v > 0})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    os.makedirs(EXTRA, exist_ok=True)
    main(sys.argv[1])
