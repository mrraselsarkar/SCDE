"""Prepare the two vessel datasets (DataBio fishing ship 1, ARC Gloria main engine) on regular
5-minute and 1-minute grids in the FuelCast npz format (X, C, mach, cov). CPU only.

Usage (downloads are untrusted data; run with -I and pass the raw directories):
  python -I prep_extra_vessel.py <raw_databio_dir> <raw_arc_gloria_dir> [out_dir]
Run from anywhere. Writes <NAME>_raw.npz (5 min), <NAME>_raw_1min.npz and <NAME>_meta.json.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_extra_common import (EXTRA, bin_mean, dump_json, gap_stats, greedy_dedupe,  # noqa: E402
                               read_xlsx_rows, valid_and_windows)

GRIDS = {"5min": 300, "1min": 60}

# ---------------------------------------------------------------- DataBio rules
DB_C = ["ship_speed_actual", "Ship_SpeedLOG", "wind_velocity", "draught_aft_side",
        "draught_fore_side", "propeller_pitch"]
DB_C_ROLE = {"ship_speed_actual": "speed over ground (GPS), knot", "Ship_SpeedLOG": "speed through water (log), knot",
             "wind_velocity": "relative wind speed measured on board, knot",
             "draught_aft_side": "draft aft, m", "draught_fore_side": "draft fore, m",
             "propeller_pitch": "controllable-pitch propeller setting (operating point), %"}
DB_EXCL_REGEX = [
    (r"^Fish_hold_temp", "not machinery: fish hold cargo temperature"),
    (r"^DG_\d_condition$", "status flag (generator on/off)"),
    (r"^bypass_valve_control$", "status flag (0 or 1000)"),
    (r"^cyl\d_exh_gas_temp_deviation$", "derived: deviation of a cylinder from the cylinder mean"),
    (r"^cyl_exh_gas_temp_mean$", "derived: mean of the cylinder exhaust temperatures"),
    (r"^FO_consumption_kg_NM$", "derived: fuel per nautical mile (uses speed over ground)"),
    (r"^Specific_FO_consumption$", "derived: fuel per shaft energy"),
    (r"^fueloil_consumption_total$", "cumulative or derived total"),
    (r"^available_max_power$", "control-system limit, not a measurement"),
    (r"^ship_inclination$", "ship attitude, neither machinery nor an environmental covariate of the paper"),
    (r"^ship_wind_angle$", "relative wind angle (circular quantity); wind speed alone is used when it varies"),
    (r"^FO_density$|^FO_density_variation$|^specific_grav_ref_temp$", "configured constant, not a measurement"),
]
MIN_UNIQ = 21          # fewer distinct values than this while the engine runs: status or ordinal index


def read_units_databio(path):
    rows = list(read_xlsx_rows(path).values())[0]
    u = {}
    for r in rows[1:]:
        if len(r) >= 2:
            u[r[0]] = r[1] if len(r[1]) <= 10 else ""
    return u


def apply_engine_off(df, rpm_col, frac=0.10):
    rpm = df[rpm_col].values
    p99 = float(np.nanpercentile(rpm, 99))
    thr = frac * p99
    run = np.where(np.isnan(rpm), False, rpm >= thr)
    return run, p99, thr


def select_channels(df, run, cand_x, c_names, excl_regex, protected=()):
    """Return X list, C list, exclusions {col: reason}."""
    excl = {}
    for c in list(cand_x):
        for rx, why in excl_regex:
            if re.search(rx, c):
                excl[c] = why
                cand_x.remove(c)
                break
    r = df[run]
    keep = []
    for c in cand_x + [x for x in c_names if x in df.columns and x not in cand_x]:
        if c in protected:
            keep.append(c)
            continue
        s = r[c]
        if s.isna().all():
            excl[c] = "empty (all values missing)"
        elif s.isna().mean() > 0.5:
            excl[c] = f"{100 * s.isna().mean():.1f}% missing while the engine runs"
        elif s.nunique() <= 1 or float(np.nanstd(s.values)) == 0:
            excl[c] = "constant while the engine runs"
        elif s.nunique() < MIN_UNIQ:
            excl[c] = f"only {s.nunique()} distinct values while the engine runs (status or ordinal index)"
        else:
            keep.append(c)
    return keep, excl


def finish(name, df, ts, mach, cov, units, meta, alt_drops=None):
    """df holds engine-off-masked columns. Writes npz for both grids and the meta file."""
    t_ns = ts.astype("datetime64[ns]").astype(np.int64)
    V = df[mach + cov].values.astype("float64")
    meta["grids"] = {}
    for gname, step in GRIDS.items():
        t0, B = bin_mean(t_ns, V, step)
        X, C = B[:, :len(mach)], B[:, len(mach):]
        fn = f"{name}_raw.npz" if gname == "5min" else f"{name}_raw_1min.npz"
        np.savez(os.path.join(EXTRA, fn), X=X, C=C, mach=np.array(mach), cov=np.array(cov))
        gs = gap_stats(X, C, mach + cov)
        valid, nv, nw, nblk = valid_and_windows(X, C)
        g = {"file": fn, "steps": int(len(X)), "step_seconds": step,
             "grid_start": str(pd.Timestamp(t0, unit="ns")),
             "grid_end": str(pd.Timestamp(t0 + (len(X) - 1) * step * 10**9, unit="ns")),
             "any_channel_missing_pct": gs["any_channel"]["missing_pct"],
             "gap_statistics": gs,
             "valid_steps_after_gap_rule": nv,
             "valid_pct": round(100 * nv / len(X), 2),
             "windows_24_stride1": nw, "windows_24_nonoverlapping": nblk}
        if alt_drops:
            g["alternatives"] = {}
            for lab, drop in alt_drops.items():
                keepc = [c for c in mach if c not in drop]
                keepv = [c for c in cov if c not in drop]
                ix = [mach.index(c) for c in keepc]
                iv = [cov.index(c) for c in keepv]
                _, nv2, nw2, nb2 = valid_and_windows(X[:, ix], C[:, iv])
                g["alternatives"][lab] = {"dropped": drop, "valid_steps": nv2, "windows_24_stride1": nw2}
        meta["grids"][gname] = g
        print(f"  {name} {gname}: steps={len(X)} D={len(mach)} p={len(cov)} valid={nv} windows24={nw}")
    meta["D"], meta["p"] = len(mach), len(cov)
    meta["machinery_channels"] = [{"name": c, "unit": units.get(c, "")} for c in mach]
    meta["covariate_channels"] = [{"name": c, "unit": units.get(c, "")} for c in cov]
    dump_json(meta, os.path.join(EXTRA, f"{name}_meta.json"))


# ---------------------------------------------------------------- DataBio
def do_databio(raw):
    units = read_units_databio(os.path.join(raw, "documentation.xlsx"))
    for s in (1,):                       # DataBio ship 1
        name = f"DB_Ship{s}"
        print(name)
        df = pd.read_csv(os.path.join(raw, f"ship_{s}.csv"), index_col=0, parse_dates=["measurement_time"])
        ts = df.pop("measurement_time").values
        n_raw = len(df)
        dt = np.diff(ts.astype("datetime64[s]").astype(np.int64))
        run, p99, thr = apply_engine_off(df, "engine_speed")
        all_cols = list(df.columns)
        cand_x = [c for c in all_cols if c not in DB_C]
        keep, excl = select_channels(df, run, cand_x, DB_C, DB_EXCL_REGEX)
        cov = [c for c in DB_C if c in keep]
        mach = [c for c in keep if c not in DB_C]
        # duplicates (|corr| > 0.999, engine running rows)
        r = df[run]
        mach_k, d1 = greedy_dedupe(r, mach)
        cov_k, d2 = greedy_dedupe(r, cov)
        for c, (k, rr) in {**d1, **d2}.items():
            excl[c] = f"near-duplicate of {k} (|corr|={rr:.5f})"
        mach, cov = mach_k, cov_k
        has_speed_or_weather = any(c in cov for c in ["ship_speed_actual", "Ship_SpeedLOG", "wind_velocity"])
        moved = None
        if not has_speed_or_weather:
            moved = "engine_speed moved from X to C (no ship speed or weather available)"
            mach.remove("engine_speed")
            cov.append("engine_speed")
        # odd values: draft of exactly 0 m while the engine runs
        notes = []
        for c in ["draught_aft_side", "draught_fore_side"]:
            if c in cov:
                z = int(((df[c] == 0) & run).sum())
                if z:
                    df.loc[df[c] == 0, c] = np.nan
                    notes.append({"rows": z, "rule": f"{c} == 0 set to NaN (implausible draft)"})
        off = int((~run).sum())
        df.loc[~run, mach + cov] = np.nan
        # value ranges of the kept channels (for the odd-value check)
        rng = {c: [float(df[c].min()), float(df[c].quantile(.5)), float(df[c].max())] for c in mach + cov}
        meta = {
            "name": name,
            "dataset": "DataBio fishing ships dataset (Dataset 1), ship %d" % s,
            "source_url": "https://zenodo.org/records/3563390/files/DataBioDataset1.zip?download=1",
            "record": "https://zenodo.org/records/3563390",
            "doi": "10.5281/zenodo.3563390",
            "license": "CC BY 4.0",
            "md5_zip": "d733e2cfa450e26580295cf3fc2fd7a0 (verified)",
            "raw_file": f"ship_{s}.csv",
            "time_span_raw": [str(pd.Timestamp(ts[0])), str(pd.Timestamp(ts[-1]))],
            "raw_rows": n_raw, "raw_sampling": "10 s (median step 10 s)",
            "raw_time_jumps_over_60s": [{"after": str(pd.Timestamp(ts[i])), "seconds": int(dt[i])}
                                        for i in np.where(dt > 60)[0]],
            "timezone": "not stated; timestamps kept as given",
            "gps_lat_lon": "none in the dataset; weather from Open-Meteo skipped",
            "column_mapping": {c: {"name": c, "unit": units.get(c, ""),
                                   "role": "C: " + DB_C_ROLE[c] if c in DB_C_ROLE else "X"}
                               for c in mach + cov},
            "excluded": {c: why for c, why in sorted(excl.items())},
            "engine_off_rule": f"engine_speed < 10% of its 99th percentile ({p99:.1f} rpm -> {thr:.1f} rpm); "
                               "all X and C values of such rows set to NaN",
            "engine_off_rows": off, "engine_off_pct": round(100 * off / n_raw, 2),
            "other_nan_rules": notes,
            "rpm_moved": moved,
            "kept_value_range_min_median_max": rng,
            "notes": ["Eng_Relative_load, FO_demand and ME_FO_consumption are kept as X even though they"
                      " depend on the load; propeller_pitch is a controllable-pitch setting and is used as"
                      " operating covariate (an assumption, remove it to use only speed/wind/draft).",
                      "Per dataset documentation SOG comes from the ship GPS; no latitude or longitude is"
                      " published."],
        }
        finish(name, df, ts, mach, cov, units, meta)


# ---------------------------------------------------------------- ARC Gloria
def do_arc(raw):
    name = "ARC_Gloria"
    print(name)
    dd = list(read_xlsx_rows(os.path.join(raw, "Data Dictionary.xlsx")).values())[0]
    units = {}
    for r in dd[1:]:
        if len(r) >= 4 and r[2] == "Main engine":
            units[r[0]] = {"Bar": "bar"}.get(r[3], r[3])
    df = pd.read_csv(os.path.join(raw, "main_engine.csv"), parse_dates=["timestamp"])
    ts = df.pop("timestamp").values
    legs = df.pop("navigation_leg")
    n_raw = len(df)
    dt = np.diff(ts.astype("datetime64[s]").astype(np.int64))
    run, p99, thr = apply_engine_off(df, "engine_rpm")
    rpm_nan = int(df.engine_rpm.isna().sum())
    mach_c = ["oil_pressure_bar", "oil_temp_c", "freshwater_temp_c", "seawater_outlet_temp_c"] + \
             [f"cyl_{i}_temp_c" for i in range(1, 7)]
    keep, excl = select_channels(df, run, list(mach_c), ["engine_rpm"], [], protected=("engine_rpm",))
    excl["navigation_leg"] = "text identifier of the source sheet"
    mach = [c for c in mach_c if c in keep]
    mach, dd1 = greedy_dedupe(df[run], mach)
    for c, (k, rr) in dd1.items():
        excl[c] = f"near-duplicate of {k} (|corr|={rr:.5f})"
    cov = ["engine_rpm"]
    off = int((~run).sum())
    df.loc[~run, mach + cov] = np.nan
    # structural missing legs while the engine ran
    struct = {}
    runs_leg = pd.Series(run).groupby(legs.values).sum()
    for c in mach:
        miss_leg = pd.Series(df[c].isna().values & run).groupby(legs.values).sum()
        full = [str(l) for l in miss_leg.index if runs_leg[l] > 0 and miss_leg[l] > 0.9 * runs_leg[l]]
        if full:
            struct[c] = full
    # generators (reported, not used)
    gen = {}
    for g in ("generator_port", "generator_starboard"):
        gd = pd.read_csv(os.path.join(raw, g + ".csv"), parse_dates=["timestamp"])
        sp = gd["generator_speed_rpm"]
        gen[g] = {"rows": int(len(gd)), "channels": [c for c in gd.columns if c != "timestamp"],
                  "share_rows_speed_over_1500rpm": round(float((sp > 1500).mean()), 4),
                  "load_or_power_channel": False,
                  "note": "no electrical load or power channel; only speed, pressures and temperatures,"
                          " so the electrical demand cannot be described"}
    rng = {c: [float(df[c].min()), float(df[c].quantile(.5)), float(df[c].max())] for c in mach + cov}
    meta = {
        "name": name,
        "dataset": "Sensor-Based Operational Dataset of Main Ship Machinery (ARC Gloria), main engine",
        "source_url": "https://zenodo.org/api/records/18330661/files/main_machinery_sensored.zip/content",
        "record": "https://zenodo.org/records/18330661",
        "doi": "10.5281/zenodo.18330661",
        "license": "CC BY 4.0",
        "md5_zip": "f523a74a5e5622bd48c921573c12387a (verified)",
        "raw_file": "main_engine.csv",
        "time_span_raw": [str(pd.Timestamp(ts[0])), str(pd.Timestamp(ts[-1]))],
        "raw_rows": n_raw, "raw_sampling": "1 s nominal (98.7% of steps are 1 s, the rest 2 s or longer)",
        "raw_time_jumps_over_60s": int((dt > 60).sum()),
        "raw_time_jumps_max_hours": round(float(dt.max()) / 3600, 1),
        "timezone": "America/Bogota (UTC-05:00); timestamps kept as local time",
        "gps_lat_lon": "none in the dataset; no ship speed or weather; weather from Open-Meteo skipped",
        "column_mapping": {c: {"name": c, "unit": units.get(c, ""),
                               "role": "C: engine speed as operating point (no ship speed or weather)"
                               if c in cov else "X"} for c in mach + cov},
        "excluded": dict(sorted(excl.items())),
        "engine_off_rule": f"engine_rpm < 10% of its 99th percentile ({p99:.1f} rpm -> {thr:.1f} rpm) or engine_rpm"
                           " missing; all X and C values of such rows set to NaN",
        "engine_off_rows": off, "engine_off_pct": round(100 * off / n_raw, 2),
        "engine_off_rows_rpm_missing": rpm_nan,
        "other_nan_rules": [],
        "rpm_moved": "engine_rpm used as covariate only (it is the operating point; no other covariate exists)",
        "structural_missing_whole_legs": struct,
        "kept_value_range_min_median_max": rng,
        "generators_inspected_not_used": gen,
        "notes": ["The file contains almost only running time (rpm >= 503 in all kept rows); the long calendar"
                  " gaps between legs are the only non-operating time on the grid.",
                  "oil_pressure_bar, oil_temp_c and cyl_1_temp_c are missing for a whole navigation leg each"
                  " (see structural_missing_whole_legs); they are kept because the share while running is"
                  " below 50%, and the effect on valid steps is given under grids.*.alternatives."],
    }
    alt = {"without_channels_with_missing_legs": ["oil_pressure_bar", "oil_temp_c", "cyl_1_temp_c"]}
    finish(name, df, ts, mach, cov, units, meta, alt_drops=alt)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    os.makedirs(EXTRA, exist_ok=True)
    do_databio(sys.argv[1])
    do_arc(sys.argv[2])
