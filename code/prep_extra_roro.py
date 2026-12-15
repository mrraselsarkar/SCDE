"""Prepare the Ro-Ro ferry dataset (Hugging Face saad-abdullah/ro-ro-vessel-energy) in the FuelCast npz
format (X, C, mach, cov, t_s) on 5-minute and 1-minute UTC grids. CPU only (numpy / pandas).
Downloads are untrusted data: run with -I and pass the paths.

Usage:
  python -I prep_extra_roro.py explore <raw_dir> <cache_npz>       parse, inspect, bin to 1 min and 5 min,
                                                                    print the evidence for the level channels
  python -I prep_extra_roro.py build <raw_dir> <cache_npz> <weather_cache_dir> [--no-weather]
                                                                    apply the roles, engine-off rule, weather,
                                                                    write npz, meta and inspection notes
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_extra_common import EXTRA, bin_mean, dump_json, gap_stats, valid_and_windows  # noqa: E402

TICKS_1970 = 621355968000000000
RAW = ["fuelVolumeFlowRate", "fuelTemp", "fuelDensity", "portPitch", "starboardPitch", "level1median",
       "level2median", "speedKnots", "longitudinalWaterSpeed", "latitude", "longitude"]
UNITS = {"fuelVolumeFlowRate": "", "fuelTemp": "degC (assumed)", "fuelDensity": "g/cm3 or kg/l (assumed)",
         "portPitch": "", "starboardPitch": "", "speedKnots": "knot", "longitudinalWaterSpeed": "knot (assumed)",
         "wind_speed_10m": "m/s", "temperature_2m": "degC", "surface_pressure": "hPa", "wave_height": "m"}
# role of the two level channels, decided from the evidence printed by `explore` (see inspection_roro.md)
LEVEL_ROLES = {"level1median": "excluded", "level2median": "excluded"}
LEVEL_REASON = {}
GRIDS = {"5min": 300, "1min": 60}


def read_channel(raw, name):
    """Return (t_ns int64 sorted, values float64, info dict). Values of lat/lon are converted from NMEA."""
    df = pd.read_csv(os.path.join(raw, name + ".csv"), header=None, names=["t", "v"],
                     dtype={"t": "int64", "v": "string"})
    t = df.t.values
    info = {"rows": int(len(df))}
    if name in ("latitude", "longitude"):
        s = df.v.str.strip()
        hemi = s.str[-1]
        body = s.str[:-1]
        ndeg = 2 if name == "latitude" else 3
        deg = pd.to_numeric(body.str[:ndeg], errors="coerce")
        mnt = pd.to_numeric(body.str[ndeg:], errors="coerce")
        v = (deg + mnt / 60.0).values.astype("float64")
        sign = np.where(hemi.isin(["S", "W"]).values, -1.0, 1.0)
        bad = ~(mnt.values < 60) | ~np.isfinite(v) | ~hemi.isin(["N", "S", "E", "W"]).values
        info["hemispheres"] = {k: int(x) for k, x in hemi.value_counts().items()}
        info["bad_nmea_rows"] = int(bad.sum())
        v = np.where(bad, np.nan, v * sign)
    else:
        v = pd.to_numeric(df.v, errors="coerce").values.astype("float64")
        info["non_numeric_rows"] = int(np.isnan(v).sum())
    nonmono = int((np.diff(t) < 0).sum())
    info["time_decreases"] = nonmono
    info["duplicate_timestamps"] = int((np.diff(np.sort(t)) == 0).sum())
    if nonmono:
        o = np.argsort(t, kind="stable")
        t, v = t[o], v[o]
    t_ns = (t - TICKS_1970) * 100
    dt = np.diff(t_ns) / 1e9
    info["first"], info["last"] = str(pd.Timestamp(int(t_ns[0]))), str(pd.Timestamp(int(t_ns[-1])))
    info["dt_s_p1_p50_p99"] = [float(x) for x in np.percentile(dt, [1, 50, 99])]
    info["gaps_over_60s"] = int((dt > 60).sum())
    info["gaps_over_1h"] = int((dt > 3600).sum())
    info["longest_gap_h"] = round(float(dt.max()) / 3600, 2)
    ok = np.isfinite(v)
    info["value_min_p1_p50_p99_max"] = [float(x) for x in np.percentile(v[ok], [0, 1, 50, 99, 100])]
    info["n_zero"] = int((v[ok] == 0).sum())
    info["top_values"] = {str(k): int(x) for k, x in pd.Series(v[ok]).value_counts().head(3).items()}
    return t_ns, v, info


def common_grid(spans, step_s):
    step = step_s * 10**9
    t0 = (min(a for a, _ in spans) // step) * step
    t1 = (max(b for _, b in spans) // step) * step
    return t0, int((t1 - t0) // step) + 1


def bin_on_grid(t_ns, v, t0, n, step_s):
    step = step_s * 10**9
    idx = ((t_ns - t0) // step).astype(np.int64)
    ok = np.isfinite(v) & (idx >= 0) & (idx < n)
    s = np.bincount(idx[ok], weights=v[ok], minlength=n)
    c = np.bincount(idx[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def stage_bin(raw, cache):
    infos, data, spans = {}, {}, []
    for nm in RAW:
        t, v, info = read_channel(raw, nm)
        infos[nm] = info
        data[nm] = (t, v)
        spans.append((int(t[0]), int(t[-1])))
        print(nm, info, flush=True)
    out = {}
    for g, step in GRIDS.items():
        t0, n = common_grid(spans, step)
        out[f"t0_{g}"] = np.int64(t0)
        for nm in RAW:
            out[f"{g}_{nm}"] = bin_on_grid(*data[nm], t0, n, step)
    np.savez(cache, **out)
    dump_json(infos, cache + ".info.json")


def level_evidence(cache):
    z = np.load(cache)
    g = "5min"
    t0 = int(z[f"t0_{g}"])
    n = len(z[f"{g}_fuelVolumeFlowRate"])
    ts = pd.to_datetime(t0 + np.arange(n, dtype=np.int64) * 300 * 10**9)
    df = pd.DataFrame({nm: z[f"{g}_{nm}"] for nm in RAW}, index=ts)
    df["speed"] = df.speedKnots
    run = df.fuelVolumeFlowRate >= 0.1 * np.nanpercentile(df.fuelVolumeFlowRate, 99)
    berth = (df.speedKnots < 0.5) & df.speedKnots.notna()
    cols = ["fuelVolumeFlowRate", "speedKnots", "longitudinalWaterSpeed", "portPitch", "starboardPitch",
            "fuelTemp"]
    for lv in ("level1median", "level2median"):
        print("\n==", lv)
        print(" corr all  :", {c: round(float(df[lv].corr(df[c])), 3) for c in cols})
        print(" corr run  :", {c: round(float(df.loc[run, lv].corr(df.loc[run, c])), 3) for c in cols})
        print(" median at berth / underway:", round(float(df.loc[berth, lv].median()), 3),
              round(float(df.loc[~berth & run, lv].median()), 3))
        print(" std at berth / underway:", round(float(df.loc[berth, lv].std()), 3),
              round(float(df.loc[~berth & run, lv].std()), 3))
        hr = df[lv].groupby(df.index.hour).median()
        print(" hourly medians:", hr.round(2).tolist())
        print(" corr level (lag1 5min diff) with speed diff:",
              round(float(df[lv].diff().corr(df.speedKnots.diff())), 3))
        print(" daily medians head:", df[lv].resample("D").median().round(2).head(12).tolist())
    print("\ncorr level1 vs level2:", round(float(df.level1median.corr(df.level2median)), 3))
    return df


def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def level_stats(df):
    """Numbers used in the level-channel decision (5-min grid)."""
    st = {}
    run = df.fuelVolumeFlowRate >= 0.1 * np.nanpercentile(df.fuelVolumeFlowRate, 99)
    cols = ["fuelVolumeFlowRate", "speedKnots", "portPitch"]
    ok = df.index.to_series().diff().dt.total_seconds() == 300
    d = df.diff()[ok]
    mv = df.speedKnots > 5
    seg = (mv != mv.shift()).cumsum()
    for lv in ("level1median", "level2median"):
        s = {"corr_running": {c: round(float(df.loc[run, lv].corr(df.loc[run, c])), 3) for c in cols},
             "corr_5min_diff_with_speed_diff": round(float(d[lv].corr(d.speedKnots)), 3),
             "corr_5min_diff_with_fuel_flow": round(float(d[lv].corr(df.fuelVolumeFlowRate)), 3),
             "median_underway": round(float(df.loc[mv, lv].median()), 2),
             "median_by_speed_bin": {str(k): round(float(v), 2) for k, v in
                                     df.loc[mv].groupby(pd.cut(df.loc[mv, "speedKnots"], [5, 10, 15, 18, 20, 22, 26]),
                                                        observed=True)[lv].median().items()}}
        sl = []
        for _, g in df[mv].groupby(seg[mv]):
            y = g[lv].dropna()
            if len(y) >= 24:
                sl.append(np.polyfit((y.index - y.index[0]).total_seconds() / 3600, y.values, 1)[0])
        s["n_trips_ge_2h"] = len(sl)
        s["share_trips_with_falling_level"] = round(float((np.array(sl) < 0).mean()), 2) if sl else None
        s["median_slope_per_h"] = round(float(np.median(sl)), 3) if sl else None
        st[lv] = s
    st["corr_level1_level2"] = round(float(df.level1median.corr(df.level2median)), 3)
    st["underway_hours_speed_gt_5kn"] = round(float(mv.sum()) / 12, 1)
    st["berth_hours_speed_lt_0.5kn"] = round(float((df.speedKnots < 0.5).sum()) / 12, 1)
    return st


def build(raw, cache, wcache, with_weather):
    import prep_extra_weather as PW
    z = np.load(cache)
    info = json.load(open(cache + ".info.json", encoding="utf-8"))
    X_BASE = ["fuelVolumeFlowRate", "fuelTemp", "fuelDensity", "portPitch", "starboardPitch"]
    C_BASE = ["speedKnots", "longitudinalWaterSpeed"]
    X_NAMES = X_BASE + [k for k, r in LEVEL_ROLES.items() if r == "X"]
    C_NAMES = C_BASE + [k for k, r in LEVEL_ROLES.items() if r == "C"]
    meta = {
        "name": "RoRo_Ferry",
        "dataset": "Ro-Ro ferry energy data (Hugging Face saad-abdullah/ro-ro-vessel-energy); one Ro-Ro ferry, "
                   "Feb-Apr 2010; vessel, authors and units are not documented on the card",
        "source_url": "https://huggingface.co/datasets/saad-abdullah/ro-ro-vessel-energy",
        "license": "MIT (card header 'license: mit'; README holds nothing else)",
        "files": {f: {"bytes": os.path.getsize(os.path.join(raw, f)), "md5": md5(os.path.join(raw, f))}
                  for f in sorted(os.listdir(raw)) if os.path.isfile(os.path.join(raw, f)) and f != "md5.txt"},
        "timestamps": ".NET ticks (100 ns since 0001-01-01) converted as (ticks - 621355968000000000) * 100 ns; "
                      "taken as UTC (no zone is stated; the 2010-02-15 to 2010-04-12 range confirms the tick "
                      "format; a local-time offset on the Faroe Islands would be 0 or +1 h)",
        "gps_parsing": "latitude 'ddmm.mmmmN/S' -> deg = dd + mm.mmmm/60, sign by hemisphere; longitude "
                       "'dddmm.mmmmE/W' likewise; all rows had minutes < 60, hemispheres N and W only",
        "channel_info": info,
        "level_channels": {"roles": LEVEL_ROLES, "reasons": LEVEL_REASON},
        "excluded_by_protocol": ["portRudder", "starboardRudder", "inclinometer-raw", "trueHeading",
                                 "trackDegreeMagnetic", "trackDegreeTrue", "speedKmh", "windSpeed", "windAngle"],
    }
    # ---- common info
    grids = {}
    for g, step in GRIDS.items():
        t0 = int(z[f"t0_{g}"])
        B = {nm: z[f"{g}_{nm}"] for nm in RAW}
        n = len(B["fuelVolumeFlowRate"])
        grids[g] = dict(t0=t0, n=n, step=step, B=B,
                        t_start_ns=t0 + np.arange(n, dtype=np.int64) * step * 10**9)
    # ---- weather: cells planned from the union of both grids
    hourly = None
    wlog = {"enabled": with_weather}
    wvars = ["wave_height", "wind_speed_10m", "temperature_2m", "surface_pressure"]
    if with_weather:
        cells = {}
        for g, G in grids.items():
            c, la, lo = PW.plan_cells(G["t_start_ns"], G["B"]["latitude"], G["B"]["longitude"])
            G["la"], G["lo"] = la, lo
            for k, (a, b) in c.items():
                if k in cells:
                    a, b = min(a, cells[k][0]), max(b, cells[k][1])
                cells[k] = (a, b)
        print("weather cells:", len(cells), "requests:", 2 * len(cells), flush=True)
        hourly, wl = PW.fetch_all(cells, wcache)
        wlog.update(wl)
        wlog["cells"] = {f"{k[0]:.1f},{k[1]:.1f}": [str(v[0]), str(v[1])] for k, v in sorted(cells.items())}
        wlog["api"] = {"archive": PW.ARCHIVE[0] + "  hourly=" + ",".join(PW.ARCHIVE[1]) + "  wind_speed_unit=ms",
                       "marine": PW.MARINE[0] + "  hourly=wave_height  models=era5_ocean", "interpolation": "linear in time to the bin "
                       "centre; NaN if one of the two neighbouring hours is NaN or the bin has no GPS fix",
                       "position_rounding_deg": 0.1}
        # availability per variable over the cells
        av = {}
        for tag, per in hourly.items():
            for v in (PW.ARCHIVE[1] if tag == "archive" else PW.MARINE[1]):
                tot = sum(len(d) for d in per.values())
                good = sum(int(d[v].notna().sum()) if v in d.columns else 0 for d in per.values())
                av[v] = {"hourly_values": tot, "non_missing": good,
                         "cells_with_data": sum(1 for d in per.values() if v in d.columns and d[v].notna().any()),
                         "cells": len(per)}
        wlog["availability"] = av
        print("availability", av, flush=True)
    meta["weather"] = wlog
    meta["grids"] = {}
    for g, G in grids.items():
        B, n, step = G["B"], G["n"], G["step"]
        fl = B["fuelVolumeFlowRate"]
        p99 = float(np.nanpercentile(fl, 99))
        thr = 0.1 * p99
        run = np.where(np.isnan(fl), False, fl >= thr)
        cols = {nm: B[nm] for nm in X_NAMES + C_NAMES}
        wused = []
        if with_weather:
            centre = G["t_start_ns"] + step * 10**9 // 2
            W = PW.to_grid(centre, G["la"], G["lo"], hourly, wvars)
            for v in wvars:
                if np.isfinite(W[v]).any():
                    cols[v] = W[v]
                    wused.append(v)
        df = pd.DataFrame(cols, index=pd.to_datetime(G["t_start_ns"]))
        df.loc[~run] = np.nan
        # engine-off statistics on the grid
        eo = {"p99_fuel_flow_bin_means": p99, "threshold": thr, "bins_total": n,
              "bins_fuel_flow_missing": int(np.isnan(fl).sum()),
              "bins_below_threshold_not_missing": int(((fl < thr) & ~np.isnan(fl)).sum()),
              "bins_removed_total": int((~run).sum()), "bins_kept": int(run.sum())}
        # channel screening on running rows, near duplicates
        from prep_extra_common import greedy_dedupe
        xs = [c for c in X_NAMES]
        cs = [c for c in C_NAMES + wused]
        dropped = {}
        for lst in (xs, cs):
            kept, dr = greedy_dedupe(df[run], lst)
            for c, (k, r) in dr.items():
                dropped[c] = f"near-duplicate of {k} (|corr|={r:.5f})"
                lst.remove(c)
        for lst in (xs, cs):
            for c in list(lst):
                s = df[c]
                if s.notna().sum() == 0 or float(np.nanstd(s.values)) == 0:
                    dropped[c] = "empty or constant while the engine runs"
                    lst.remove(c)
        X = df[xs].values.astype("float64")
        C = df[cs].values.astype("float64")
        fn = "RoRo_Ferry_raw.npz" if g == "5min" else "RoRo_Ferry_raw_1min.npz"
        t_s = (G["t_start_ns"] // 10**9).astype("int64")
        np.savez(os.path.join(EXTRA, fn), X=X, C=C, mach=np.array(xs), cov=np.array(cs), t_s=t_s)
        gs = gap_stats(X, C, xs + cs)
        valid, nv, nw, nblk = valid_and_windows(X, C)
        rng = {c: [float(df[c].min()), float(df[c].median()), float(df[c].max())] for c in xs + cs}
        rawmiss = {c: round(100 * float(np.isnan(B[c]).mean()), 2)
                   for c in X_NAMES + C_NAMES}
        meta["grids"][g] = {
            "file": fn, "steps": n, "step_seconds": step,
            "grid_start": str(pd.Timestamp(G["t0"])),
            "grid_end": str(pd.Timestamp(int(G["t_start_ns"][-1]))),
            "engine_off": eo, "engine_off_pct_of_grid": round(100 * eo["bins_removed_total"] / n, 2),
            "dropped_channels": dropped, "X": xs, "C": cs, "D": len(xs), "p": len(cs),
            "raw_bin_missing_pct_before_engine_off": rawmiss,
            "any_channel_missing_pct": gs["any_channel"]["missing_pct"], "gap_statistics": gs,
            "valid_steps_after_gap_rule": nv, "valid_pct": round(100 * nv / n, 2),
            "windows_24_stride1": nw, "windows_24_nonoverlapping": nblk,
            "value_range_min_median_max_after_engine_off": rng}
        if g == "5min":
            meta["level_evidence_5min"] = level_stats(
                pd.DataFrame({k: B[k] for k in RAW}, index=pd.to_datetime(G["t_start_ns"])))
        print(g, "steps", n, "removed", eo["bins_removed_total"], "D", len(xs), "p", len(cs), "valid", nv,
              "windows24", nw, "dropped", dropped, flush=True)
    meta["engine_off_rule"] = ("fuelVolumeFlowRate missing or below 10% of its 99th percentile, evaluated on the "
                               "bin means of each grid; all X and C values of such bins set to NaN")
    meta["channel_mapping"] = {"X": meta["grids"]["5min"]["X"], "C": meta["grids"]["5min"]["C"],
                               "units": UNITS}
    dump_json(meta, os.path.join(EXTRA, "RoRo_Ferry_meta.json"))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    if sys.argv[1] == "explore":
        if not os.path.exists(sys.argv[3]):
            stage_bin(sys.argv[2], sys.argv[3])
        level_evidence(sys.argv[3])
    else:
        build(sys.argv[2], sys.argv[3], sys.argv[4], "--no-weather" not in sys.argv)
