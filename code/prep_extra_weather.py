"""Open-Meteo hourly weather for vessel datasets that carry GPS positions (reusable module).

Requests contain only rounded coordinates and dates. One request per position cell (rounded to 0.1 degree)
and API covers the whole date range in which the vessel was seen in that cell. Every response is cached as
JSON, a pause separates live requests, and any HTTP or format error stops the run with a clear message.

  archive API (ERA5 reanalysis): wind_speed_10m (m/s), temperature_2m (degC), surface_pressure (hPa)
  marine API: wave_height (m) with models=era5_ocean (the default best-match model returns only nulls
  for 2010 at the Faroe Islands and in the open North Atlantic, checked; ERA5-Ocean has the period);
  a variable that comes back empty for the period is reported and omitted

No command line use; imported by prep_extra_roro.py.
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ARCHIVE = ("https://archive-api.open-meteo.com/v1/archive",
           ["wind_speed_10m", "temperature_2m", "surface_pressure"], {"wind_speed_unit": "ms"})
MARINE = ("https://marine-api.open-meteo.com/v1/marine", ["wave_height"], {"models": "era5_ocean"})
PAUSE_S = 2.0


def plan_cells(t_ns, lat, lon, res=0.1):
    """Cells (rounded lat, lon) in which a valid fix occurred, with the first and last date seen there.
    Returns (cells dict {(la, lo): (date_min, date_max)}, la_r, lo_r arrays per row)."""
    ok = np.isfinite(lat) & np.isfinite(lon)
    la = np.where(ok, np.round(lat / res) * res, np.nan).round(1)
    lo = np.where(ok, np.round(lon / res) * res, np.nan).round(1)
    cells = {}
    day = pd.to_datetime(t_ns).floor("D")
    for key in set(zip(la[ok], lo[ok])):
        m = (la == key[0]) & (lo == key[1])
        cells[(float(key[0]), float(key[1]))] = (day[m].min().date(), day[m].max().date())
    return cells, la, lo


def _cache_name(cache, tag, cell, d0, d1):
    return os.path.join(cache, f"{tag}_{cell[0]:.1f}_{cell[1]:.1f}_{d0}_{d1}.json")


def fetch(cell, d0, d1, api, tag, cache, log):
    path = _cache_name(cache, tag, cell, d0, d1)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    url, hourly, extra = api
    q = {"latitude": f"{cell[0]:.1f}", "longitude": f"{cell[1]:.1f}", "start_date": str(d0), "end_date": str(d1),
         "hourly": ",".join(hourly), "timeformat": "unixtime", "timezone": "GMT", **extra}
    full = url + "?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(full, headers={"User-Agent": "research-data-prep"}),
                                        timeout=120) as r:
                body = r.read()
            break
        except urllib.error.HTTPError as e:
            raise SystemExit(f"STOP: HTTP {e.code} from {url} for {cell} {d0}..{d1}: "
                             f"{e.read()[:300].decode('utf-8', 'replace')}")
        except Exception as e:  # noqa: BLE001  (connection problems only: retried 3 times, then stop)
            if attempt == 3:
                raise SystemExit(f"STOP: request to {url} failed for {cell} {d0}..{d1}: {e!r}")
            time.sleep(10)
    js = json.loads(body)
    if "hourly" not in js:
        raise SystemExit(f"STOP: no hourly block in the answer of {url} for {cell}: {str(js)[:300]}")
    os.makedirs(cache, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(js, f)
    log["live_requests"] = log.get("live_requests", 0) + 1
    time.sleep(PAUSE_S)
    return js


def fetch_all(cells, cache):
    """Fetch (or read from cache) both APIs for every cell. Returns ({tag: {cell: DataFrame}}, log)."""
    log, out = {}, {"archive": {}, "marine": {}}
    for tag, api in (("archive", ARCHIVE), ("marine", MARINE)):
        for cell, (d0, d1) in sorted(cells.items()):
            js = fetch(cell, d0, d1, api, tag, cache, log)
            h = js["hourly"]
            df = pd.DataFrame({k: pd.to_numeric(pd.Series(h[k], dtype="object"), errors="coerce")
                               for k in api[1] if k in h})
            df.index = pd.to_datetime(np.asarray(h["time"], dtype="int64"), unit="s")
            out[tag][cell] = df
    log["n_cells"] = len(cells)
    log["n_requests_total"] = 2 * len(cells)
    return out, log


def to_grid(t_grid_ns, la_r, lo_r, hourly, variables):
    """Linear interpolation of hourly values to the grid times (centre of every bin is passed in).
    A grid time is NaN when the position is missing or one of its two neighbouring hours is NaN."""
    res = {v: np.full(len(t_grid_ns), np.nan) for v in variables}
    for tag, per_cell in hourly.items():
        for cell, df in per_cell.items():
            m = (la_r == cell[0]) & (lo_r == cell[1])
            if not m.any():
                continue
            ht = df.index.values.astype("datetime64[ns]").astype(np.int64)
            for v in variables:
                if v not in df.columns:
                    continue
                y = df[v].values.astype("float64")
                t = t_grid_ns[m]
                i0 = np.searchsorted(ht, t, side="right") - 1
                i1 = np.minimum(i0 + 1, len(ht) - 1)
                inside = (i0 >= 0) & (i0 < len(ht))
                i0c = np.clip(i0, 0, len(ht) - 1)
                den = np.where(ht[i1] > ht[i0c], ht[i1] - ht[i0c], 1)
                w = (t - ht[i0c]) / den
                val = y[i0c] * (1 - w) + y[i1] * w
                val = np.where(inside & np.isfinite(y[i0c]) & np.isfinite(y[i1]), val, np.nan)
                res[v][m] = val
    return res
