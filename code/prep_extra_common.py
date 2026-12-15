"""Shared helpers for the new public datasets (DataBio, ARC Gloria, Marine Engine Fault).
CPU only: numpy / pandas. No torch. Nothing here executes downloaded content.

Rules copied from the revision pipeline (data_v2.py): gaps of at most MAXGAP steps inside a
series are interpolated linearly, every other missing step is invalid, a window of W steps is
usable only when all its steps are valid.
"""
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

MAXGAP = 12
W = 24
HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = os.path.abspath(os.path.join(HERE, "..", "data", "extra"))


# ------------------------------------------------------------------ small xlsx reader
def read_xlsx_rows(path):
    """Return {sheet_xml_name: [[cell, ...], ...]} using only zipfile and xml (no openpyxl)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(ns + "si"):
            ss.append("".join(t.text or "" for t in si.iter(ns + "t")))
    out = {}
    for n in sorted(x for x in z.namelist() if x.startswith("xl/worksheets/sheet")):
        rows = []
        for row in ET.fromstring(z.read(n)).iter(ns + "row"):
            r = []
            for c in row.findall(ns + "c"):
                v = c.find(ns + "v")
                if v is None:
                    t = c.find(ns + "is")
                    r.append("".join(x.text or "" for x in t.iter(ns + "t")) if t is not None else "")
                else:
                    r.append(ss[int(v.text)] if c.get("t") == "s" else v.text)
            rows.append(r)
        out[n] = rows
    return out


# ------------------------------------------------------------------ gap helpers
def runs(na):
    d = np.diff(np.r_[0, na.astype(int), 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return en - st


def interp_short(A, maxgap=MAXGAP):
    """Same as data_v2._interp_short: interior NaN runs of at most maxgap are interpolated."""
    A = A.copy()
    T = len(A)
    for j in range(A.shape[1]):
        col = A[:, j]
        na = np.isnan(col)
        if not na.any():
            continue
        d = np.diff(np.r_[0, na.astype(int), 0])
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        for s, e in zip(st, en):
            if e - s > maxgap or s == 0 or e >= T:
                continue
            col[s:e] = np.interp(np.arange(s, e), [s - 1, e], [col[s - 1], col[e]])
        A[:, j] = col
    return A


def valid_and_windows(X, C, maxgap=MAXGAP, w=W):
    """Valid steps after the gap rule, number of stride-1 windows of w valid steps, and the
    number of non-overlapping w-step blocks that fit inside runs of valid steps."""
    A = np.concatenate([X, C], axis=1) if C is not None and C.shape[1] else X
    A = interp_short(A, maxgap)
    valid = ~np.isnan(A).any(1)
    T = len(valid)
    if T < w:
        return valid, int(valid.sum()), 0, 0
    cv = np.r_[0, np.cumsum(~valid)]
    t = np.arange(w - 1, T)
    ok = (cv[t + 1] - cv[t + 1 - w]) == 0
    L = runs(~valid)  # runs of invalid
    vr = runs(valid)
    return valid, int(valid.sum()), int(ok.sum()), int((vr // w).sum())


def gap_stats(X, C, names):
    st = {"channels": {}}
    for name, col in zip(names, list(X.T) + list(C.T)):
        na = np.isnan(col)
        L = runs(na)
        st["channels"][name] = {
            "missing_pct": round(100 * float(na.mean()), 2),
            "n_gaps": int(len(L)),
            "max_gap_steps": int(L.max()) if len(L) else 0,
            "gaps_over_12_steps": int((L > 12).sum()),
            "steps_in_gaps_over_12": int(L[L > 12].sum()),
        }
    anyna = np.isnan(X).any(1) | (np.isnan(C).any(1) if C.shape[1] else False)
    L = runs(anyna)
    st["any_channel"] = {"missing_pct": round(100 * float(anyna.mean()), 2),
                         "n_gaps": int(len(L)), "max_gap_steps": int(L.max()) if len(L) else 0,
                         "gaps_over_12_steps": int((L > 12).sum())}
    return st


# ------------------------------------------------------------------ binning
def bin_mean(t_ns, V, step_s):
    """Mean of the valid samples per regular bin. t_ns: int64 nanoseconds (sorted).
    Returns (grid_start_ns, B) with B of shape (nbins, k); bins without a valid sample are NaN."""
    step_ns = int(step_s) * 10**9
    t0 = (int(t_ns[0]) // step_ns) * step_ns
    idx = ((t_ns - t0) // step_ns).astype(np.int64)
    nb = int(idx[-1]) + 1
    B = np.full((nb, V.shape[1]), np.nan)
    for j in range(V.shape[1]):
        v = V[:, j]
        ok = ~np.isnan(v)
        s = np.bincount(idx[ok], weights=v[ok], minlength=nb)
        n = np.bincount(idx[ok], minlength=nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            B[:, j] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return t0, B


def greedy_dedupe(df, cols, thr=0.999):
    """Keep the first column of every group with |corr| > thr. Returns kept, dropped{col: (kept, corr)}."""
    corr = df[cols].corr(min_periods=100).abs()
    kept, dropped = [], {}
    for c in cols:
        hit = None
        for k in kept:
            r = corr.loc[c, k]
            if np.isfinite(r) and r > thr:
                hit = (k, float(r))
                break
        if hit:
            dropped[c] = hit
        else:
            kept.append(c)
    return kept, dropped


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
