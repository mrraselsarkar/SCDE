"""Data builders of the additional-dataset study (see README.md).

Two vessel datasets (DB_Ship1, ARC_Gloria) follow data_v2.build_ship exactly (gap
rule, chronological 55/10/15/20 split with purge, injected test faults, validation
pseudo-faults). The test-bench dataset MEF follows Appendix A of the protocol: the
reference file is split chronologically, every scenario file is a test part with its
real labels, files are joined by 24 invalid rows.

CPU parts: reading the npz files, gap interpolation, split masks, standardisation and
fault bookkeeping (arrays of at most 115k x 65 values, once per run). Windows are
built on the GPU by data_v2.assemble when dry=False. dry=True stops before assemble and
allocates nothing on the GPU (numpy window counts only).
"""
import os

import numpy as np

import data_v2 as DV
from data_v2 import MAXGAP, PARTS, PURGE, W

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = os.path.join(HERE, "..", "data", "extra")
DATASETS = ["DB_Ship1", "ARC_Gloria", "MEF"]
VESSELS = DATASETS[:2]


def _load(name):
    return np.load(os.path.join(EXTRA, name + "_raw.npz"), allow_pickle=False)


def _ends_np(valid, part):
    """Same rule as data_v2._window_ends (strict), numpy."""
    return DV._window_ends(valid, part, True)


def _dry(Xs, Cs, y, valid, part, d):
    ends = _ends_np(valid, part)
    cy = np.r_[0, np.cumsum(y)]
    cnt, amb_t = {}, 0
    for i, nm in enumerate(PARTS):
        e = ends[part[ends] == i]
        cnt[nm] = int(len(e))
        if nm == "test":
            nf = cy[e + 1] - cy[e + 1 - W]
            amb = (y[e] == 0) & (nf > 0)
            d["test_fault_windows"] = int(y[e].sum())
            d["test_ambiguous"] = int(amb.sum())
            d["test_healthy"] = int(((y[e] == 0) & ~amb).sum())
            d["test_ends"] = e
    d["window_counts"] = cnt
    d["Xs"], d["Cs"], d["y"], d["valid"], d["part"] = Xs, Cs, y, valid, part
    return d


def _finish(name, Xs, Cs, y, valid, part, flog, mach, cov, muC, sdC, D, p, rows, dry, train_mask):
    d = {"name": name, "D": D, "p": p, "faults": flog, "mach": mach, "cov": cov, "muC": muC,
         "sdC": sdC, "rows": rows, "valid_rows": int(valid.sum()), "Cs": Cs, "valid": valid,
         "part": part, "c_train_median": np.median(Cs[train_mask], 0)}
    if dry:
        return _dry(Xs, Cs, y, valid, part, d)
    d.update(DV.assemble(Xs, Cs, y, valid, part, True))
    return d


# --------------------------------------------------------------------- vessels
def build_vessel(name, run, dry=False):
    """Identical logic to data_v2.build_ship (policy v2, chrono split, v2 faults)."""
    z = _load(name)
    X, C = z["X"], z["C"]
    mach, cov = [str(s) for s in z["mach"]], [str(s) for s in z["cov"]]
    X, C = DV._interp_short(X, MAXGAP), DV._interp_short(C, MAXGAP)
    valid = np.isfinite(X).all(1) & np.isfinite(C).all(1)
    T = len(X)
    part = DV.chrono_parts(T, purge=PURGE)
    tr = (part == 0) & valid
    muX, sdX = X[tr].mean(0), X[tr].std(0) + 1e-6
    muC, sdC = C[tr].mean(0), C[tr].std(0) + 1e-6
    Xs = np.nan_to_num(np.where(valid[:, None], (X - muX) / sdX, np.nan))
    Cs = np.nan_to_num(np.where(valid[:, None], (C - muC) / sdC, np.nan))
    y = np.zeros(T, int)
    flog = []
    el = (part == 3) & valid
    DV.inject_v2(Xs, y, el, DV.n_faults_for(int(el.sum())), np.random.default_rng(run), log=flog)
    if (part == 1).any():
        vel = (part == 1) & valid
        DV.inject_v2(Xs, y, vel, DV.n_faults_for(int(vel.sum())),
                     np.random.default_rng(100 + run), types=("step", "ramp"))
    return _finish(name, Xs, Cs, y, valid, part, flog, mach, cov, muC, sdC, X.shape[1],
                   C.shape[1], T, dry, tr)


# ------------------------------------------------------------------------- MEF
def build_mef(run, dry=False):
    """Test bench, Appendix A of the protocol."""
    z = _load("MEF")
    X0, C0, yr, seg = z["X"], z["C"], z["y_real"].astype(int), z["seg"].astype(int)
    names = [str(s) for s in z["seg_names"]]
    mach, cov = [str(s) for s in z["mach"]], [str(s) for s in z["cov"]]
    nseg = len(names)
    D, p = X0.shape[1], C0.shape[1]
    Xl, Cl, yl, vl, pl = [], [], [], [], []
    flog = []
    off = 0
    for i in range(nseg):
        m = seg == i
        Xi, Ci = DV._interp_short(X0[m], MAXGAP), DV._interp_short(C0[m], MAXGAP)
        vi = np.isfinite(Xi).all(1) & np.isfinite(Ci).all(1)
        n = len(Xi)
        pi = DV.chrono_parts(n, purge=PURGE) if i == 0 else np.full(n, 3)
        yi = np.zeros(n, int) if i == 0 else yr[m].copy()
        if i > 0:
            d = np.diff(np.r_[0, yi, 0])
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                flog.append({"start": int(off + s), "len": int(e - s), "kind": names[i]})
        Xl.append(Xi); Cl.append(Ci); yl.append(yi); vl.append(vi); pl.append(pi)
        off += n
        if i < nseg - 1:
            Xl.append(np.zeros((PURGE, D))); Cl.append(np.zeros((PURGE, p)))
            yl.append(np.zeros(PURGE, int)); vl.append(np.zeros(PURGE, bool))
            pl.append(-np.ones(PURGE, int))
            off += PURGE
    X, C = np.concatenate(Xl), np.concatenate(Cl)
    y, valid, part = np.concatenate(yl), np.concatenate(vl), np.concatenate(pl)
    T = len(X)
    n0 = int((seg == 0).sum())
    tr = np.zeros(T, bool)
    tr[:n0] = (part[:n0] == 0) & valid[:n0]
    muX, sdX = X[tr].mean(0), X[tr].std(0) + 1e-6
    muC, sdC = C[tr].mean(0), C[tr].std(0) + 1e-6
    Xs = np.nan_to_num(np.where(valid[:, None], (X - muX) / sdX, np.nan))
    Cs = np.nan_to_num(np.where(valid[:, None], (C - muC) / sdC, np.nan))
    vel = (part == 1) & valid
    DV.inject_v2(Xs, y, vel, DV.n_faults_for(int(vel.sum())), np.random.default_rng(100 + run),
                 types=("step", "ramp"))
    return _finish("MEF", Xs, Cs, y, valid, part, flog, mach, cov, muC, sdC, D, p, T, dry, tr)


def build(name, run, dry=False):
    return build_mef(run, dry) if name == "MEF" else build_vessel(name, run, dry)


if __name__ == "__main__":
    for nm in DATASETS:
        for r in (0, 1):
            d = build(nm, r, dry=True)
            print(nm, r, d["window_counts"], "faults", len(d["faults"]),
                  "fault_w", d["test_fault_windows"], "amb", d["test_ambiguous"])
