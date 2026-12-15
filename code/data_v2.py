"""Data protocol of the revision (answers Reviewer 1, comments 2 and 5; Reviewer 2,
comment 2).

* Gap policy: gaps of at most MAXGAP = 12 steps (1 h at 5 min) are interpolated
  linearly; longer gaps stay missing, and every window that touches a missing
  value is dropped. The submitted version interpolated every gap, whatever its
  length ("orig" policy, kept for the protocol ladder).
* Split: chronological train | validation | calibration | test parts (55/10/15/20 %
  of the time axis) with a purge gap of PURGE steps at each boundary, and a window
  is kept only when all W of its steps lie in one part. The submitted
  block-interleaved split ("block") is kept for the protocol ladder.
* Faults: five types (step, ramp, slow drift, variance burst, stuck sensor) are
  injected into the test part. Pseudo-faults of the two simplest types (step and
  ramp) are injected into the validation part with a different seed; they serve
  configuration selection and are never used for the reported test metrics.
* Windows whose end step is healthy but which contain fault steps are marked
  ambiguous and excluded from the metrics.

CPU parts (named per the gpu-compute rule): reading the cached .npz files, gap
interpolation, the split masks and the fault-injection bookkeeping act on arrays of
at most 105k x 16 values once per run. Windows are built on the GPU by indexing.
"""
import json
import os
import sys

import numpy as np
import torch

from gpu import DEVICE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
import synthetic as SYN  # noqa: E402  (synthetic generator of the synthetic stream)

W = 24
MAXGAP = 12
PURGE = 24
FRACS = (0.55, 0.10, 0.15, 0.20)          # train, val, cal, test
PARTS = ("train", "val", "cal", "test")
FAULT_TYPES = ("step", "ramp", "drift", "variance", "stuck")
FAULT_LEN = {"step": 48, "ramp": 48, "drift": 144, "variance": 48, "stuck": 48}
SHIPS = ("CPS_Triton", "CPS_Poseidon", "OSS_Ceto")
SHORT = {"synthetic": "Synthetic", "CPS_Triton": "Triton", "CPS_Poseidon": "Poseidon",
         "OSS_Ceto": "Ceto"}


# ------------------------------------------------------------------ gap policy
def _interp_short(A, maxgap):
    """Linear interpolation of interior NaN runs of length <= maxgap; longer runs
    and leading/trailing runs stay NaN."""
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


def _interp_all(A):
    """Submitted-version policy: interpolate every gap, then fill the rest with 0."""
    import pandas as pd  # noqa: local import, pandas without pyarrow is safe here
    return pd.DataFrame(A).interpolate(limit_direction="both").fillna(0.0).values


def load_ship(ship, policy="v2", mach=None, cov=None):
    z = np.load(os.path.join(DATA, "fuelcast", ship + "_raw.npz"))
    X, C = z["X"], z["C"]
    mn, cn = list(z["mach"]), list(z["cov"])
    if mach is not None:
        X = X[:, [mn.index(m) for m in mach]]
        mn = list(mach)
    if cov is not None:
        C = C[:, [cn.index(c) for c in cov]]
        cn = list(cov)
    if policy == "orig":
        X, C = _interp_all(X), _interp_all(C)
    else:
        X, C = _interp_short(X, MAXGAP), _interp_short(C, MAXGAP)
    valid = np.isfinite(X).all(1) & np.isfinite(C).all(1)
    return X, C, valid, mn, cn


# ---------------------------------------------------------------------- splits
def chrono_parts(T, fracs=FRACS, purge=PURGE):
    part = -np.ones(T, int)
    b = np.r_[0, np.round(np.cumsum(fracs) * T).astype(int)]
    b[-1] = T
    for i in range(len(fracs)):
        lo = b[i] + (purge if i > 0 else 0)
        part[lo:b[i + 1]] = i
    return part


def block_parts(T, purge=0, nseg=30):
    """Submitted split: 30 blocks, pattern {0,1,2}=train, 3=cal, 4=test (no val)."""
    seg = np.minimum(np.arange(T) // (T // nseg + 1), nseg - 1)
    code = seg % 5
    part = np.where(np.isin(code, [0, 1, 2]), 0, np.where(code == 3, 2, 3))
    if purge:
        start = np.r_[True, seg[1:] != seg[:-1]]
        for s in np.where(start)[0][1:]:
            part[s:s + purge] = -1
    return part


# ---------------------------------------------------------------------- faults
def n_faults_for(n_steps):
    return int(max(6, round(0.08 * n_steps / 67)))


def inject_v2(X, y, eligible, n, rng, types=FAULT_TYPES, log=None):
    """Inject n faults (types cycled, order shuffled) into standardized X in place."""
    T, D = X.shape
    kinds = [types[i % len(types)] for i in range(n)]
    kinds = [kinds[i] for i in rng.permutation(n)]
    placed = []
    for kind in kinds:
        L = FAULT_LEN[kind]
        for _ in range(20000):
            s0 = int(rng.integers(W, T - L - W))
            a, b = s0 - W, s0 + L + W
            if not eligible[a:b].all() or y[max(0, a - W):b + W].any():
                continue
            break
        else:
            continue
        k = int(rng.integers(1, min(3, D) + 1))
        ch = rng.choice(D, size=k, replace=False)
        sign = rng.choice([-1.0, 1.0], size=k)
        seg = X[s0:s0 + L][:, ch]
        if kind == "step":
            m = rng.uniform(2, 5, size=k) * sign
            seg = seg + m
        elif kind == "ramp":
            m = rng.uniform(2, 5, size=k) * sign
            seg = seg + np.linspace(0, 1, L)[:, None] * m
        elif kind == "drift":
            m = rng.uniform(1.5, 3, size=k) * sign
            seg = seg + np.linspace(0, 1, L)[:, None] * m
        elif kind == "variance":
            sd = rng.uniform(1, 2, size=k)
            seg = seg + rng.normal(0, 1, size=seg.shape) * sd
            m = sd
        elif kind == "stuck":
            seg = np.repeat(seg[:1], L, axis=0)
            m = np.zeros(k)
        X[s0:s0 + L, ch] = seg
        y[s0:s0 + L] = 1
        placed.append({"start": s0, "len": L, "kind": kind, "channels": ch.tolist(),
                       "mag": float(np.abs(m).mean())})
    if log is not None:
        log.extend(placed)
    return placed


def inject_context(X, C, y, eligible, n, rng, power_idx=(), mu=None, sd=None, log=None, L=144):
    """Faults that are visible only relative to the operating context (Reviewer 1,
    comment 4).
    context: the machinery segment is replaced by a healthy segment of the same
             test part recorded under strongly different covariates, so the
             readings are plausible in general but wrong for the current
             sea state and operating point;
    load   : shaft power and torque channels rise by 10-30 % at unchanged speed and
             weather (fouling or engine degradation), applied in raw units."""
    X0 = X.copy()
    T = len(X)
    kinds = ["context", "load"] if len(power_idx) else ["context"]
    kinds = [kinds[i % len(kinds)] for i in range(n)]
    kinds = [kinds[i] for i in rng.permutation(n)]
    placed = []
    cand = np.where(eligible)[0]
    for kind in kinds:
        for _ in range(20000):
            s0 = int(rng.integers(W, T - L - W))
            a, b = s0 - W, s0 + L + W
            if eligible[a:b].all() and not y[max(0, a - W):b + W].any():
                break
        else:
            continue
        if kind == "context":
            cm = C[s0:s0 + L].mean(0)
            best = []
            for _ in range(600):
                s1 = int(rng.choice(cand))
                if s1 + L >= T or not eligible[s1:s1 + L].all() or abs(s1 - s0) < 2 * L:
                    continue
                best.append((float(np.linalg.norm(C[s1:s1 + L].mean(0) - cm)), s1))
            if not best:
                continue
            best.sort(reverse=True)
            dist, s1 = best[int(rng.integers(0, max(1, len(best) // 10)))]
            X[s0:s0 + L] = X0[s1:s1 + L]
            info = {"donor": s1, "cov_dist": dist}
        else:
            delta = rng.uniform(0.10, 0.30)
            pi = np.asarray(power_idx)
            raw = X[s0:s0 + L][:, pi] * sd[pi] + mu[pi]
            X[s0:s0 + L, pi] = (raw * (1 + delta) - mu[pi]) / sd[pi]
            info = {"delta": delta}
        y[s0:s0 + L] = 1
        placed.append({"start": s0, "len": L, "kind": kind} | info)
    if log is not None:
        log.extend(placed)
    return placed


def inject_orig(X, y, eligible, rng, log=None):
    """Exact fault scheme of the submitted paper: 14 step/ramp faults, 48 steps,
    3-5 SD, 2-3 channels, positive sign, no separation rule."""
    T, D = X.shape
    placed = tries = 0
    while placed < 14 and tries < 5000:
        tries += 1
        s0 = int(rng.integers(W, T - 49))
        if not eligible[s0:s0 + 48].all():
            continue
        ch = rng.choice(D, size=int(rng.integers(2, 4)), replace=False)
        m = rng.uniform(3, 5)
        if rng.integers(0, 2) == 0:
            X[s0:s0 + 48, ch] += m
            kind = "step"
        else:
            X[s0:s0 + 48, ch] += np.linspace(0, m, 48)[:, None]
            kind = "ramp"
        y[s0:s0 + 48] = 1
        placed += 1
        if log is not None:
            log.append({"start": s0, "len": 48, "kind": kind, "channels": ch.tolist(), "mag": m})


# --------------------------------------------------------------------- windows
def _window_ends(valid, part, strict=True):
    """End steps t of usable windows. strict: all W steps valid and in one part.
    Non-strict (submitted version): the end step decides the part."""
    T = len(valid)
    t = np.arange(W - 1, T)
    cv = np.r_[0, np.cumsum(~valid)]
    ok = (cv[t + 1] - cv[t + 1 - W]) == 0
    if strict:
        same = np.r_[0, np.cumsum(np.r_[False, part[1:] != part[:-1]])]
        ok &= (same[t + 1] - same[t + 1 - W + 1]) == 0
    ok &= part[t] >= 0
    return t[ok]


def _gather(A, ends):
    idx = torch.as_tensor(ends, device=DEVICE)[:, None] + torch.arange(-W + 1, 1, device=DEVICE)
    return A[idx]


def assemble(Xs, Cs, y, valid, part, strict=True):
    """Return per-part dicts with GPU tensors: X (N,W,D) machinery windows,
    Cw (N,W,p) covariate windows, c (N,p) covariates at the end step, y labels at
    the end step, amb ambiguous mask, t end steps."""
    ends = _window_ends(valid, part, strict)
    Xg = torch.as_tensor(Xs, dtype=torch.float32, device=DEVICE)
    Cg = torch.as_tensor(Cs, dtype=torch.float32, device=DEVICE)
    cy = np.r_[0, np.cumsum(y)]
    out = {}
    for i, name in enumerate(PARTS):
        e = ends[part[ends] == i]
        if len(e) == 0:
            continue
        nfault = cy[e + 1] - cy[e + 1 - W]
        out[name] = {"X": _gather(Xg, e), "Cw": _gather(Cg, e), "c": Cg[e],
                     "y": y[e].astype(int), "amb": (y[e] == 0) & (nfault > 0), "t": e}
    return out


# ---------------------------------------------------------------------- builds
def build_ship(ship, run, policy="v2", split="chrono", purge=PURGE, strict=True,
               faults="v2", mach=None, cov=None, contam=0.0):
    """One run of one vessel. run seeds the test faults (run) and the validation
    pseudo-faults (100 + run)."""
    X, C, valid, mach, cov = load_ship(ship, policy, mach, cov)
    T = len(X)
    part = chrono_parts(T, purge=purge) if split == "chrono" else block_parts(T, purge=purge)
    tr = (part == 0) & valid
    muX, sdX = X[tr].mean(0), X[tr].std(0) + 1e-6
    muC, sdC = C[tr].mean(0), C[tr].std(0) + 1e-6
    Xs = np.where(valid[:, None], (X - muX) / sdX, np.nan)
    Cs = np.where(valid[:, None], (C - muC) / sdC, np.nan)
    Xs = np.nan_to_num(Xs)   # invalid rows never enter a window
    Cs = np.nan_to_num(Cs)
    y = np.zeros(T, int)
    flog = []
    if faults == "orig":
        inject_orig(Xs, y, (part == 3) & valid, np.random.default_rng(0 if run == 0 else run), flog)
    elif faults == "context":
        el = (part == 3) & valid
        pidx = [i for i, m in enumerate(mach) if "Power" in m or "Torque" in m]
        inject_context(Xs, Cs, y, el, n_faults_for(int(el.sum())), np.random.default_rng(run),
                       pidx, muX, sdX, flog)
        vel = (part == 1) & valid
        inject_v2(Xs, y, vel, n_faults_for(int(vel.sum())), np.random.default_rng(100 + run),
                  types=("step", "ramp"))
    else:
        el = (part == 3) & valid
        inject_v2(Xs, y, el, n_faults_for(int(el.sum())), np.random.default_rng(run), log=flog)
        if (part == 1).any():
            vel = (part == 1) & valid
            inject_v2(Xs, y, vel, n_faults_for(int(vel.sum())),
                      np.random.default_rng(100 + run), types=("step", "ramp"))
    if contam > 0:
        etr = (part == 0) & valid
        inject_v2(Xs, y, etr, int(round(contam * etr.sum() / 67)), np.random.default_rng(200 + run))
    d = assemble(Xs, Cs, y, valid, part, strict)
    d.update({"name": ship, "D": X.shape[1], "p": C.shape[1], "faults": flog,
              "mach": mach, "cov": cov, "muC": muC, "sdC": sdC, "rows": T,
              "valid_rows": int(valid.sum()), "Cs": Cs, "valid": valid, "part": part,
              "c_train_median": np.median(Cs[(part == 0) & valid], 0)})
    return d


def build_synth(run, faults="v2", contam=0.0, **_):
    """Synthetic stream of the submitted paper (shared world, seed 100); separate
    streams per part joined by invalid purge gaps; v2 faults (or context faults)."""
    world = SYN.make_world(D=8, p=3, K=4, seed=100)
    lens = {"train": 6000, "val": 3000, "cal": 5000, "test": 6000}
    seeds = {"train": 1, "val": 4, "cal": 2, "test": 3}
    xs, cs, parts, valids = [], [], [], []
    for i, name in enumerate(PARTS):
        s = SYN.make_stream(world, n=lens[name], seed=seeds[name] + 10 * run)
        xs += [s["x"], np.zeros((PURGE, 8), np.float32)]
        cs += [s["c"], np.zeros((PURGE, 3), np.float32)]
        parts += [np.full(lens[name], i), -np.ones(PURGE, int)]
        valids += [np.ones(lens[name], bool), np.zeros(PURGE, bool)]
    X, C = np.concatenate(xs).astype(np.float64), np.concatenate(cs).astype(np.float64)
    part, valid = np.concatenate(parts), np.concatenate(valids)
    tr = part == 0
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
    C = (C - C[tr].mean(0)) / (C[tr].std(0) + 1e-6)
    y = np.zeros(len(X), int)
    flog = []
    el = (part == 3) & valid
    if faults == "context":
        inject_context(X, C, y, el, n_faults_for(int(el.sum())), np.random.default_rng(run), log=flog)
    else:
        inject_v2(X, y, el, n_faults_for(int(el.sum())), np.random.default_rng(run), log=flog)
    vel = (part == 1) & valid
    inject_v2(X, y, vel, n_faults_for(int(vel.sum())), np.random.default_rng(100 + run),
              types=("step", "ramp"))
    if contam > 0:
        etr = (part == 0) & valid
        inject_v2(X, y, etr, int(round(contam * etr.sum() / 67)), np.random.default_rng(200 + run))
    d = assemble(X, C, y, valid, part, True)
    d.update({"Cs": C, "valid": valid, "part": part, "c_train_median": np.median(C[part == 0], 0)})
    d.update({"name": "synthetic", "D": 8, "p": 3, "faults": flog, "mach": [f"x{i}" for i in range(8)],
              "cov": [f"c{i}" for i in range(3)], "rows": len(X), "valid_rows": int(valid.sum())})
    return d


def build(name, run, **kw):
    return build_synth(run, **kw) if name == "synthetic" else build_ship(name, run, **kw)


def counts(d):
    return {k: int(len(d[k]["y"])) for k in PARTS if k in d} | {
        "test_fault_windows": int(d["test"]["y"].sum()),
        "test_ambiguous": int(d["test"]["amb"].sum()),
        "n_test_faults": len(d["faults"])}


if __name__ == "__main__":
    for nm in ("synthetic",) + SHIPS:
        d = build(nm, 0)
        print(nm, json.dumps(counts(d)), d["X"].shape if "X" in d else "",
              {k: tuple(d[k]["X"].shape) for k in PARTS if k in d}, d["X" if False else "test"]["X"].device)
