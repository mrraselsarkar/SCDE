"""Synthetic marine-machinery dataset with environment confounding, operating
regimes, temporal dependence, and injected faults.

A single physical "world" (the environment -> machinery map and the regime
centres) is SHARED across train/calib/test; only the regime sequence, noise
realisation, and faults differ per split. Healthy machinery readings depend
nonlinearly on environmental/operational covariates and operate in K persistent
regimes. Faults are deviations NOT explained by the covariates.
"""
import numpy as np


def make_world(D=8, p=3, K=4, seed=100):
    """The fixed physical ship: environment->machinery map + regime centres."""
    rng = np.random.default_rng(seed)
    return {
        "D": D, "p": p, "K": K,
        "W1": rng.normal(0, 1.0, size=(D, p)),
        "W2": rng.normal(0, 1.0, size=(D, p)),
        "centres": rng.uniform(-2.0, 2.0, size=(K, p)),
    }


def _ar1(n, d, phi, rng):
    e = rng.normal(0, 1.0, size=(n, d))
    x = np.zeros((n, d))
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * e[t]
    return x


def make_stream(world, n=6000, phi=0.6, seed=0,
                inject_faults=False, n_faults=8, fault_len=60):
    rng = np.random.default_rng(seed)
    D, p, K = world["D"], world["p"], world["K"]
    W1, W2, centres = world["W1"], world["W2"], world["centres"]

    # persistent operating regimes (temporal block structure)
    regime = np.zeros(n, dtype=int)
    t = 0
    while t < n:
        g = int(rng.integers(0, K))
        dur = int(rng.integers(150, 400))
        regime[t:t + dur] = g
        t += dur

    c = centres[regime] + rng.normal(0, 0.25, size=(n, p))

    # nonlinear environment -> healthy machinery map (shared world)
    base = c @ W1.T + np.sin(c) @ W2.T + 0.5 * (c ** 2) @ np.abs(W1).T

    # extreme regimes are noisier (this is what trips a global threshold)
    noise_scale = (0.4 + 0.9 * (regime / max(K - 1, 1)))[:, None]
    x = base + _ar1(n, D, phi, rng) * noise_scale
    y = np.zeros(n, dtype=int)

    faults = []
    if inject_faults:
        lo = int(0.15 * n)
        starts = np.sort(rng.choice(np.arange(lo, n - fault_len - 1),
                                    size=n_faults, replace=False))
        for s0 in starts:
            chans = rng.choice(D, size=int(rng.integers(1, 3)), replace=False)
            mag = rng.uniform(3.0, 5.0)
            if rng.integers(0, 2) == 0:               # step
                x[s0:s0 + fault_len][:, chans] += mag
                kind = "step"
            else:                                     # ramp (incipient)
                ramp = np.linspace(0, mag, fault_len)[:, None]
                x[s0:s0 + fault_len][:, chans] += ramp
                kind = "ramp"
            y[s0:s0 + fault_len] = 1
            faults.append({"start": int(s0), "len": int(fault_len),
                           "mag": float(mag), "kind": kind})

    return {"x": x.astype(np.float32), "c": c.astype(np.float32),
            "regime": regime, "y": y, "faults": faults}


def make_windows(stream, W=24):
    """For window ending at t:
       Xcur  = x[t-W+1 : t+1]  (current machinery window -> frozen encoder, target)
       Xprev = x[t-W : t]      (lagged machinery window -> baseline input)
       ccur  = c[t]            (current covariates -> FiLM conditioning)
       label = y[t], regime = regime[t]
    The baseline forecasts the current embedding from the lagged window, so a
    fault onset (lagged window still healthy) produces a large residual.
    """
    x, c, regime, y = stream["x"], stream["c"], stream["regime"], stream["y"]
    n = len(x)
    Xcur, Xprev, ccur, gg, yy = [], [], [], [], []
    for t in range(W, n):
        Xcur.append(x[t - W + 1:t + 1])
        Xprev.append(x[t - W:t])
        ccur.append(c[t]); gg.append(regime[t]); yy.append(y[t])
    return (np.asarray(Xcur, np.float32), np.asarray(Xprev, np.float32),
            np.asarray(ccur, np.float32), np.asarray(gg), np.asarray(yy))


def save_csv(stream, path):
    # numpy-only writer (avoids pandas/pyarrow, which conflicts with torch here)
    x, c = stream["x"], stream["c"]
    D, p = x.shape[1], c.shape[1]
    header = ",".join([f"chan_{i}" for i in range(D)] +
                      [f"cov_{j}" for j in range(p)] + ["regime", "fault"])
    arr = np.column_stack([x, c, stream["regime"].reshape(-1, 1),
                           stream["y"].reshape(-1, 1)])
    np.savetxt(path, arr, delimiter=",", header=header, comments="", fmt="%.6g")
