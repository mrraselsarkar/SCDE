"""Detection metrics and the paired moving-block bootstrap (Reviewer 2, comment 3).

Point estimates use scikit-learn on arrays below 10^5 values (CPU, rule 3).
The bootstrap draws all block-resample indices at once and computes AUROC and
average precision for every draw as one batched GPU operation.
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from gpu import DEVICE


def segments(y, t):
    """Id of the contiguous fault event of each positive window (time-ordered)."""
    seg = np.full(len(y), -1)
    cur = -1
    for i in range(len(y)):
        if y[i] == 1:
            if i == 0 or y[i - 1] == 0 or t[i] - t[i - 1] > 1:
                cur += 1
            seg[i] = cur
    return seg


def _thresholds(s, k=400):
    return np.unique(np.quantile(s, np.linspace(0.5, 1.0, k)))


def best_f1(y, s):
    p, r, _ = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(f.max())


def pa_f1(y, s, seg):
    """Best F1 after point adjustment over thresholds (GPU-batched)."""
    th = torch.as_tensor(_thresholds(s), device=DEVICE, dtype=torch.float64)
    S = torch.as_tensor(s, device=DEVICE, dtype=torch.float64)
    Y = torch.as_tensor(y, device=DEVICE).bool()
    G = torch.as_tensor(seg, device=DEVICE)
    pred = S[None, :] > th[:, None]                       # (T, N)
    nseg = int(seg.max()) + 1
    hit = torch.zeros(len(th), nseg, device=DEVICE, dtype=torch.bool)
    pos = G >= 0
    hit.index_put_((torch.arange(len(th), device=DEVICE)[:, None].expand(-1, int(pos.sum())),
                    G[pos][None, :].expand(len(th), -1)), pred[:, pos], accumulate=True)
    adj = pred.clone()
    adj[:, pos] = hit[:, G[pos]]
    tp = (adj & Y).sum(1).double()
    fp = (adj & ~Y).sum(1).double()
    fn = (~adj & Y).sum(1).double()
    f = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    return float(f.max())


def event_f1(y, s, seg):
    """Event recall (an event counts when one of its windows is flagged) with
    window-level precision, best over thresholds."""
    th = torch.as_tensor(_thresholds(s), device=DEVICE, dtype=torch.float64)
    S = torch.as_tensor(s, device=DEVICE, dtype=torch.float64)
    Y = torch.as_tensor(y, device=DEVICE).bool()
    G = torch.as_tensor(seg, device=DEVICE)
    pred = S[None, :] > th[:, None]
    nseg = int(seg.max()) + 1
    pos = G >= 0
    hit = torch.zeros(len(th), nseg, device=DEVICE, dtype=torch.bool)
    hit.index_put_((torch.arange(len(th), device=DEVICE)[:, None].expand(-1, int(pos.sum())),
                    G[pos][None, :].expand(len(th), -1)), pred[:, pos], accumulate=True)
    rec = hit.double().mean(1)
    prec = (pred & Y).sum(1).double() / pred.sum(1).clamp(min=1)
    f = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    return float(f.max())


def all_metrics(y, s, t):
    seg = segments(y, t)
    return {"auroc": float(roc_auc_score(y, s)), "aupr": float(average_precision_score(y, s)),
            "best_f1": best_f1(y, s), "pa_f1": pa_f1(y, s, seg), "event_f1": event_f1(y, s, seg)}


# --------------------------------------------------------------------- bootstrap
def block_indices(N, B, L, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    nb = int(np.ceil(N / L))
    starts = torch.randint(0, max(1, N - L + 1), (B, nb), generator=g, device=DEVICE)
    idx = (starts[:, :, None] + torch.arange(L, device=DEVICE)).reshape(B, -1)[:, :N]
    return idx


def batched_auroc_ap(y, S, idx):
    """y (N,), S (M,N) scores of M methods, idx (B,N) -> auroc, ap of shape (M,B)."""
    Y = torch.as_tensor(y, device=DEVICE).double()[idx]                  # (B,N)
    n1 = Y.sum(1)
    n0 = Y.shape[1] - n1
    au, ap = [], []
    for s in S:
        x = torch.as_tensor(s, device=DEVICE).double()[idx]
        r = x.argsort(1).argsort(1).double() + 1
        au.append(((r * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0))
        o = x.argsort(1, descending=True)
        ys = torch.gather(Y, 1, o)
        tp = ys.cumsum(1)
        prec = tp / torch.arange(1, Y.shape[1] + 1, device=DEVICE)
        ap.append((prec * ys).sum(1) / n1)
    return torch.stack(au), torch.stack(ap)


def paired_delta_ci(runs, B=1000, L=288, seed=0):
    """runs: list of (y, s_a, s_b), one per run (time-ordered test windows).
    Hierarchical moving-block bootstrap: each draw resamples blocks within every
    run, the AUROC/AP differences (a - b) are averaged over runs. Returns point
    estimates and 95 % percentile intervals."""
    dau, dap = [], []
    pa = {"auroc": [], "aupr": []}
    for k, (y, sa, sb) in enumerate(runs):
        idx = block_indices(len(y), B, L, seed + k)
        au, ap = batched_auroc_ap(y, np.stack([sa, sb]), idx)
        dau.append(au[0] - au[1])            # a draw without a fault window gives NaN
        dap.append(ap[0] - ap[1])
        pa["auroc"].append(roc_auc_score(y, sa) - roc_auc_score(y, sb))
        pa["aupr"].append(average_precision_score(y, sa) - average_precision_score(y, sb))
    dau = torch.nanmean(torch.stack(dau), 0).cpu().numpy()
    dap = torch.nanmean(torch.stack(dap), 0).cpu().numpy()
    return {"d_auroc": float(np.mean(pa["auroc"])), "d_auroc_ci": np.nanpercentile(dau, [2.5, 97.5]).tolist(),
            "d_aupr": float(np.mean(pa["aupr"])), "d_aupr_ci": np.nanpercentile(dap, [2.5, 97.5]).tolist(),
            "wins_auroc": int(sum(v > 0 for v in pa["auroc"])), "wins_aupr": int(sum(v > 0 for v in pa["aupr"])),
            "n_runs": len(runs)}
