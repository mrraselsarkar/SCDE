"""SCDE views and baseline detectors, on the GPU.

Every function trains on healthy training data and returns a list of score
vectors (float64 numpy, higher = more anomalous), one per evaluation set.

SCDE views (same architectures and epochs as the submitted version, ported to
CUDA): cd (conditional density, gmm_torch), cd_uncond (-log p(z), conditioning
ablation), cd_joint (-log p(z,c), no marginal correction), ae (plain AE on z, 3
seeds), cae (gated conditional denoising AE, h=24), hae (gated conditional AE with
heteroscedastic residual, h=8), knn (mean distance to 5 nearest healthy
embeddings), ocsvm.

Baselines: raw_distance, isoforest, ocsvm, autoencoder, nbm_linear on z;
dlinear, patchtst, lstm_ae, clstm_ae (conditioned on the covariate window) on the
raw windows.

CPU parts: IsolationForest and the one-class SVM use scikit-learn (no GPU
implementation); the one-class SVM is fitted on a 4,000-window subset, as in the
submitted version.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

import gmm_torch as G
from gpu import DEVICE, n

BATCH = 256


def _train(model, loss_fn, tensors, epochs, seed, lr=1e-3, wd=1e-4):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    N = len(tensors[0])
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=DEVICE)
        for i in range(0, N, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model, [t[b] for t in tensors]).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def _batched(f, *ts, bs=8192):
    return torch.cat([f(*[t[i:i + bs] for t in ts]) for i in range(0, len(ts[0]), bs)])


# =========================================================== conditional density
def cd_fit(z, c, K, seeds=(0, 1, 2)):
    J = torch.cat([z, c], 1)
    return [G.TorchGMM(K, seed=s).fit(J) for s in seeds]


def cd_scores(gs, evals, obs=None):
    out = []
    for i, (z, c) in enumerate(evals):
        o = None if obs is None else obs[i]
        out.append(n(sum(G.cond_score(g, z, c, o) for g in gs) / len(gs)))
    return out


def cd_uncond(z_tr, evals, K=6, seeds=(0, 1, 2)):
    gs = [G.TorchGMM(K, seed=s).fit(z_tr) for s in seeds]
    return [n(-sum(g.score_samples(z) for g in gs) / len(gs)) for z, _ in evals]


def cd_joint(gs, evals):
    return [n(-sum(g.score_samples(torch.cat([z, c], 1)) for g in gs) / len(gs)) for z, c in evals]


# =============================================================== reconstruction
class _AE(nn.Module):
    def __init__(self, d, h=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, h))
        self.dec = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def autoencoder(z_tr, evals, seed=0, epochs=20):
    m = _train(_AE(z_tr.shape[1]).to(DEVICE), lambda m, b: F.mse_loss(m(b[0]), b[0]), [z_tr], epochs, seed)
    return [n(_batched(lambda x: ((x - m(x)) ** 2).mean(1), z).double()) for z in evals]


def ae_view(z_tr, evals, norm_idx, seed=0, epochs=20):
    """SCDE 'ae' view: 3 seeds, each robust-normalised on evals[norm_idx] (the
    calibration split) before averaging, as in the submitted version."""
    acc = None
    for s in (seed, seed + 1, seed + 2):
        sc = autoencoder(z_tr, evals, s, epochs)
        med = np.median(sc[norm_idx]); iqr = np.subtract(*np.quantile(sc[norm_idx], [.75, .25])) + 1e-9
        sc = [(x - med) / iqr for x in sc]
        acc = sc if acc is None else [a + b for a, b in zip(acc, sc)]
    return [a / 3 for a in acc]


class _GatedCondAE(nn.Module):
    def __init__(self, d, p, h, dm=128, deep=False):
        super().__init__()
        if deep:
            self.enc = nn.Sequential(nn.Linear(d, dm), nn.GELU(), nn.Linear(dm, dm), nn.GELU(), nn.Linear(dm, h))
            self.dec = nn.Sequential(nn.Linear(h, dm), nn.GELU(), nn.Linear(dm, dm), nn.GELU(), nn.Linear(dm, d))
        else:
            self.enc = nn.Sequential(nn.Linear(d, dm), nn.GELU(), nn.Linear(dm, h))
            self.dec = nn.Sequential(nn.Linear(h, dm), nn.GELU(), nn.Linear(dm, d))
        self.film = nn.Sequential(nn.Linear(p, dm), nn.GELU(), nn.Linear(dm, 2 * h))
        self.gate = nn.Parameter(torch.zeros(h))

    def forward(self, z, c):
        l = self.enc(z)
        g, b = self.film(c).chunk(2, -1)
        gate = torch.sigmoid(self.gate)
        return self.dec(l + gate * ((g * l + b) - l))


def _dmse(noise):
    return lambda m, b: F.mse_loss(m(b[0] + noise * torch.randn_like(b[0]), b[1]), b[0])


def cae_view(z_tr, c_tr, evals, seed=0):
    m = _train(_GatedCondAE(z_tr.shape[1], c_tr.shape[1], 24, deep=True).to(DEVICE), _dmse(0.1),
               [z_tr, c_tr], 40, seed)
    return [n(_batched(lambda z, c: ((z - m(z, c)) ** 2).mean(1), z, c).double()) for z, c in evals], m


class _VarNet(nn.Module):
    def __init__(self, p, d, dm=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(p, dm), nn.GELU(), nn.Linear(dm, d))

    def forward(self, c):
        return self.net(c).clamp(-8, 8)


def hae_view(z_tr, c_tr, evals, seed=0):
    d, p = z_tr.shape[1], c_tr.shape[1]
    ae = _train(_GatedCondAE(d, p, 8).to(DEVICE), _dmse(0.1), [z_tr, c_tr], 40, seed)
    with torch.no_grad():
        r_tr = z_tr - _batched(ae, z_tr, c_tr)
    vn = _train(_VarNet(p, d).to(DEVICE), lambda m, b: (m(b[1]) + b[0] ** 2 / m(b[1]).exp()).mean(),
                [r_tr, c_tr], 25, seed)
    out = [hae_score((ae, vn), z, c) for z, c in evals]
    return out, (ae, vn)


@torch.no_grad()
def hae_score(models, z, c):
    ae, vn = models
    r = z - _batched(ae, z, c)
    s = _batched(vn, c).mul(0.5).exp()
    return n(((r / (s + 1e-6)) ** 2).mean(1).double())


# ===================================================================== geometry
def knn_view(z_tr, evals, k=5, nsub=8000, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    idx = torch.randperm(len(z_tr), generator=g, device=DEVICE)[:nsub]
    ref = z_tr[idx]
    return [n(_batched(lambda x: torch.cdist(x, ref).topk(k, largest=False).values.mean(1), z, bs=4096).double())
            for z in evals]


def ocsvm_view(z_tr, evals, seed=0, nsub=4000):
    rng = np.random.default_rng(seed)
    Z = n(z_tr)
    idx = rng.choice(len(Z), min(nsub, len(Z)), replace=False)
    m = OneClassSVM(nu=0.05, gamma="scale").fit(Z[idx])
    return [-m.decision_function(n(z)).astype(np.float64) for z in evals]


# ================================================================ z baselines
def raw_distance(z_tr, evals):
    mu = z_tr.mean(0, keepdim=True)
    return [n((z - mu).norm(dim=1).double()) for z in evals]


def isoforest(z_tr, evals, seed=0):
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=4).fit(n(z_tr))
    return [-m.score_samples(n(z)).astype(np.float64) for z in evals]


def nbm_linear(z_tr, c_tr, evals, alpha=1.0):
    """Ridge map c -> z (float64 solve on the GPU), residual norm."""
    C1 = torch.cat([c_tr, torch.ones(len(c_tr), 1, device=DEVICE)], 1).double()
    A = C1.T @ C1 + alpha * torch.eye(C1.shape[1], dtype=torch.float64, device=DEVICE)
    A[-1, -1] -= alpha                                      # no penalty on the intercept
    B = torch.linalg.solve(A, C1.T @ z_tr.double())
    out = []
    for z, c in evals:
        c1 = torch.cat([c, torch.ones(len(c), 1, device=DEVICE)], 1).double()
        out.append(n((z.double() - c1 @ B).norm(dim=1)))
    return out


# ============================================================== raw-window models
class _DLinear(nn.Module):
    def __init__(self, W, kernel=5):
        super().__init__()
        self.k = kernel
        self.lt, self.ls = nn.Linear(W, W), nn.Linear(W, W)

    def forward(self, x):
        xt = x.transpose(1, 2)
        pad = self.k // 2
        tr = F.avg_pool1d(F.pad(xt, (pad, pad), mode="replicate"), self.k, stride=1)
        return (self.lt(tr) + self.ls(xt - tr)).transpose(1, 2)


class _PatchTST(nn.Module):
    def __init__(self, W, dm=64, patch=6, nhead=4, nl=2):
        super().__init__()
        self.patch, self.np_ = patch, max(1, W // patch)
        self.L = self.np_ * patch
        self.emb = nn.Linear(patch, dm)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, nhead, 2 * dm, batch_first=True), nl)
        self.proj = nn.Linear(dm, patch)

    def forward(self, x):
        B, W, D = x.shape
        xt = x.transpose(1, 2).reshape(B * D, W)[:, :self.L]
        rec = self.proj(self.tr(self.emb(xt.reshape(B * D, self.np_, self.patch)))).reshape(B * D, self.L)
        if self.L < W:
            rec = F.pad(rec, (0, W - self.L), mode="replicate")
        return rec.reshape(B, D, W).transpose(1, 2)


class _LSTMAE(nn.Module):
    """Sequence autoencoder; with p > 0 the covariate window is concatenated to
    the input and to the decoder input at every step (conditioned variant)."""

    def __init__(self, D, p=0, h=64):
        super().__init__()
        self.p = p
        self.enc = nn.LSTM(D + p, h, batch_first=True)
        self.dec = nn.LSTM(h + p, h, batch_first=True)
        self.out = nn.Linear(h, D)

    def forward(self, x, cw=None):
        inp = x if cw is None else torch.cat([x, cw], -1)
        _, (hT, _) = self.enc(inp)
        rep = hT[-1][:, None, :].expand(-1, x.shape[1], -1)
        if cw is not None:
            rep = torch.cat([rep, cw], -1)
        o, _ = self.dec(rep)
        return self.out(o)


def _recon_scores(m, evals, cond):
    f = (lambda x, cw: ((x - m(x, cw)) ** 2).mean((1, 2))) if cond else (lambda x: ((x - m(x)) ** 2).mean((1, 2)))
    return [n(_batched(f, *e, bs=2048).double()) for e in evals]


def dlinear(X_tr, evals, W, seed=0):
    m = _train(_DLinear(W).to(DEVICE), lambda m, b: F.mse_loss(m(b[0]), b[0]), [X_tr], 12, seed)
    return _recon_scores(m, [(x,) for x in evals], False)


def patchtst(X_tr, evals, W, seed=0):
    m = _train(_PatchTST(W).to(DEVICE), lambda m, b: F.mse_loss(m(b[0]), b[0]), [X_tr], 12, seed)
    return _recon_scores(m, [(x,) for x in evals], False)


def lstm_ae(X_tr, evals, seed=0):
    m = _train(_LSTMAE(X_tr.shape[2]).to(DEVICE), lambda m, b: F.mse_loss(m(b[0]), b[0]), [X_tr], 15, seed)
    return _recon_scores(m, [(x,) for x in evals], False)


def clstm_ae(X_tr, Cw_tr, evals, seed=0):
    m = _train(_LSTMAE(X_tr.shape[2], Cw_tr.shape[2]).to(DEVICE),
               lambda m, b: F.mse_loss(m(b[0], b[1]), b[0]), [X_tr, Cw_tr], 15, seed)
    return _recon_scores(m, evals, True)
