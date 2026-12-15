"""Frozen window encoders Phi: R^{W x D} -> R^d, all on the GPU.

* "rp"  : the submitted encoder, a fixed Gaussian random projection N(0, 1/(W D))
          of the flattened window, standardised on the training embeddings.
* "pca" : a learned linear encoder, the top-d principal directions of the healthy
          training windows (Reviewer 1, comment 1).
* "ae"  : a learned nonlinear encoder, the bottleneck of an MLP autoencoder trained
          on the healthy training windows (Reviewer 1, comment 1).

retention(): how much of the window the embedding keeps (Reviewer 1, comment 1):
  - dist_spearman: Spearman correlation between pairwise distances of flattened
    windows and of embeddings (5,000 random pairs);
  - linear_r2: share of the variance of the flattened window that a ridge map
    from z recovers on held-out healthy windows.
"""
import torch
import torch.nn as nn

from gpu import DEVICE


class Encoder:
    def __init__(self, kind, W, D, d=64, seed=7):
        self.kind, self.W, self.D, self.d, self.seed = kind, W, D, min(d, W * D), seed

    def _flat(self, X):
        return X.reshape(len(X), -1)

    def fit(self, Xtr):
        F = self._flat(Xtr)
        g = torch.Generator(device=DEVICE).manual_seed(self.seed)
        if self.kind == "rp":
            self.R = torch.randn(F.shape[1], self.d, generator=g, device=DEVICE) / (F.shape[1] ** 0.5)
        elif self.kind == "pca":
            self.m = F.mean(0, keepdim=True)
            _, _, V = torch.linalg.svd((F - self.m).double(), full_matrices=False)
            self.R = V[: self.d].T.float()
        elif self.kind == "ae":
            torch.manual_seed(self.seed)
            Din = F.shape[1]
            self.net_e = nn.Sequential(nn.Linear(Din, 256), nn.GELU(), nn.Linear(256, self.d)).to(DEVICE)
            self.net_d = nn.Sequential(nn.Linear(self.d, 256), nn.GELU(), nn.Linear(256, Din)).to(DEVICE)
            ps = list(self.net_e.parameters()) + list(self.net_d.parameters())
            opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-4)
            for _ in range(30):
                perm = torch.randperm(len(F), device=DEVICE)
                for i in range(0, len(F), 256):
                    b = F[perm[i:i + 256]]
                    opt.zero_grad()
                    ((self.net_d(self.net_e(b)) - b) ** 2).mean().backward()
                    opt.step()
            self.net_e.eval()
        z = self._raw(Xtr)
        self.mu, self.sd = z.mean(0, keepdim=True), z.std(0, keepdim=True) + 1e-6
        return self

    @torch.no_grad()
    def _raw(self, X):
        F = self._flat(X)
        if self.kind == "rp":
            return F @ self.R
        if self.kind == "pca":
            return (F - self.m) @ self.R
        return torch.cat([self.net_e(F[i:i + 8192]) for i in range(0, len(F), 8192)])

    @torch.no_grad()
    def encode(self, X):
        return (self._raw(X) - self.mu) / self.sd


@torch.no_grad()
def retention(enc, Xtr, Xte_healthy, n_pairs=5000, seed=0, ridge=1e-3):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    F = enc._flat(Xte_healthy)
    Z = enc.encode(Xte_healthy)
    i = torch.randint(len(F), (n_pairs,), generator=g, device=DEVICE)
    j = torch.randint(len(F), (n_pairs,), generator=g, device=DEVICE)
    dx = (F[i] - F[j]).norm(dim=1)
    dz = (Z[i] - Z[j]).norm(dim=1)
    rk = lambda v: v.argsort().argsort().double()
    a, b = rk(dx), rk(dz)
    a, b = a - a.mean(), b - b.mean()
    spear = float((a * b).sum() / (a.norm() * b.norm()))
    # ridge map z -> flattened window, fitted on training windows (float64 solve)
    Ftr, Ztr = enc._flat(Xtr).double(), enc.encode(Xtr).double()
    Zt1 = torch.cat([Ztr, torch.ones(len(Ztr), 1, dtype=torch.float64, device=DEVICE)], 1)
    A = Zt1.T @ Zt1 + ridge * len(Ztr) * torch.eye(Zt1.shape[1], dtype=torch.float64, device=DEVICE)
    Bm = torch.linalg.solve(A, Zt1.T @ Ftr)
    Z1 = torch.cat([Z.double(), torch.ones(len(Z), 1, dtype=torch.float64, device=DEVICE)], 1)
    res = F.double() - Z1 @ Bm
    r2 = 1 - float((res ** 2).sum() / ((F.double() - F.double().mean(0)) ** 2).sum())
    return {"dist_spearman": spear, "linear_r2": r2}
