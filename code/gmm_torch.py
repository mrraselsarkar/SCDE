"""Full-covariance Gaussian mixture on the GPU (float64, EM), mirroring
sklearn.mixture.GaussianMixture(covariance_type="full", reg_covar=1e-4, k-means
initialisation, tol=1e-3, max_iter=100) used in the submitted version.

Adds what the revision needs:
* cond_score: -log p(z | c) = -log p(z, c) + log p(c) by block marginalisation;
* cond_score with a per-sample observed-covariate mask: the missing covariates are
  integrated out exactly, -log p(z | c_obs) (Reviewer 1, comment 5), instead of
  imputing them;
* regime_posterior: argmax_k p(k | c) from the covariate marginal of the same
  mixture, which ties the alarm regimes to the density components (Reviewer 1,
  comment 4);
* n_params: free parameters of the mixture (Reviewer 2, comment 2).

Float64 is used throughout because the Cholesky factors of 67-73 dimensional
covariances are ill-conditioned in float32.
"""
import math

import torch

from gpu import DEVICE

F64 = torch.float64


def _kmeans(X, K, gen, iters=25):
    N = X.shape[0]
    idx = [int(torch.randint(N, (1,), generator=gen, device=DEVICE))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(1, K):                                    # k-means++ seeding
        p = d2 / d2.sum()
        j = int(torch.multinomial(p, 1, generator=gen))
        idx.append(j)
        d2 = torch.minimum(d2, ((X - X[j]) ** 2).sum(1))
    mu = X[idx].clone()
    for _ in range(iters):
        lab = torch.cdist(X, mu).argmin(1)
        for k in range(K):
            m = lab == k
            if m.any():
                mu[k] = X[m].mean(0)
    return torch.cdist(X, mu).argmin(1)


def _logN(X, mu, L):
    """log N(X; mu, L L^T) for one component, X (N,D)."""
    y = torch.linalg.solve_triangular(L, (X - mu).T, upper=False)
    D = X.shape[1]
    return -0.5 * (y * y).sum(0) - torch.log(torch.diagonal(L)).sum() - 0.5 * D * math.log(2 * math.pi)


class TorchGMM:
    def __init__(self, K, reg=1e-4, max_iter=100, tol=1e-3, seed=0):
        self.K, self.reg, self.max_iter, self.tol, self.seed = K, reg, max_iter, tol, seed

    # ---------------------------------------------------------------- fitting
    def _mstep(self, X, R):
        Nk = R.sum(0) + 1e-10
        self.pi = Nk / Nk.sum()
        self.mu = (R.T @ X) / Nk[:, None]
        D = X.shape[1]
        eye = torch.eye(D, dtype=F64, device=DEVICE)
        cov = []
        for k in range(self.K):
            d = X - self.mu[k]
            cov.append((R[:, k:k + 1] * d).T @ d / Nk[k] + self.reg * eye)
        self.cov = torch.stack(cov)
        self.L = torch.linalg.cholesky(self.cov)

    def _log_resp(self, X):
        lp = torch.stack([_logN(X, self.mu[k], self.L[k]) for k in range(self.K)], 1)
        lp = lp + torch.log(self.pi)
        return lp, torch.logsumexp(lp, 1)

    def fit(self, X):
        X = X.to(F64)
        gen = torch.Generator(device=DEVICE).manual_seed(self.seed)
        lab = _kmeans(X, self.K, gen)
        R = torch.nn.functional.one_hot(lab, self.K).to(F64)
        self._mstep(X, R)
        prev = -math.inf
        for it in range(self.max_iter):
            lp, ll = self._log_resp(X)
            cur = float(ll.mean())
            R = torch.exp(lp - ll[:, None])
            self._mstep(X, R)
            if abs(cur - prev) < self.tol:
                break
            prev = cur
        self.n_iter = it + 1
        return self

    # ---------------------------------------------------------------- scoring
    def score_samples(self, X, dims=None):
        """log density of the full-width X restricted to columns `dims` (the
        marginal of the mixture over those coordinates)."""
        X = X.to(F64)
        if dims is None:
            return self._log_resp(X)[1]
        d = torch.as_tensor(dims, device=DEVICE)
        Xd = X[:, d]
        lp = []
        for k in range(self.K):
            S = self.cov[k][d][:, d]
            lp.append(_logN(Xd, self.mu[k][d], torch.linalg.cholesky(S)) + torch.log(self.pi[k]))
        return torch.logsumexp(torch.stack(lp, 1), 1)

    def n_params(self):
        D = self.mu.shape[1]
        return self.K * (D + D * (D + 1) // 2) + (self.K - 1)


def cond_score(g, Z, Cc, obs=None):
    """-log p(z | c). obs: optional (N,p) bool mask of observed covariates; the
    missing ones are marginalised out exactly."""
    Z, Cc = Z.to(F64), Cc.to(F64)
    dz, p = Z.shape[1], Cc.shape[1]
    J = torch.cat([Z, Cc], 1)
    if obs is None:
        return -(g.score_samples(J) - g.score_samples(J, dims=list(range(dz, dz + p))))
    out = torch.empty(len(Z), dtype=F64, device=DEVICE)
    pats, inv = torch.unique(obs, dim=0, return_inverse=True)
    for i, pat in enumerate(pats):
        m = inv == i
        dims_c = [dz + j for j in torch.where(pat)[0].tolist()]
        lj = g.score_samples(J[m], dims=list(range(dz)) + dims_c)
        lc = g.score_samples(J[m], dims=dims_c) if dims_c else torch.zeros_like(lj)
        out[m] = -(lj - lc)
    return out


def regime_posterior(g, Cc, dz):
    """Hard regime of each covariate vector: argmax_k pi_k N(c; mu_k^c, S_k^cc)."""
    Cc = Cc.to(F64)
    p = Cc.shape[1]
    d = torch.arange(dz, dz + p, device=DEVICE)
    lp = torch.stack([_logN(Cc, g.mu[k][d], torch.linalg.cholesky(g.cov[k][d][:, d]))
                      + torch.log(g.pi[k]) for k in range(g.K)], 1)
    return lp.argmax(1)
