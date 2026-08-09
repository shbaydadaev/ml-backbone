"""t-SNE (compact teaching version): match high-D Gaussian neighbor probabilities
with low-D Student-t probabilities by minimizing KL divergence.
Simplified: fixed sigma per point via crude perplexity search, plain momentum GD,
no early exaggeration / Barnes-Hut. For real use: sklearn.manifold.TSNE or openTSNE."""
import numpy as np


def _p_matrix(X, perplexity=20.0):
    n = len(X)
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    P = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        lo, hi = 1e-10, 1e4                                     # binary search precision beta
        for _ in range(40):
            beta = (lo + hi) / 2
            p = np.exp(-d2[i] * beta); p[i] = 0
            p /= p.sum() + 1e-12
            H = -(p[p > 0] * np.log(p[p > 0])).sum()
            lo, hi = (beta, hi) if H > target else (lo, beta)
        P[i] = p
    P = (P + P.T) / (2 * n)
    return np.maximum(P, 1e-12)


def tsne(X, dim=2, perplexity=20.0, n_iters=400, lr=100.0, seed=0):
    rng = np.random.default_rng(seed)
    P = _p_matrix(X, perplexity)
    Y = rng.normal(0, 1e-2, (len(X), dim))
    V = np.zeros_like(Y)
    for it in range(n_iters):
        d2 = ((Y[:, None] - Y[None]) ** 2).sum(-1)
        num = 1 / (1 + d2); np.fill_diagonal(num, 0)            # Student-t kernel
        Q = np.maximum(num / num.sum(), 1e-12)
        PQ = (P - Q) * num
        grad = 4 * ((np.diag(PQ.sum(1)) - PQ) @ Y)
        V = 0.8 * V - lr * grad
        Y += V
        Y -= Y.mean(0)
    return Y


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, .5, (50, 10)) for c in (0, 4, 8)])
    Y = tsne(X)
    labels = np.repeat([0, 1, 2], 50)
    spread = [np.linalg.norm(Y[labels == c].mean(0)) for c in range(3)]
    print("3 clusters embedded to 2-D; centroid norms:", np.round(spread, 2))
