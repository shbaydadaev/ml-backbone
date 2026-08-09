"""Fuzzy C-Means: soft K-Means. Each point gets membership u_ij ∈ [0,1], Σ_j u_ij = 1.
Fuzzifier m > 1 controls softness (m→1 hard K-Means; larger m = fuzzier)."""
import numpy as np


class FuzzyCMeans:
    def __init__(self, c=3, m=2.0, n_iters=150, seed=0):
        self.c, self.m, self.n_iters, self.rng = c, m, n_iters, np.random.default_rng(seed)

    def fit(self, X):
        n = len(X)
        U = self.rng.dirichlet(np.ones(self.c), size=n)       # random memberships
        for _ in range(self.n_iters):
            Um = U ** self.m
            self.centers = (Um.T @ X) / Um.sum(0)[:, None]    # weighted means
            d = np.sqrt(((X[:, None] - self.centers[None]) ** 2).sum(-1)) + 1e-12
            inv = d ** (-2 / (self.m - 1))
            newU = inv / inv.sum(1, keepdims=True)            # membership update
            if np.abs(newU - U).max() < 1e-5:
                U = newU; break
            U = newU
        self.U, self.labels = U, U.argmax(1)
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, .8, (100, 2)), rng.normal(2, .8, (100, 2))])
    f = FuzzyCMeans(c=2).fit(X)
    mid = np.abs(f.U[:, 0] - 0.5) < 0.2
    print(f"points with ambiguous membership (between clusters): {mid.sum()}")
