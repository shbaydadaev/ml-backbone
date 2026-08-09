"""DBSCAN: density-based clustering. Core point = ≥ min_pts within eps; noise = label −1."""
import numpy as np


class DBSCAN:
    def __init__(self, eps=0.5, min_pts=5):
        self.eps, self.min_pts = eps, min_pts

    def fit(self, X):
        n = len(X)
        d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
        neigh = [np.where(d2[i] <= self.eps ** 2)[0] for i in range(n)]
        labels = np.full(n, -1)
        cid = 0
        for i in range(n):
            if labels[i] != -1 or len(neigh[i]) < self.min_pts:
                continue
            labels[i] = cid                                   # new cluster seed
            queue = list(neigh[i])
            while queue:
                j = queue.pop()
                if labels[j] == -1:
                    labels[j] = cid
                    if len(neigh[j]) >= self.min_pts:         # expand from core points only
                        queue.extend(k for k in neigh[j] if labels[k] == -1)
            cid += 1
        self.labels = labels
        return self


def two_moons(n=300, noise=0.06, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    return np.vstack([a, b]) + rng.normal(0, noise, (n, 2))


if __name__ == "__main__":
    X = two_moons()
    m = DBSCAN(eps=0.25, min_pts=5).fit(X)
    print("clusters found:", len(set(m.labels) - {-1}), " noise points:", (m.labels == -1).sum())
