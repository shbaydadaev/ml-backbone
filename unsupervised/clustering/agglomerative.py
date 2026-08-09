"""Agglomerative (bottom-up hierarchical) clustering; single/complete/average linkage."""
import numpy as np


class Agglomerative:
    def __init__(self, n_clusters=2, linkage="average"):
        self.n_clusters, self.linkage = n_clusters, linkage

    def _dist(self, A, B):
        d = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
        return {"single": d.min, "complete": d.max, "average": d.mean}[self.linkage]()

    def fit(self, X):
        clusters = [[i] for i in range(len(X))]
        while len(clusters) > self.n_clusters:
            best, pair = np.inf, None
            for a in range(len(clusters)):                    # O(n^3) teaching version
                for b in range(a + 1, len(clusters)):
                    d = self._dist(X[clusters[a]], X[clusters[b]])
                    if d < best:
                        best, pair = d, (a, b)
            a, b = pair
            clusters[a] += clusters.pop(b)                    # merge closest pair
        self.labels = np.empty(len(X), int)
        for cid, members in enumerate(clusters):
            self.labels[members] = cid
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, .3, (40, 2)), rng.normal(3, .3, (40, 2)), rng.normal([0, 3], .3, (40, 2))])
    m = Agglomerative(3).fit(X)
    print("cluster sizes:", np.bincount(m.labels))
