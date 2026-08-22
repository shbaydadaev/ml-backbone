"""K-Means (Lloyd's algorithm) with k-means++ initialization."""
import numpy as np


class KMeans:
    def __init__(self, k=3, n_iters=100, seed=0, n_init=5):
        self.k, self.n_iters, self.n_init = k, n_iters, n_init
        self.rng = np.random.default_rng(seed)

    def _init_pp(self, X):
        first = int(self.rng.integers(len(X)))
        chosen = [first]
        centers = [X[first]]
        for _ in range(self.k - 1):
            d2 = np.min([((X - c) ** 2).sum(1) for c in centers], axis=0)
            total = d2.sum()
            if not np.isfinite(total) or total <= 0:
                remaining = np.setdiff1d(np.arange(len(X)), chosen)
                idx = int(self.rng.choice(remaining))
            else:
                idx = int(self.rng.choice(len(X), p=d2 / total))
            chosen.append(idx)
            centers.append(X[idx])
        return np.array(centers)

    def fit(self, X):
        """Best of n_init restarts (lowest inertia) — Lloyd's only finds local optima."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2-D array")
        if not isinstance(self.k, (int, np.integer)) or not 1 <= self.k <= len(X):
            raise ValueError("k must be an integer between 1 and the number of samples")
        if self.n_init < 1:
            raise ValueError("n_init must be at least 1")
        best = None
        for _ in range(self.n_init):
            self._fit_once(X)
            if best is None or self.inertia < best[0]:
                best = (self.inertia, self.centers.copy(), self.labels.copy())
        self.inertia, self.centers, self.labels = best
        return self

    def _fit_once(self, X):
        self.centers = self._init_pp(X)
        for _ in range(self.n_iters):
            d2 = ((X[:, None] - self.centers[None]) ** 2).sum(-1)
            self.labels = d2.argmin(1)                       # assignment step
            new = np.array([X[self.labels == j].mean(0) if (self.labels == j).any()
                            else self.centers[j] for j in range(self.k)])
            if np.allclose(new, self.centers):
                break
            self.centers = new                               # update step
        self.inertia = ((X - self.centers[self.labels]) ** 2).sum()
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.4, (100, 2)) for c in ([0, 0], [3, 3], [0, 4])])
    for k in (2, 3, 5):
        print(f"k={k} inertia={KMeans(k).fit(X).inertia:8.1f}   (elbow at true k=3)")
