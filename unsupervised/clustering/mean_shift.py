"""Mean Shift: move each point to the weighted mean of its neighborhood until it
reaches a mode of the density; points sharing a mode share a cluster. No K needed."""
import numpy as np


class MeanShift:
    def __init__(self, bandwidth=1.0, n_iters=100, tol=1e-4):
        self.h, self.n_iters, self.tol = bandwidth, n_iters, tol

    def fit(self, X):
        modes = X.copy()
        for _ in range(self.n_iters):
            d2 = ((modes[:, None] - X[None]) ** 2).sum(-1)
            w = np.exp(-d2 / (2 * self.h ** 2))              # Gaussian kernel weights
            new = (w[:, :, None] * X[None]).sum(1) / w.sum(1, keepdims=True)
            if np.abs(new - modes).max() < self.tol:
                modes = new; break
            modes = new
        # merge modes closer than h/2 into cluster centers
        centers = []
        labels = np.empty(len(X), int)
        for i, m in enumerate(modes):
            for cid, c in enumerate(centers):
                if np.linalg.norm(m - c) < self.h / 2:
                    labels[i] = cid; break
            else:
                centers.append(m); labels[i] = len(centers) - 1
        self.centers, self.labels = np.array(centers), labels
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, .4, (80, 2)), rng.normal(4, .4, (80, 2))])
    m = MeanShift(bandwidth=1.0).fit(X)
    print("modes found (K discovered automatically):", len(m.centers))
