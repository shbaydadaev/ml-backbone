"""k-Nearest Neighbors classifier: no training, vote of the k closest points."""
import numpy as np


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, Xq):
        # pairwise squared distances (n_query, n_train) — vectorized
        d2 = ((Xq[:, None, :] - self.X[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d2, self.k, axis=1)[:, :self.k]
        votes = self.y[idx]
        return np.array([np.bincount(v.astype(int)).argmax() for v in votes])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1, 1, (100, 2)), rng.normal(1, 1, (100, 2))])
    y = np.r_[np.zeros(100), np.ones(100)]
    for k in (1, 5, 25):
        acc = (KNN(k).fit(X, y).predict(X) == y).mean()
        print(f"k={k:2d} train acc={acc:.3f}  (k=1 memorizes; big k oversmooths)")
