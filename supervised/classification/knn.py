"""k-Nearest Neighbors classifier: no training, vote of the k closest points."""
import numpy as np


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)
        if self.X.ndim != 2 or self.y.ndim != 1 or len(self.X) != len(self.y):
            raise ValueError("X must be 2-D and y must be a matching 1-D array")
        if not isinstance(self.k, (int, np.integer)) or not 1 <= self.k <= len(self.X):
            raise ValueError("k must be an integer between 1 and the number of samples")
        return self

    def predict(self, Xq):
        # pairwise squared distances (n_query, n_train) — vectorized
        d2 = ((Xq[:, None, :] - self.X[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d2, self.k - 1, axis=1)[:, :self.k]
        votes = self.y[idx]
        winners = []
        for vote in votes:
            labels, counts = np.unique(vote, return_counts=True)
            winners.append(labels[counts.argmax()])
        return np.asarray(winners)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1, 1, (100, 2)), rng.normal(1, 1, (100, 2))])
    y = np.r_[np.zeros(100), np.ones(100)]
    for k in (1, 5, 25):
        acc = (KNN(k).fit(X, y).predict(X) == y).mean()
        print(f"k={k:2d} train acc={acc:.3f}  (k=1 memorizes; big k oversmooths)")
