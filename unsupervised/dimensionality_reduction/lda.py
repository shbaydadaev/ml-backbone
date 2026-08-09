"""Fisher's Linear Discriminant Analysis: supervised projection maximizing
between-class over within-class scatter: argmax wᵀS_b w / wᵀS_w w.
At most C−1 useful components for C classes."""
import numpy as np


class LDA:
    def __init__(self, n_components=1):
        self.k = n_components

    def fit(self, X, y):
        d = X.shape[1]
        mean_all = X.mean(0)
        Sw, Sb = np.zeros((d, d)), np.zeros((d, d))
        for c in np.unique(y):
            Xc = X[y == c]
            mc = Xc.mean(0)
            Sw += (Xc - mc).T @ (Xc - mc)
            diff = (mc - mean_all)[:, None]
            Sb += len(Xc) * diff @ diff.T
        vals, vecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
        order = np.argsort(vals.real)[::-1]
        self.components = vecs.real[:, order[:self.k]]
        return self

    def transform(self, X):
        return X @ self.components


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 0, 0], 1, (100, 3)), rng.normal([2, 2, 0], 1, (100, 3))])
    y = np.r_[np.zeros(100), np.ones(100)]
    Z = LDA(1).fit(X, y).transform(X)
    gap = abs(Z[y == 0].mean() - Z[y == 1].mean()) / Z.std()
    print(f"class separation on the 1-D LDA axis: {gap:.2f} std devs")
