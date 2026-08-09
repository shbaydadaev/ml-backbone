"""PCA: project onto top eigenvectors of the covariance matrix (directions of max variance)."""
import numpy as np


class PCA:
    def __init__(self, n_components=2):
        self.k = n_components

    def fit(self, X):
        self.mean = X.mean(0)
        Xc = X - self.mean
        cov = Xc.T @ Xc / (len(X) - 1)
        vals, vecs = np.linalg.eigh(cov)                       # ascending
        order = np.argsort(vals)[::-1]
        self.components = vecs[:, order[:self.k]]              # (d, k)
        self.explained_ratio = vals[order][:self.k] / vals.sum()
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components

    def inverse_transform(self, Z):
        return Z @ self.components.T + self.mean


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 2))                              # 2 latent dims
    A = rng.normal(size=(2, 10))
    X = z @ A + rng.normal(0, 0.05, (500, 10))                 # embedded in 10-D
    p = PCA(2).fit(X)
    print("explained variance ratio:", np.round(p.explained_ratio, 3), "(≈ all variance in 2 PCs)")
