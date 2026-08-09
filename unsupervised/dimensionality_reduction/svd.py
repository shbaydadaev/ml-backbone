"""Truncated SVD: X ≈ U_k S_k V_kᵀ — best rank-k approximation (Eckart–Young).
PCA = SVD of the centered matrix; also the engine behind LSA and classic recsys."""
import numpy as np


class TruncatedSVD:
    def __init__(self, k=2):
        self.k = k

    def fit_transform(self, X):
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        self.S, self.Vt = S[:self.k], Vt[:self.k]
        return U[:, :self.k] * self.S                          # row embeddings

    def reconstruct(self, Z):
        return Z @ self.Vt


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ratings = rng.integers(1, 6, (20, 15)).astype(float)       # users x items
    svd = TruncatedSVD(3)
    Z = svd.fit_transform(ratings)
    err = np.abs(svd.reconstruct(Z) - ratings).mean()
    print(f"rank-3 reconstruction MAE={err:.2f}; singular values={np.round(svd.S,1)}")
