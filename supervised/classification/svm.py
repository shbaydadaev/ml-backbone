"""Linear SVM via sub-gradient descent on the hinge loss (primal, Pegasos-style).

min (λ/2)||w||² + (1/n) Σ max(0, 1 − yᵢ(w·xᵢ + b)),  y ∈ {−1, +1}
Kernels: replace dot products with k(x, x') and solve the dual (see README).
"""
import numpy as np


class LinearSVM:
    def __init__(self, lam=0.01, n_iters=3000, lr=0.05):
        self.lam, self.n_iters, self.lr = lam, n_iters, lr

    def fit(self, X, y):
        y = np.where(y <= 0, -1, 1)
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.n_iters):
            margins = y * (X @ self.w + self.b)
            viol = margins < 1                                    # support-violating points
            gw = self.lam * self.w - (y[viol, None] * X[viol]).sum(0) / n
            gb = -y[viol].sum() / n
            self.w -= self.lr * gw
            self.b -= self.lr * gb
        return self

    def decision(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision(X) >= 0).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (120, 2)), rng.normal(2, 1, (120, 2))])
    y = np.r_[np.zeros(120), np.ones(120)]
    m = LinearSVM().fit(X, y)
    sv = np.abs(m.decision(X)) < 1
    print(f"accuracy={(m.predict(X)==y).mean():.3f}  #margin-violating(support-ish)={sv.sum()}")
