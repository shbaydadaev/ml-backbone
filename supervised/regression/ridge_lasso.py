"""Ridge (L2, closed form) and Lasso (L1, coordinate descent) regression."""
import numpy as np


class Ridge:
    """min ||Xw - y||^2 + alpha ||w||^2  ->  w = (XᵀX + αI)⁻¹Xᵀy (bias unpenalized)."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        Xb = np.hstack([np.ones((len(X), 1)), X])
        I = np.eye(Xb.shape[1]); I[0, 0] = 0
        self.w = np.linalg.solve(Xb.T @ Xb + self.alpha * I, Xb.T @ y)
        return self

    def predict(self, X):
        return np.hstack([np.ones((len(X), 1)), X]) @ self.w


class Lasso:
    """min (1/2n)||Xw - y||^2 + alpha ||w||_1 via coordinate descent + soft-thresholding."""
    def __init__(self, alpha=0.1, n_iters=300):
        self.alpha, self.n_iters = alpha, n_iters

    @staticmethod
    def _soft(z, g):
        return np.sign(z) * np.maximum(np.abs(z) - g, 0.0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be 2-D and y must be a matching 1-D array")

        n, d = X.shape
        self.x_mean = X.mean(axis=0)
        self.y_mean = y.mean()
        Xc = X - self.x_mean
        r = y - self.y_mean
        self.w = np.zeros(d)
        col_sq = (Xc ** 2).sum(axis=0) / n
        for _ in range(self.n_iters):
            for j in range(d):
                if col_sq[j] <= 1e-15:                 # constant feature
                    self.w[j] = 0.0
                    continue
                r += Xc[:, j] * self.w[j]              # remove j's contribution
                rho = Xc[:, j] @ r / n
                self.w[j] = self._soft(rho, self.alpha) / col_sq[j]
                r -= Xc[:, j] * self.w[j]
        self.b = self.y_mean - self.x_mean @ self.w
        return self

    def predict(self, X):
        return X @ self.w + self.b


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 10))
    true_w = np.array([3, -2, 0, 0, 0, 1.5, 0, 0, 0, 0], float)   # sparse truth
    y = X @ true_w + rng.normal(0, 0.3, 300)
    print("ridge w:", np.round(Ridge(1.0).fit(X, y).w[1:], 2))
    print("lasso w:", np.round(Lasso(0.1).fit(X, y).w, 2), " <- exact zeros recovered")
