"""Linear Regression from scratch: normal equation and batch gradient descent."""
import numpy as np


class LinearRegression:
    def __init__(self, method="normal", lr=0.05, n_iters=2000):
        self.method, self.lr, self.n_iters = method, lr, n_iters
        self.w = None  # includes bias as w[0]

    @staticmethod
    def _add_bias(X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        Xb = self._add_bias(X)
        if self.method == "normal":                      # w = (XᵀX)⁻¹Xᵀy
            self.w = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y
        else:                                            # gradient descent on MSE
            n, d = Xb.shape
            self.w = np.zeros(d)
            for _ in range(self.n_iters):
                grad = (2 / n) * Xb.T @ (Xb @ self.w - y)
                self.w -= self.lr * grad
        return self

    def predict(self, X):
        return self._add_bias(X) @ self.w

    def score(self, X, y):  # R^2
        res = y - self.predict(X)
        return 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, (200, 2))
    y = 4 + 2 * X[:, 0] - 3 * X[:, 1] + rng.normal(0, 0.5, 200)
    for m in ("normal", "gd"):
        model = LinearRegression(method=m).fit(X, y)
        print(f"{m:6s} w={np.round(model.w, 3)}  R^2={model.score(X, y):.4f}")
