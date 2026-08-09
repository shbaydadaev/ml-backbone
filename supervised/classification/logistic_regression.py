"""Binary Logistic Regression from scratch (cross-entropy + gradient descent)."""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=2000, l2=0.0):
        self.lr, self.n_iters, self.l2 = lr, n_iters, l2

    def fit(self, X, y):
        Xb = np.hstack([np.ones((len(X), 1)), X])
        n, d = Xb.shape
        self.w = np.zeros(d)
        for _ in range(self.n_iters):
            p = sigmoid(Xb @ self.w)
            grad = Xb.T @ (p - y) / n + self.l2 * np.r_[0, self.w[1:]]
            self.w -= self.lr * grad
        return self

    def predict_proba(self, X):
        return sigmoid(np.hstack([np.ones((len(X), 1)), X]) @ self.w)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1.5, 1, (150, 2)), rng.normal(1.5, 1, (150, 2))])
    y = np.r_[np.zeros(150), np.ones(150)]
    m = LogisticRegression().fit(X, y)
    print("accuracy:", (m.predict(X) == y).mean(), " w:", np.round(m.w, 2))
