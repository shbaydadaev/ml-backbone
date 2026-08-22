"""Gradient Boosting for regression from scratch: each shallow tree fits the
negative gradient of the loss (= residuals for squared error).
F_m(x) = F_{m-1}(x) + ν · tree_m(x). XGBoost/LightGBM/CatBoost industrialize this."""
import numpy as np

from supervised.classification.decision_tree import Node


class RegressionTree:
    """CART for regression: split minimizing variance; leaves predict the mean."""
    def __init__(self, max_depth=3, min_samples=5):
        self.max_depth, self.min_samples = max_depth, min_samples

    def fit(self, X, y):
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples:
            return Node(label=y.mean())
        best = (None, None, np.inf)
        for j in range(X.shape[1]):
            for t in np.unique(X[:, j])[::max(1, len(y) // 20)]:   # subsample thresholds
                m = X[:, j] <= t
                if m.sum() < 2 or (~m).sum() < 2:
                    continue
                sse = ((y[m] - y[m].mean()) ** 2).sum() + ((y[~m] - y[~m].mean()) ** 2).sum()
                if sse < best[2]:
                    best = (j, t, sse)
        if best[0] is None:
            return Node(label=y.mean())
        j, t, _ = best
        m = X[:, j] <= t
        return Node(j, t, self._grow(X[m], y[m], depth + 1), self._grow(X[~m], y[~m], depth + 1))

    def predict(self, X):
        out = np.empty(len(X))
        for i, x in enumerate(X):
            node = self.root
            while node.label is None:
                node = node.left if x[node.feature] <= node.thresh else node.right
            out[i] = node.label
        return out


class GradientBoosting:
    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        self.n, self.lr, self.max_depth = n_estimators, lr, max_depth

    def fit(self, X, y):
        self.f0 = y.mean()
        pred = np.full(len(y), self.f0)
        self.trees = []
        for _ in range(self.n):
            resid = y - pred                                   # −∂(½(y−F)²)/∂F
            t = RegressionTree(self.max_depth).fit(X, resid)
            pred += self.lr * t.predict(X)                     # shrunken step
            self.trees.append(t)
        return self

    def predict(self, X):
        return self.f0 + self.lr * sum(t.predict(X) for t in self.trees)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, (400, 1))
    y = np.sin(X[:, 0]) * 3 + rng.normal(0, 0.2, 400)
    m = GradientBoosting(100, 0.1, 3).fit(X, y)
    print(f"GBM train MSE on sin curve: {np.mean((m.predict(X)-y)**2):.4f}")
