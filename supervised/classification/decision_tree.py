"""CART Decision Tree classifier from scratch (Gini impurity, greedy splits)."""
import numpy as np


class Node:
    def __init__(self, feature=None, thresh=None, left=None, right=None, label=None):
        self.feature, self.thresh, self.left, self.right, self.label = \
            feature, thresh, left, right, label


def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1.0 - (p ** 2).sum()


class DecisionTree:
    def __init__(self, max_depth=6, min_samples=2):
        self.max_depth, self.min_samples = max_depth, min_samples

    def fit(self, X, y):
        self.root = self._grow(X, y, 0)
        return self

    def _best_split(self, X, y):
        best = (None, None, 0.0)  # feature, thresh, gain
        parent = gini(y)
        for j in range(X.shape[1]):
            for t in np.unique(X[:, j]):
                mask = X[:, j] <= t
                if mask.sum() == 0 or (~mask).sum() == 0:
                    continue
                g = parent - (mask.mean() * gini(y[mask]) + (~mask).mean() * gini(y[~mask]))
                if g > best[2]:
                    best = (j, t, g)
        return best

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples or gini(y) == 0:
            return Node(label=np.bincount(y.astype(int)).argmax())
        j, t, gain = self._best_split(X, y)
        if j is None or gain <= 1e-12:
            return Node(label=np.bincount(y.astype(int)).argmax())
        mask = X[:, j] <= t
        return Node(j, t, self._grow(X[mask], y[mask], depth + 1),
                    self._grow(X[~mask], y[~mask], depth + 1))

    def _one(self, x, node):
        while node.label is None:
            node = node.left if x[node.feature] <= node.thresh else node.right
        return node.label

    def predict(self, X):
        return np.array([self._one(x, self.root) for x in X])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (300, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)          # XOR-ish: linear models fail here
    m = DecisionTree(max_depth=4).fit(X, y)
    print("tree accuracy on XOR data:", (m.predict(X) == y).mean())
