"""Bagging + Random Forest built on our from-scratch DecisionTree.
RF = bagging + random feature subset per tree (decorrelates the ensemble)."""
import numpy as np

from supervised.classification.decision_tree import DecisionTree


class RandomForest:
    def __init__(self, n_trees=25, max_depth=6, max_features=None, seed=0):
        self.n_trees, self.max_depth = n_trees, max_depth
        self.max_features, self.rng = max_features, np.random.default_rng(seed)

    def fit(self, X, y):
        n, d = X.shape
        self.max_features = self.max_features or max(1, int(np.sqrt(d)))
        self.trees, self.feats = [], []
        for _ in range(self.n_trees):
            idx = self.rng.integers(0, n, n)                   # bootstrap sample
            cols = self.rng.choice(d, self.max_features, replace=False)
            t = DecisionTree(max_depth=self.max_depth).fit(X[idx][:, cols], y[idx])
            self.trees.append(t); self.feats.append(cols)
        return self

    def predict(self, X):
        votes = np.stack([t.predict(X[:, c]) for t, c in zip(self.trees, self.feats)])
        return (votes.mean(0) >= 0.5).astype(int)              # majority vote


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    def make(n):
        X = rng.uniform(-2, 2, (n, 6))
        y = ((X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * X[:, 3]) > 0).astype(int)
        return X, y
    X, y = make(400)
    noise = rng.random(len(y)) < 0.15                          # label noise -> variance
    y = np.where(noise, 1 - y, y)
    Xte, yte = make(600)
    single = DecisionTree(max_depth=10).fit(X, y)              # deep tree overfits noise
    forest = RandomForest(40, max_depth=10, max_features=4).fit(X, y)
    print(f"single tree test acc: {(single.predict(Xte)==yte).mean():.3f}")
    print(f"random forest test acc: {(forest.predict(Xte)==yte).mean():.3f} (variance averaged away)")
