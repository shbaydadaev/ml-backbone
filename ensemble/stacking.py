"""Stacking: base models' OUT-OF-FOLD predictions become features for a meta-model.
Out-of-fold is essential — otherwise the meta-learner learns from leaked fits."""
import numpy as np

from supervised.classification.decision_tree import DecisionTree
from supervised.classification.knn import KNN
from supervised.classification.logistic_regression import LogisticRegression


def kfold_indices(n, k, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return np.array_split(idx, k)


class Stacking:
    def __init__(self, base_factories, meta_factory, folds=5):
        self.base_factories, self.meta_factory, self.folds = base_factories, meta_factory, folds

    def fit(self, X, y):
        n = len(y)
        Z = np.zeros((n, len(self.base_factories)))            # meta-features
        folds = kfold_indices(n, self.folds)
        for f, val in enumerate(folds):
            tr = np.concatenate([folds[g] for g in range(self.folds) if g != f])
            for j, make in enumerate(self.base_factories):
                Z[val, j] = make().fit(X[tr], y[tr]).predict(X[val])
        self.meta = self.meta_factory().fit(Z, y)
        self.bases = [make().fit(X, y) for make in self.base_factories]   # refit on all data
        return self

    def predict(self, X):
        Z = np.column_stack([b.predict(X) for b in self.bases])
        return self.meta.predict(Z)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (600, 4))
    y = ((X[:, 0] * X[:, 1] > 0) ^ (X[:, 2] > 0.5)).astype(int)
    Xte, yte = X[400:], y[400:]; X, y = X[:400], y[:400]
    s = Stacking([lambda: LogisticRegression(), lambda: KNN(7),
                  lambda: DecisionTree(max_depth=5)], lambda: LogisticRegression()).fit(X, y)
    print("stacking test accuracy:", (s.predict(Xte) == yte).mean())
