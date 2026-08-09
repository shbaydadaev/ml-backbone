"""Gaussian Naive Bayes: P(y|x) ∝ P(y) Π P(x_j|y), features conditionally independent."""
import numpy as np


class GaussianNB:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.prior, self.mu, self.var = {}, {}, {}
        for c in self.classes:
            Xc = X[y == c]
            self.prior[c] = len(Xc) / len(X)
            self.mu[c], self.var[c] = Xc.mean(0), Xc.var(0) + 1e-9
        return self

    def _log_likelihood(self, X, c):
        return (-0.5 * np.log(2 * np.pi * self.var[c])
                - (X - self.mu[c]) ** 2 / (2 * self.var[c])).sum(1)

    def predict(self, X):
        scores = np.column_stack(
            [np.log(self.prior[c]) + self._log_likelihood(X, c) for c in self.classes])
        return self.classes[np.argmax(scores, axis=1)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (100, 3)), rng.normal(2, 1.5, (100, 3))])
    y = np.r_[np.zeros(100), np.ones(100)]
    print("accuracy:", (GaussianNB().fit(X, y).predict(X) == y).mean())
