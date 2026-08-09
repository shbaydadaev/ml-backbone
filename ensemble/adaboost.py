"""AdaBoost with decision stumps: reweight samples toward mistakes; final model is
a weighted vote sign(Σ α_m h_m(x)),  α = ½ ln((1−ε)/ε)."""
import numpy as np


class Stump:
    def fit(self, X, y, w):                                    # y in {-1,+1}
        best = (np.inf, None)
        for j in range(X.shape[1]):
            for t in np.unique(X[:, j]):
                for sign in (1, -1):
                    pred = sign * np.where(X[:, j] <= t, 1, -1)
                    err = w[pred != y].sum()
                    if err < best[0]:
                        best = (err, (j, t, sign))
        self.err, (self.j, self.t, self.sign) = best
        return self

    def predict(self, X):
        return self.sign * np.where(X[:, self.j] <= self.t, 1, -1)


class AdaBoost:
    def __init__(self, n_rounds=30):
        self.n_rounds = n_rounds

    def fit(self, X, y):
        y = np.where(y <= 0, -1, 1)
        w = np.full(len(y), 1 / len(y))
        self.stumps, self.alphas = [], []
        for _ in range(self.n_rounds):
            s = Stump().fit(X, y, w)
            eps = max(s.err, 1e-10)
            a = 0.5 * np.log((1 - eps) / eps)
            w *= np.exp(-a * y * s.predict(X))                 # upweight mistakes
            w /= w.sum()
            self.stumps.append(s); self.alphas.append(a)
        return self

    def predict(self, X):
        F = sum(a * s.predict(X) for a, s in zip(self.alphas, self.stumps))
        return (F >= 0).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (400, 2))
    y = ((X ** 2).sum(1) < 2).astype(int)                      # circular boundary
    m = AdaBoost(40).fit(X, y)
    print("AdaBoost (stumps) accuracy on circle data:", (m.predict(X) == y).mean())
