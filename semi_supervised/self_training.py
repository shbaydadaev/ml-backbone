"""Self-Training: iteratively pseudo-label the most confident unlabeled points."""
import numpy as np

from supervised.classification.logistic_regression import LogisticRegression


def self_train(Xl, yl, Xu, threshold=0.9, rounds=10):
    Xl, yl = Xl.copy(), yl.copy()
    for _ in range(rounds):
        model = LogisticRegression(n_iters=1000).fit(Xl, yl)
        if len(Xu) == 0:
            break
        p = model.predict_proba(Xu)
        conf = np.maximum(p, 1 - p)
        take = conf >= threshold                      # only very confident pseudo-labels
        if not take.any():
            break
        Xl = np.vstack([Xl, Xu[take]])
        yl = np.r_[yl, (p[take] >= 0.5).astype(int)]
        Xu = Xu[~take]
    return model


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1.0, 1, (500, 4)), rng.normal(1.0, 1, (500, 4))])
    y = np.r_[np.zeros(500), np.ones(500)]
    idx = rng.permutation(1000)
    lab, unlab, test = idx[:6], idx[6:800], idx[800:]
    base = LogisticRegression().fit(X[lab], y[lab])
    st = self_train(X[lab], y[lab], X[unlab])
    print(f" 6 labels only : {(base.predict(X[test]) == y[test]).mean():.3f}")
    print(f"+790 unlabeled : {(st.predict(X[test]) == y[test]).mean():.3f}  (self-training gain)")
