"""Co-Training: two classifiers on two feature views label data for each other."""
import numpy as np

from supervised.classification.logistic_regression import LogisticRegression


def co_train(X1l, X2l, yl, X1u, X2u, per_round=20, rounds=8):
    y1, y2 = yl.copy(), yl.copy()
    A1, A2 = X1l.copy(), X2l.copy()
    for _ in range(rounds):
        m1 = LogisticRegression().fit(A1, y1)
        m2 = LogisticRegression().fit(A2, y2)
        if len(X1u) == 0:
            break
        p1, p2 = m1.predict_proba(X1u), m2.predict_proba(X2u)
        # each model donates its most confident points to the OTHER model
        top1 = np.argsort(np.maximum(p1, 1 - p1))[-per_round:]
        top2 = np.argsort(np.maximum(p2, 1 - p2))[-per_round:]
        A2 = np.vstack([A2, X2u[top1]]); y2 = np.r_[y2, (p1[top1] >= .5).astype(int)]
        A1 = np.vstack([A1, X1u[top2]]); y1 = np.r_[y1, (p2[top2] >= .5).astype(int)]
        keep = np.setdiff1d(np.arange(len(X1u)), np.union1d(top1, top2))
        X1u, X2u = X1u[keep], X2u[keep]
    return m1, m2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(400), np.ones(400)].astype(int)
    X1 = rng.normal(y[:, None] * 2 - 1, 1.0, (800, 2))         # view 1
    X2 = rng.normal(y[:, None] * 2 - 1, 1.2, (800, 2))         # view 2 (independent noise)
    idx = rng.permutation(800); lab, unlab, test = idx[:8], idx[8:600], idx[600:]
    m1, m2 = co_train(X1[lab], X2[lab], y[lab], X1[unlab], X2[unlab])
    pred = ((m1.predict_proba(X1[test]) + m2.predict_proba(X2[test])) / 2 >= .5).astype(int)
    print("co-training test accuracy from 8 labels:", (pred == y[test]).mean())
