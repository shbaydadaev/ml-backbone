"""Voting ensembles: HARD = majority of class votes; SOFT = argmax of averaged
probabilities (usually better — uses confidence, needs calibrated members)."""
import numpy as np

from supervised.classification.knn import KNN
from supervised.classification.logistic_regression import LogisticRegression
from supervised.classification.naive_bayes import GaussianNB


class VotingClassifier:
    def __init__(self, models, voting="hard"):
        self.models, self.voting = models, voting

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X):
        if self.voting == "hard":
            votes = np.stack([m.predict(X) for m in self.models])
            return (votes.mean(0) >= 0.5).astype(int)
        probs = []
        for m in self.models:                                  # soft: average P(y=1)
            if hasattr(m, "predict_proba"):
                probs.append(m.predict_proba(X))
            else:
                probs.append(m.predict(X).astype(float))
        return (np.mean(probs, 0) >= 0.5).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1, 1.2, (200, 3)), rng.normal(1, 1.2, (200, 3))])
    y = np.r_[np.zeros(200), np.ones(200)]
    for mode in ("hard", "soft"):
        v = VotingClassifier([LogisticRegression(), GaussianNB(), KNN(9)], mode).fit(X, y)
        print(f"{mode} voting accuracy: {(v.predict(X)==y).mean():.3f}")
