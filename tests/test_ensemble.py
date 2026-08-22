"""Ensemble branch on binary mini-MNIST."""
import numpy as np
from conftest import accuracy

from ensemble.adaboost import AdaBoost
from ensemble.bagging_random_forest import RandomForest
from ensemble.gradient_boosting import GradientBoosting
from ensemble.stacking import Stacking
from ensemble.voting import VotingClassifier
from supervised.classification.decision_tree import DecisionTree
from supervised.classification.knn import KNN
from supervised.classification.logistic_regression import LogisticRegression


def test_random_forest(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    m = RandomForest(n_trees=15, max_depth=5).fit(Xtr, ytr)
    assert accuracy(yte, m.predict(Xte)) > 0.95

def test_adaboost(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    m = AdaBoost(n_rounds=25).fit(Xtr, ytr)
    assert accuracy(yte, m.predict(Xte)) > 0.9

def test_gradient_boosting_regression(sine_series):
    Xw, y_next, _ = sine_series
    m = GradientBoosting(n_estimators=40, lr=0.2, max_depth=3).fit(Xw[:800], y_next[:800])
    mse = np.mean((m.predict(Xw[800:1000]) - y_next[800:1000]) ** 2)
    assert mse < 0.15

def test_stacking_and_voting(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    bases = [lambda: LogisticRegression(n_iters=400), lambda: KNN(k=3),
             lambda: DecisionTree(max_depth=5)]
    st = Stacking(bases, lambda: LogisticRegression(n_iters=400), folds=3).fit(Xtr, ytr)
    assert accuracy(yte, st.predict(Xte)) > 0.95
    vt = VotingClassifier([f() for f in bases]).fit(Xtr, ytr)
    assert accuracy(yte, vt.predict(Xte)) > 0.95
