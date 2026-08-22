"""Supervised branch on mini-MNIST (digits) + sine time series."""
import numpy as np
import pytest
from conftest import accuracy

from supervised.classification.decision_tree import DecisionTree
from supervised.classification.knn import KNN
from supervised.classification.logistic_regression import LogisticRegression
from supervised.classification.naive_bayes import GaussianNB
from supervised.classification.svm import LinearSVM
from supervised.regression.linear_regression import LinearRegression
from supervised.regression.polynomial_regression import PolynomialRegression
from supervised.regression.ridge_lasso import Lasso, Ridge


def test_linear_regression_on_sine_windows(sine_series):
    Xw, y_next, _ = sine_series                      # autoregressive linear model
    cut = 1500
    m = LinearRegression().fit(Xw[:cut], y_next[:cut])
    assert m.score(Xw[cut:], y_next[cut:]) > 0.9     # sine is ~linear in its lags

def test_normal_eq_matches_gradient_descent():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3)); y = X @ [1.0, -2.0, 0.5] + 3
    w1 = LinearRegression("normal").fit(X, y).w
    w2 = LinearRegression("gd", lr=0.1, n_iters=4000).fit(X, y).w
    assert np.allclose(w1, w2, atol=1e-2)

def test_polynomial_beats_linear_on_sine():
    t = np.linspace(-np.pi, np.pi, 200); y = np.sin(t)
    lin = PolynomialRegression(degree=1).fit(t, y).predict(t)
    cub = PolynomialRegression(degree=5).fit(t, y).predict(t)
    assert np.mean((cub - y) ** 2) < 0.1 * np.mean((lin - y) ** 2)

def test_ridge_shrinks_and_lasso_zeroes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 10)); y = X[:, 0] * 2 + rng.normal(0, .1, 120)
    r = Ridge(alpha=50.0).fit(X, y); l = Lasso(alpha=0.2).fit(X, y) if hasattr(Lasso, "fit") else None
    assert np.abs(r.w[1:]).sum() < np.abs(Ridge(alpha=0.0).fit(X, y).w[1:]).sum()
    if l is not None:
        assert (np.abs(np.asarray(l.w).ravel()[2:]) < 1e-3).sum() >= 5  # sparsity


def test_lasso_handles_non_centered_features_and_constant_columns():
    rng = np.random.default_rng(4)
    x = 10 + rng.normal(size=250)
    X = np.column_stack([x, np.ones_like(x)])
    y = 5 + 3 * x
    model = Lasso(alpha=1e-6, n_iters=1_000).fit(X, y)
    assert np.mean((model.predict(X) - y) ** 2) < 1e-8
    assert abs(model.w[1]) < 1e-12

def test_logistic_on_digits(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    m = LogisticRegression(n_iters=800).fit(Xtr, ytr)
    assert accuracy(yte, m.predict(Xte)) > 0.95

def test_naive_bayes_on_digits(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    m = GaussianNB().fit(Xtr + 1e-3, ytr)
    assert accuracy(yte, m.predict(Xte + 1e-3)) > 0.9

def test_knn_on_digits(digits_multiclass):
    Xtr, ytr, Xte, yte = digits_multiclass
    m = KNN(k=3).fit(Xtr, ytr)
    assert accuracy(yte, m.predict(Xte)) > 0.95


def test_knn_accepts_k_equal_to_sample_count_and_string_labels():
    X = np.array([[0.0], [1.0]])
    model = KNN(k=2).fit(X, np.array(["left", "right"]))
    assert model.predict(np.array([[0.2]])).shape == (1,)


def test_knn_rejects_invalid_k():
    X = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError):
        KNN(k=0).fit(X, np.array([0, 1]))

def test_decision_tree_on_digits(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    m = DecisionTree(max_depth=6).fit(Xtr, ytr)
    assert accuracy(yte, m.predict(Xte)) > 0.9

def test_svm_on_digits(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    m = LinearSVM(n_iters=1500).fit(Xtr, ytr)
    assert accuracy(yte, m.predict(Xte)) > 0.95
