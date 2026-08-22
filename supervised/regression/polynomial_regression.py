"""Polynomial Regression = linear regression on polynomial feature expansion."""
import numpy as np

from supervised.regression.linear_regression import LinearRegression


def poly_features(X, degree):
    """1-D input -> [x, x^2, ..., x^degree]."""
    X = X.reshape(-1, 1)
    return np.hstack([X ** d for d in range(1, degree + 1)])


class PolynomialRegression:
    def __init__(self, degree=3):
        self.degree = degree
        self.lin = LinearRegression(method="normal")

    def fit(self, x, y):
        self.lin.fit(poly_features(x, self.degree), y)
        return self

    def predict(self, x):
        return self.lin.predict(poly_features(x, self.degree))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x = rng.uniform(-3, 3, 120)
    y = np.sin(x) + rng.normal(0, 0.15, x.size)      # nonlinear target
    for deg in (1, 3, 9):
        m = PolynomialRegression(deg).fit(x, y)
        mse = np.mean((m.predict(x) - y) ** 2)
        print(f"degree={deg}  train MSE={mse:.4f}   (watch overfitting grow)")
