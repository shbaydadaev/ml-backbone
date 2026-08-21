"""Shared fixtures for the ML-Backbone test suite.

Datasets used (all small & fast, no downloads):
- digits  : sklearn's 8x8 handwritten digits ("mini-MNIST"), 1797 samples
- sine    : synthetic noisy sine time series for sequence models
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
from sklearn.datasets import load_digits


@pytest.fixture(scope="session", autouse=True)
def gpu_session():
    """Run the ENTIRE suite on the GPU when one is present.

    torch.set_default_device('cuda') routes every tensor/module created in any
    test or module to the GPU. Without CUDA (CI, laptops) the same suite runs
    on CPU unchanged. Force CPU explicitly with:  ML_BACKBONE_CPU=1 pytest
    """
    try:
        from common.utils import use_gpu
        yield use_gpu()
    except ImportError:                       # torch not installed: numpy-only run
        yield "cpu"


@pytest.fixture(scope="session")
def digits():
    """Full mini-MNIST: X in [0,1], y in {0..9}."""
    d = load_digits()
    return d.data / 16.0, d.target


@pytest.fixture(scope="session")
def digits_binary(digits):
    """Binary mini-MNIST (0 vs 1), train/test split."""
    X, y = digits
    m = (y == 0) | (y == 1)
    X, y = X[m], y[m]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], y[tr], X[te], y[te]


@pytest.fixture(scope="session")
def digits_multiclass(digits):
    """First 4 classes of mini-MNIST, train/test split."""
    X, y = digits
    m = y < 4
    X, y = X[m], y[m]
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], y[tr], X[te], y[te]


@pytest.fixture(scope="session")
def sine_series():
    """Noisy sine wave: sliding windows -> predict next value (regression)
    and 'is the next value positive' (classification)."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 20 * np.pi, 2000)
    s = np.sin(t) + 0.1 * rng.normal(size=t.size)
    W = 24
    Xw = np.stack([s[i:i + W] for i in range(len(s) - W - 1)])
    y_next = s[W + 1:]
    y_cls = (y_next > 0).astype(int)
    return Xw, y_next, y_cls


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
