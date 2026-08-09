"""Feedforward NN (MLP) from scratch in NumPy: forward, backprop, gradient check."""
import numpy as np


class MLP:
    """Architecture: input -> ReLU hidden layers -> softmax output; cross-entropy loss."""
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / i), (i, o))       # He init
                  for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o) for o in sizes[1:]]

    def forward(self, X):
        self.h = [X]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.h[-1] @ W + b
            self.h.append(np.maximum(z, 0) if k < len(self.W) - 1 else z)
        e = np.exp(self.h[-1] - self.h[-1].max(1, keepdims=True))
        self.p = e / e.sum(1, keepdims=True)
        return self.p

    def loss(self, X, y):
        p = self.forward(X)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

    def backward(self, y):
        n = len(y)
        d = self.p.copy(); d[np.arange(n), y] -= 1; d /= n     # dL/dlogits
        gW, gb = [], []
        for k in range(len(self.W) - 1, -1, -1):
            gW.append(self.h[k].T @ d)
            gb.append(d.sum(0))
            if k > 0:
                d = (d @ self.W[k].T) * (self.h[k] > 0)        # ReLU gate
        return gW[::-1], gb[::-1]

    def step(self, gW, gb, lr):
        for W, b, gw, gbi in zip(self.W, self.b, gW, gb):
            W -= lr * gw; b -= lr * gbi


def grad_check(net, X, y, eps=1e-5):
    net.loss(X, y); gW, _ = net.backward(y)
    W = net.W[0]
    i, j = 1, 2
    W[i, j] += eps; lp = net.loss(X, y)
    W[i, j] -= 2 * eps; lm = net.loss(X, y)
    W[i, j] += eps
    return abs((lp - lm) / (2 * eps) - gW[0][i, j])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (400, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)                  # XOR: needs a hidden layer
    net = MLP([2, 16, 2])
    print(f"gradient check error: {grad_check(net, X, y):.2e} (should be ~1e-7)")
    for epoch in range(300):
        net.loss(X, y)
        net.step(*net.backward(y), lr=0.5)
    acc = (net.forward(X).argmax(1) == y).mean()
    print(f"XOR accuracy after training: {acc:.3f}")
