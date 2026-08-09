"""Markov Random Field: undirected model P(x) ∝ exp(Σ J x_i x_j + Σ h x_i).
Demo: Ising-model image denoising with Gibbs sampling — each pixel is smoothed
toward its neighbors (pairwise potential) while staying near the noisy input."""
import numpy as np


def denoise(noisy, J=1.2, h_strength=1.5, sweeps=8, seed=0):
    """noisy: array of ±1. Returns MAP-ish estimate via Gibbs sampling."""
    rng = np.random.default_rng(seed)
    x = noisy.copy()
    H, W = x.shape
    for _ in range(sweeps):
        for i in range(H):
            for j in range(W):
                nb = sum(x[a, b] for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
                         if 0 <= a < H and 0 <= b < W)
                # local field: neighbor agreement + data term from the noisy observation
                field = J * nb + h_strength * noisy[i, j]
                p = 1 / (1 + np.exp(-2 * field))               # P(x_ij = +1 | rest)
                x[i, j] = 1 if rng.random() < p else -1
    return x


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    clean = -np.ones((24, 24)); clean[6:18, 6:18] = 1          # a square
    flip = rng.random(clean.shape) < 0.15                      # 15% salt & pepper
    noisy = np.where(flip, -clean, clean)
    restored = denoise(noisy)
    err = lambda a: (a != clean).mean()
    print(f"pixel error  noisy={err(noisy):.3f}  after MRF denoising={err(restored):.3f}")
