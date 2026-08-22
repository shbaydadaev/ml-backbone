"""DDPM on 2-D toy data (two moons) — the complete algorithm in one file. (torch)

Forward:  x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε
Train:    min E ||ε − εθ(x_t, t)||²
Sample:   x_{t-1} = 1/√α_t (x_t − (1−α_t)/√(1−ᾱ_t) εθ) + σ_t z
"""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
import math


def two_moons(n=1000, seed=0):
    from common.utils import seeded_generator
    g = seeded_generator(seed)
    t = torch.rand(n // 2, generator=g) * math.pi
    a = torch.stack([t.cos(), t.sin()], 1)
    b = torch.stack([1 - t.cos(), 0.5 - t.sin()], 1)
    return torch.cat([a, b]) + 0.05 * torch.randn(n, 2, generator=g)


class EpsNet(nn.Module if torch else object):
    def __init__(self, T=100, d=64):
        super().__init__()
        self.temb = nn.Embedding(T, d)
        self.net = nn.Sequential(nn.Linear(2 + d, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, self.temb(t)], 1))


def train_and_sample(T=100, steps=2000):
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        print("pip install torch"); return
    torch.manual_seed(0)
    X = two_moons()
    beta = torch.linspace(1e-4, 0.05, T)
    alpha = 1 - beta
    abar = torch.cumprod(alpha, 0)
    net = EpsNet(T)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for s in range(steps):                                     # training
        x0 = X[torch.randint(0, len(X), (128,))]
        t = torch.randint(0, T, (128,))
        eps = torch.randn_like(x0)
        xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps
        loss = nn.functional.mse_loss(net(xt, t), eps)         # predict the noise
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 500 == 0:
            print(f"step {s:4d} eps-MSE {loss.item():.4f}")
    with torch.no_grad():                                      # ancestral sampling
        x = torch.randn(500, 2)
        for t in reversed(range(T)):
            z = torch.randn_like(x) if t > 0 else 0
            e = net(x, torch.full((500,), t))
            x = (x - (1 - alpha[t]) / (1 - abar[t]).sqrt() * e) / alpha[t].sqrt() \
                + beta[t].sqrt() * z
    print(f"sampled mean {x.mean(0).tolist()} std {x.std(0).tolist()} "
          f"(data: mean {X.mean(0).tolist()} std {X.std(0).tolist()})")
    return x


if __name__ == "__main__":
    train_and_sample()
