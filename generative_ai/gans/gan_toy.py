"""Minimal GAN on 2-D data (mixture of 2 Gaussians). Watch the generator cover
both modes — or collapse to one if you weaken the discriminator. (torch)"""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


def real_batch(n, g):
    centers = torch.tensor([[-2., 0.], [2., 0.]])
    idx = torch.randint(0, 2, (n,), generator=g)
    return centers[idx] + 0.3 * torch.randn(n, 2, generator=g)


def train(steps=3000, zdim=8):
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        print("pip install torch"); return
    from common.utils import seeded_generator
    g = seeded_generator(0)
    torch.manual_seed(0)
    G = nn.Sequential(nn.Linear(zdim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                      nn.Linear(64, 2))
    D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64),
                      nn.LeakyReLU(0.2), nn.Linear(64, 1))
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    for s in range(steps):
        # --- discriminator step: real -> 1, fake -> 0
        x = real_batch(128, g)
        fake = G(torch.randn(128, zdim)).detach()
        lossD = bce(D(x), torch.ones(128, 1)) + bce(D(fake), torch.zeros(128, 1))
        optD.zero_grad(); lossD.backward(); optD.step()
        # --- generator step: non-saturating loss, fool D
        fake = G(torch.randn(128, zdim))
        lossG = bce(D(fake), torch.ones(128, 1))
        optG.zero_grad(); lossG.backward(); optG.step()
        if s % 1000 == 0:
            print(f"step {s:4d} D {lossD.item():.3f} G {lossG.item():.3f}")
    with torch.no_grad():
        samples = G(torch.randn(1000, zdim))
    left = (samples[:, 0] < 0).float().mean().item()
    print(f"mode coverage: {left:.2f} of samples on left mode (0.5 = both modes, "
          f"~0 or ~1 = mode collapse)")
    return samples, left


if __name__ == "__main__":
    train()
