"""SimCLR core: NT-Xent (normalized temperature-scaled cross-entropy) contrastive loss.
Demo on toy vectors: 'augmentation' = additive noise; encoder = small MLP. (torch)"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


def nt_xent(z1, z2, tau=0.5):
    """z1, z2: (N, d) embeddings of two views. Positives: (i, i+N). Others: negatives."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)          # 2N x d on unit sphere
    sim = z @ z.T / tau
    N2 = z.shape[0]
    sim.fill_diagonal_(-1e9)                             # exclude self-similarity
    targets = torch.arange(N2, device=z.device).roll(N2 // 2)   # i <-> i+N are positives
    return F.cross_entropy(sim, targets)


def demo(steps=300, n=128, d=32):
    from common.utils import use_gpu; use_gpu()
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    base = torch.randn(n, d)                             # "dataset"
    for t in range(steps):
        v1 = base + 0.3 * torch.randn_like(base)         # two augmented views
        v2 = base + 0.3 * torch.randn_like(base)
        loss = nt_xent(enc(v1), enc(v2))
        opt.zero_grad(); loss.backward(); opt.step()
        if t % 100 == 0:
            print(f"step {t:3d} NT-Xent loss {loss.item():.3f}")
    with torch.no_grad():
        z1 = F.normalize(enc(base + 0.3 * torch.randn_like(base)), dim=1)
        z2 = F.normalize(enc(base + 0.3 * torch.randn_like(base)), dim=1)
        pos = (z1 * z2).sum(1).mean()
        neg = (z1 @ z2.T).fill_diagonal_(0).mean()
        print(f"avg cosine  positives={pos:.3f}  negatives={neg:.3f}  (gap = learned invariance)")


if __name__ == "__main__":
    demo() if torch else print("pip install torch")
