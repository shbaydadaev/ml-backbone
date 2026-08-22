"""BYOL (Bootstrap Your Own Latent), minimal: online net predicts the EMA target
net's projection of a second view. No negative pairs; collapse is avoided by the
predictor + stop-gradient + slow-moving target. (torch)"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 64), nn.ReLU(), nn.Linear(64, o))


def demo(steps=300, n=128, d=32, ema=0.99):
    from common.utils import use_gpu; use_gpu()
    torch.manual_seed(0)
    online, target = mlp(d, 16), mlp(d, 16)
    target.load_state_dict(online.state_dict())
    for p in target.parameters():
        p.requires_grad = False
    predictor = mlp(16, 16)
    opt = torch.optim.Adam(list(online.parameters()) + list(predictor.parameters()), lr=1e-3)
    base = torch.randn(n, d)
    for t in range(steps):
        v1, v2 = (base + 0.3 * torch.randn_like(base) for _ in range(2))
        p1 = F.normalize(predictor(online(v1)), dim=1)
        with torch.no_grad():                             # stop-gradient on target branch
            z2 = F.normalize(target(v2), dim=1)
        loss = 2 - 2 * (p1 * z2).sum(1).mean()            # = MSE on unit sphere
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():                             # EMA target update
            for po, pt in zip(online.parameters(), target.parameters()):
                pt.mul_(ema).add_(po, alpha=1 - ema)
        if t % 100 == 0:
            std = F.normalize(online(base), dim=1).std(0).mean()
            print(f"step {t:3d} loss {loss.item():.3f}  embed-std {std:.3f} (>0 ⇒ no collapse)")


if __name__ == "__main__":
    demo() if torch else print("pip install torch")
