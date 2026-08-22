"""Minimal CNN classifier (torch): Conv -> ReLU -> Pool ×2 -> FC.
Trains on synthetic 16x16 images: class 0 = vertical bar, class 1 = horizontal bar."""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class SimpleCNN(nn.Module if torch else object):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16->8
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8->4
            nn.Flatten(), nn.Linear(16 * 4 * 4, 2))

    def forward(self, x):
        return self.net(x)


def make_data(n=256, seed=0):
    from common.utils import seeded_generator
    g = seeded_generator(seed)
    X = torch.zeros(n, 1, 16, 16)
    y = torch.randint(0, 2, (n,), generator=g)
    idx = torch.randint(3, 13, (n,), generator=g)
    for i in range(n):
        if y[i] == 0: X[i, 0, :, idx[i]] = 1.0                 # vertical
        else:         X[i, 0, idx[i], :] = 1.0                 # horizontal
    return X + 0.1 * torch.randn(X.shape, generator=g), y


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    torch.manual_seed(0)
    from common.utils import use_gpu; use_gpu()
    X, y = make_data()
    model, opt = SimpleCNN(), None
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        loss = nn.functional.cross_entropy(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print("train accuracy:", (model(X).argmax(1) == y).float().mean().item())
