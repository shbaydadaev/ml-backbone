"""Residual block — the idea behind ResNet: learn F(x) and output F(x) + x.
Gradients flow through the identity path, enabling very deep nets.
EfficientNet note: keeps residuals but scales depth/width/resolution jointly
(compound scaling) with mobile inverted-bottleneck (MBConv) blocks."""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class ResidualBlock(nn.Module if torch else object):
    def __init__(self, ch):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.f(x) + x)          # the skip connection


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    from common.utils import use_gpu; use_gpu()
    x = torch.randn(2, 8, 16, 16)
    deep = nn.Sequential(*[ResidualBlock(8) for _ in range(20)])   # 40 conv layers, no vanishing
    y = deep(x); y.mean().backward()
    g = deep[0].f[0].weight.grad.abs().mean()
    print(f"output {tuple(y.shape)}; grad magnitude at layer 1 after 20 blocks: {g:.2e} (healthy)")
