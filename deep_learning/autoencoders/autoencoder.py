"""Vanilla Autoencoder (torch): encoder compresses to a bottleneck, decoder
reconstructs. Uses: compression, denoising, anomaly detection (high recon error)."""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class Autoencoder(nn.Module if torch else object):
    def __init__(self, d_in=20, d_z=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(), nn.Linear(32, d_z))
        self.dec = nn.Sequential(nn.Linear(d_z, 32), nn.ReLU(), nn.Linear(32, d_in))

    def forward(self, x):
        return self.dec(self.enc(x))


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    torch.manual_seed(0)
    from common.utils import use_gpu; use_gpu()
    z = torch.randn(600, 2)                                    # true 2-D latent
    A = torch.randn(2, 20)
    X = z @ A + 0.05 * torch.randn(600, 20)
    ae = Autoencoder()
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for _ in range(500):
        loss = nn.functional.mse_loss(ae(X), X)
        opt.zero_grad(); loss.backward(); opt.step()
    normal_err = nn.functional.mse_loss(ae(X), X).item()
    anomaly = torch.randn(50, 20) * 3                          # off-manifold points
    anom_err = nn.functional.mse_loss(ae(anomaly), anomaly).item()
    print(f"recon MSE normal={normal_err:.3f}  anomaly={anom_err:.3f} -> threshold = detector")
