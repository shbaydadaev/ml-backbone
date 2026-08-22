"""Variational Autoencoder: encoder outputs μ, log σ²; sample z = μ + σ·ε
(reparameterization trick keeps it differentiable); loss = recon + KL(q(z|x)‖N(0,I)).
The KL term organizes the latent space so you can SAMPLE new data from the prior."""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class VAE(nn.Module if torch else object):
    def __init__(self, d_in=20, d_z=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU())
        self.mu, self.logvar = nn.Linear(32, d_z), nn.Linear(32, d_z)
        self.dec = nn.Sequential(nn.Linear(d_z, 32), nn.ReLU(), nn.Linear(32, d_in))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)   # reparameterization
        return self.dec(z), mu, logvar


def loss_fn(x, xr, mu, logvar, beta=1.0):
    recon = nn.functional.mse_loss(xr, x, reduction="sum") / len(x)
    kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1).mean()
    return recon + beta * kl


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    torch.manual_seed(0)
    from common.utils import use_gpu; use_gpu()
    z = torch.randn(600, 2); A = torch.randn(2, 20)
    X = z @ A + 0.05 * torch.randn(600, 20)
    vae = VAE()
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    for _ in range(600):
        xr, mu, lv = vae(X)
        loss = loss_fn(X, xr, mu, lv)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():                                      # GENERATE from the prior
        new = vae.dec(torch.randn(5, 2))
    print(f"final loss {loss.item():.2f}; generated samples close to data manifold: "
          f"mean|x| gen={new.abs().mean():.2f} vs data={X.abs().mean():.2f}")
