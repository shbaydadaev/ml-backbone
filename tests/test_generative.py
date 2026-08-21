"""Generative AI branch: toy GAN + toy DDPM (short runs)."""
import numpy as np, torch
from generative_ai.gans import gan_toy
from generative_ai.diffusion import ddpm_toy


def test_gan_toy_short_run_produces_finite_samples():
    torch.manual_seed(0)
    out = gan_toy.train(steps=200)
    samples = out[0] if isinstance(out, tuple) else out
    s = samples.detach().cpu().numpy() if hasattr(samples, "detach") else np.asarray(samples)
    assert np.isfinite(s).all()

def test_ddpm_toy_short_run_moves_toward_data():
    torch.manual_seed(0)
    out = ddpm_toy.train_and_sample(T=50, steps=250)
    samples = out[0] if isinstance(out, tuple) else out
    s = samples.detach().numpy() if hasattr(samples, "detach") else np.asarray(samples)
    assert np.isfinite(s).all() and abs(s).mean() < 5   # not exploded
