# Diffusion Models

Forward: gradually add Gaussian noise over T steps until data becomes N(0, I).
Reverse: train a network εθ(xₜ, t) to predict the added noise; sample by iteratively denoising from pure noise. Loss is simply MSE(ε, εθ).

`ddpm_toy.py` implements the full DDPM loop on 2-D data — every equation visible.

## Map models
- **Stable Diffusion 3**: *latent* diffusion (diffuse in a VAE latent space) + flow-matching, text-conditioning via cross-attention on text-encoder embeddings.
- **DALL·E 3**: diffusion with heavy caption-recaptioning for prompt fidelity (OpenAI).
- **Imagen 3**: Google; large frozen text encoder (T5-class) drives fidelity.
- **Midjourney**: closed model tuned for aesthetics.

Key extensions: classifier-free guidance (blend conditional/unconditional predictions), DDIM (deterministic fast sampling), ControlNet (spatial conditioning), consistency/distilled models (few-step sampling).
