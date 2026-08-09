# Generative AI

Models that produce new data. Four families on the map:

| Family | Folder | Core idea | Sampling |
|---|---|---|---|
| LLMs | `llms/` | decoder Transformer, next-token prediction at scale + instruction/RLHF tuning | autoregressive |
| Diffusion | `diffusion/` | learn to reverse gradual noising; denoise from pure noise | iterative denoising |
| GANs | `gans/` | generator vs discriminator minimax game | one forward pass |
| Multimodal | `multimodal/` | joint image+text spaces (CLIP-style) or vision encoders bolted to LLMs | varies |

Trade-offs to cite: GANs = fast sampling, unstable training, mode collapse; diffusion = stable training, best fidelity/diversity, slow sampling (fixed by distillation/consistency models); VAEs = principled likelihoods, blurrier samples; LLMs = general but hallucinate.

## Interview questions
1. Why did diffusion overtake GANs for images? (training stability, mode coverage, likelihood-ish objective)
2. Write the GAN value function; what is mode collapse and two mitigations?
3. DDPM: what does the network actually predict? (the noise ε at each step)
4. RLHF pipeline stages? (pretrain → SFT → reward model → PPO/DPO)
5. Latent diffusion (Stable Diffusion): why diffuse in a VAE's latent space?
