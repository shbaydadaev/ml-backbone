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

## Architecture (diagrams)

```mermaid
flowchart LR
    subgraph "GAN (gans/)"
        Z[z ~ N 0,1] --> G[Generator] --> FAKE[fake x]
        REAL[(real x)] --> D[Discriminator]
        FAKE --> D --> P[real / fake?]
        P -.adversarial gradients.-> G
    end
```

```mermaid
flowchart LR
    subgraph "Diffusion / DDPM (diffusion/)"
        X0[data x₀] -->|add noise t steps| XT[x_t ≈ pure noise]
        XT -->|εθ predicts noise| DEN[denoise step] --> DEN2[…repeat T times…] --> S[sample x₀]
    end
```

```mermaid
flowchart LR
    subgraph "LLM serving patterns (llms/)"
        U[user query] --> RT{router}
        RT -->|simple| SM[small model]
        RT -->|complex| LG[large model]
        U --> RET[retriever / vector DB] --> CTX[context] --> LG
        LG --> TL[tool calls loop] --> LG
        SM & LG --> ANS[answer]
    end
```

## Reference papers
- Goodfellow et al. (2014), *Generative Adversarial Networks*
- Karras et al. (2019), *A Style-Based Generator Architecture (StyleGAN)*
- Zhu et al. (2017), *Unpaired Image-to-Image Translation (CycleGAN)*; Isola et al. (2017), *pix2pix*
- Brock, Donahue & Simonyan (2019), *Large Scale GAN Training (BigGAN)*
- Ho, Jain & Abbeel (2020), *Denoising Diffusion Probabilistic Models (DDPM)*
- Rombach et al. (2022), *High-Resolution Image Synthesis with Latent Diffusion* (Stable Diffusion)
- Ramesh et al. (2022), *Hierarchical Text-Conditional Image Generation (DALL·E 2)*
- Brown et al. (2020), *Language Models are Few-Shot Learners (GPT-3)*
- Ouyang et al. (2022), *Training LMs to Follow Instructions with Human Feedback (InstructGPT/RLHF)*
- Radford et al. (2021), *Learning Transferable Visual Models (CLIP)* — multimodal bridge
