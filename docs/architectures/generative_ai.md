# Generative-AI Architecture Graphs

Back to the [architecture catalog](README.md).

## Toy generative adversarial network

Implementation: [gan_toy.py](../../generative_ai/gans/gan_toy.py)

Reference anchor: [Goodfellow et al., Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)

```mermaid
flowchart TD
    Z["Noise vector z"] --> G["Generator MLP"]
    G --> F["Fake 2-D sample"]
    R["Real 2-D sample"] --> D["Discriminator MLP"]
    F --> D
    D --> DL["Discriminator BCE: real to 1, fake to 0"]
    DL -. update discriminator .-> D
    Z --> G2["Generate fresh fake sample"]
    G2 --> D2["Discriminator score"]
    D2 --> GL["Generator BCE: fake to 1"]
    GL -. update generator .-> G
    G --> O["Generated mixture samples"]
```

## Toy denoising diffusion model

Implementation: [ddpm_toy.py](../../generative_ai/diffusion/ddpm_toy.py)

Reference anchor: [Ho, Jain, and Abbeel, DDPM](https://arxiv.org/abs/2006.11239)

```mermaid
flowchart TD
    X0["Clean two-moons point x0"] --> T["Sample timestep t"]
    T --> N["Sample Gaussian noise epsilon"]
    X0 --> XT["Closed-form noisy point x_t"]
    N --> XT
    T --> E["Timestep embedding"]
    XT --> M["EpsNet MLP"]
    E --> M
    M --> P["Predicted noise"]
    P --> L["MSE against sampled epsilon"]
    N --> L
    L -. train EpsNet .-> M
    Z["Sampling starts from Gaussian x_T"] --> R["Reverse timestep update using predicted noise"]
    M --> R
    R -. t from T-1 down to 0 .-> R
    R --> O["Generated two-moons points"]
```

## Provider-agnostic LLM API patterns

Implementation: [api_patterns.py](../../generative_ai/llms/api_patterns.py)

Reference anchors: [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401), [Toolformer](https://arxiv.org/abs/2302.04761)

```mermaid
flowchart TD
    U["Application request"] --> P{"Pattern"}
    P -->|structured output| J["Prompt for schema-matching JSON"]
    J --> V{"JSON validates?"}
    V -->|no| J
    V -->|yes| JO["Parsed object"]
    P -->|RAG| Q["Retrieve top-k documents"]
    Q --> C["Grounded context plus question"]
    C --> A["LLM answer"]
    P -->|router| S["Small-model draft and self-verdict"]
    S --> R{"Verdict yes?"}
    R -->|yes| D["Return draft"]
    R -->|no| L["Escalate to larger model"]
    P -->|tool loop| M["LLM response"]
    M --> T{"Tool calls requested?"}
    T -->|yes| E["Execute calls and append results"]
    E --> M
    T -->|no| F["Return final response"]
```

## CLIP-style zero-shot classification

Implementation: [clip_zero_shot.py](../../generative_ai/multimodal/clip_zero_shot.py)

Reference anchor: [Radford et al., CLIP](https://arxiv.org/abs/2103.00020)

```mermaid
flowchart TD
    I["Paired image vectors"] --> IE["Image encoder MLP"]
    T["Paired text vectors"] --> TE["Text encoder MLP"]
    IE --> IN["Normalize image embeddings"]
    TE --> TN["Normalize text embeddings"]
    IN --> S["Scaled image-text similarity matrix"]
    TN --> S
    S --> L["Symmetric row and column cross-entropy"]
    L -. update both encoders and scale .-> IE
    L -. update both encoders and scale .-> TE
    P["One text prototype per class"] --> TE
    Q["Query images"] --> IE
    IE --> C["Cosine similarity to class text embeddings"]
    TE --> C
    C --> Y["Argmax zero-shot class"]
```
