# Self-Supervised-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## SimCLR core

Implementation: [contrastive_simclr.py](../../self_supervised/contrastive_simclr.py)

Reference anchor: [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709)

```mermaid
flowchart TD
    X["Unlabeled sample"] --> V1["Augmented view 1"]
    X --> V2["Augmented view 2"]
    V1 --> E1["Shared MLP encoder"]
    V2 --> E2["Shared MLP encoder"]
    E1 --> Z1["Normalized embedding z1"]
    E2 --> Z2["Normalized embedding z2"]
    Z1 --> S["2N by 2N cosine-similarity matrix"]
    Z2 --> S
    S --> M["Mask self-similarity"]
    M --> P["Paired views are positive targets; others are negatives"]
    P --> L["Temperature-scaled cross-entropy"]
    L -. update shared encoder .-> E1
```

## BYOL

Implementation: [byol.py](../../self_supervised/byol.py)

Reference anchor: [Grill et al., Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733)

```mermaid
flowchart TD
    X["Unlabeled sample"] --> V1["Noisy view 1"]
    X --> V2["Noisy view 2"]
    V1 --> O["Online encoder"]
    O --> P["Online predictor"]
    P --> N1["Normalize prediction"]
    V2 --> T["Target encoder"]
    T --> N2["Normalize target projection"]
    N2 --> SG["Stop gradient"]
    N1 --> L["Cosine-distance loss"]
    SG --> L
    L -. gradient update .-> O
    L -. gradient update .-> P
    O -. exponential moving average .-> T
```

## Masked language modeling

Implementation: [masked_lm.py](../../self_supervised/masked_lm.py)

Reference anchor: [Devlin et al., BERT](https://arxiv.org/abs/1810.04805)

```mermaid
flowchart TD
    T["Character-token sequence"] --> M["Randomly mask 15 percent"]
    M --> E["Token embeddings plus learned positions"]
    E --> B["Bidirectional Transformer encoder"]
    B --> H["Linear vocabulary head at every position"]
    H --> S["Select logits only at masked positions"]
    T --> Y["Original masked-token targets"]
    S --> L["Cross-entropy loss"]
    Y --> L
    L -. update encoder .-> B
```
