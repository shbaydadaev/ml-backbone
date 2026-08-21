# Self-Supervised Learning (SSL)

Learn representations from unlabeled data by inventing a **pretext task** whose labels come from the data itself; then transfer to downstream tasks.

| Family | File | Pretext task |
|---|---|---|
| Contrastive (SimCLR) | `contrastive_simclr.py` | Pull two augmentations of the same sample together, push others apart (NT-Xent / InfoNCE loss) |
| Masked Language Modeling | `masked_lm.py` | Hide random tokens; predict them from context (BERT's objective) |
| BYOL | `byol.py` | Predict the EMA "target" network's embedding of another view — **no negatives** needed |
| Generative pretext | (see `deep_learning/autoencoders`, `generative_ai/`) | Reconstruct/generate the input: autoencoders, MAE, next-token prediction (GPT is SSL!) |

## Why it matters
Pretraining on unlabeled data + light fine-tuning is the dominant modern recipe (BERT/GPT for text, SimCLR/DINO/MAE for vision). Label efficiency 10–100×.

## Interview questions
1. Write the InfoNCE loss; what does temperature τ do?
2. Why doesn't BYOL collapse to a constant without negatives? (predictor + stop-gradient + EMA asymmetry)
3. MLM (bidirectional) vs causal LM (GPT) — trade-offs for understanding vs generation.
4. Why do augmentation choices define what the representation becomes invariant to?

## Architecture (diagram)

```mermaid
flowchart LR
    X[(Unlabeled data)] --> V1[augment view 1] & V2[augment view 2]
    V1 --> E1[encoder f] --> Z1[z₁]
    V2 --> E2[encoder f] --> Z2[z₂]
    Z1 & Z2 --> L["NT-Xent loss:<br/>pull pairs together,<br/>push others apart (SimCLR)"]
    X --> M[mask 15% tokens] --> T[Transformer] --> P[predict masked tokens<br/>= Masked LM]
    V1 -.-> ON[online net + predictor] -.-> BL[BYOL: match EMA target,<br/>no negatives]
```

## Reference papers
- Chen et al. (2020), *A Simple Framework for Contrastive Learning (SimCLR)*
- Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers* (Masked LM)
- Grill et al. (2020), *Bootstrap Your Own Latent (BYOL)*
- He et al. (2022), *Masked Autoencoders Are Scalable Vision Learners (MAE)*
- Oord, Li & Vinyals (2018), *Representation Learning with Contrastive Predictive Coding (InfoNCE)*
