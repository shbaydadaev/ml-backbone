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
