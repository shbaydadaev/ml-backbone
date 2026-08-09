# Transfer Learning

Reuse representations from a model pretrained on a large source task for a small target task.

| Strategy | File | What trains | When |
|---|---|---|---|
| Feature Extraction | `feature_extraction.py` | only a new head; backbone frozen | tiny target data, similar domain |
| Fine-Tuning | `fine_tuning.py` | head + (some or all) backbone at small LR | more data, or domain shift |

Practical ladder: freeze-all → unfreeze top block → unfreeze all with discriminative LRs. For LLMs, parameter-efficient fine-tuning (LoRA/adapters) trains <1% of weights.

## Interview questions
1. Why does a lower learning rate matter when unfreezing a pretrained backbone? (catastrophic forgetting)
2. When would feature extraction beat full fine-tuning? (few labels — less overfitting)
3. What is LoRA doing mathematically? (low-rank ΔW = BA added to frozen W)
4. Negative transfer: when does pretraining hurt?
