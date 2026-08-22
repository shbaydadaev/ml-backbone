# Transfer Learning

Reuse representations from a model pretrained on a large source task for a small target task.

| Strategy | File | What trains | When |
|---|---|---|---|
| Feature Extraction | `feature_extraction.py` | only a new head; backbone frozen | tiny target data, similar domain |
| Fine-Tuning | `fine_tuning.py` | head + (some or all) backbone at small LR | more data, or domain shift |

Practical ladder: freeze-all → unfreeze top block → unfreeze all with discriminative LRs. For LLMs, parameter-efficient fine-tuning (LoRA/adapters) trains <1% of weights.

Both builders raise if requested pretrained weights cannot be loaded. Pass
`pretrained=False` for an intentionally random initialization, or explicitly set
`allow_random_fallback=True`. Feature extraction should normally use pretrained
weights; freezing a random backbone is only useful for wiring tests.

## Interview questions
1. Why does a lower learning rate matter when unfreezing a pretrained backbone? (catastrophic forgetting)
2. When would feature extraction beat full fine-tuning? (few labels — less overfitting)
3. What is LoRA doing mathematically? (low-rank ΔW = BA added to frozen W)
4. Negative transfer: when does pretraining hurt?

## Architecture (diagram)

```mermaid
flowchart LR
    P[(Pretrained backbone<br/>e.g. ResNet-18 on ImageNet)] --> FE[Feature extraction:<br/>freeze backbone ❄️<br/>train new head only]
    P --> FT[Fine-tuning:<br/>backbone lr = 1e-5 🔥<br/>head lr = 1e-3 🔥🔥]
    FE & FT --> T[Your task<br/>small labeled dataset]
```

## Reference papers
- Yosinski et al. (2014), *How Transferable Are Features in Deep Neural Networks?*
- Pan & Yang (2010), *A Survey on Transfer Learning*
- Howard & Ruder (2018), *Universal Language Model Fine-tuning (ULMFiT)* — discriminative LRs
- Kornblith, Shlens & Le (2019), *Do Better ImageNet Models Transfer Better?*
