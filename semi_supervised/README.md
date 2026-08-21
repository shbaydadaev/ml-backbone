# Semi-Supervised Learning

Few labels + many unlabeled examples. Core assumptions that make it work: **cluster assumption** (decision boundary lies in low-density regions) and **smoothness** (nearby points share labels).

| Method | File | Idea | Risk |
|---|---|---|---|
| Self-Training | `self_training.py` | Train on labeled → pseudo-label confident unlabeled → retrain, repeat | confirmation bias: confident wrong labels compound |
| Co-Training | `co_training.py` | Two models on two feature *views* teach each other their confident predictions | needs (roughly) independent, sufficient views |

Modern relatives: consistency regularization (Π-model, Mean Teacher), FixMatch (weak/strong augmentation), label propagation on graphs.

## Interview questions
1. When does self-training hurt? How do confidence thresholds and class-balanced selection mitigate it?
2. What are the two assumptions co-training needs about its views?
3. How is semi-supervised different from self-supervised? (uses *some* labels vs pretext tasks with none)

## Architecture (diagram)

```mermaid
flowchart LR
    L[(Small labeled set)] --> M[train model]
    U[(Large unlabeled pool)] --> M
    M --> P[predict on unlabeled]
    P --> C{confidence ≥ τ?}
    C -->|yes| PL[add as pseudo-labels] --> M
    C -->|no| U
    subgraph "Co-training: two feature views teach each other"
        M1[model on view 1] -->|confident labels| M2[model on view 2]
        M2 -->|confident labels| M1
    end
```

## Reference papers
- Yarowsky (1995), *Unsupervised Word Sense Disambiguation Rivaling Supervised Methods* (self-training)
- Blum & Mitchell (1998), *Combining Labeled and Unlabeled Data with Co-Training*
- Lee (2013), *Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method*
- Sohn et al. (2020), *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*
