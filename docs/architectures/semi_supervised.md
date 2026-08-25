# Semi-Supervised-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## Self-training

Implementation: [self_training.py](../../semi_supervised/self_training.py)

Reference anchor: [scikit-learn self-training](https://scikit-learn.org/stable/modules/semi_supervised.html#self-training)

```mermaid
flowchart TD
    L["Small labeled set"] --> M["Fit logistic-regression teacher"]
    U["Unlabeled pool"] --> P["Predict class probabilities"]
    M --> P
    P --> C["Confidence = max probability"]
    C --> T{"Confidence above threshold?"}
    T -->|yes| A["Add pseudo-labeled samples to labeled set"]
    T -->|no| K["Keep samples unlabeled"]
    A --> R["Remove selected samples from pool"]
    R -. next round .-> M
    K --> Q{"No confident samples or max rounds?"}
    Q -->|no| M
    Q -->|yes| O["Return final classifier"]
```

## Co-training

Implementation: [co_training.py](../../semi_supervised/co_training.py)

Reference anchor: [Blum and Mitchell, Co-Training](https://doi.org/10.1145/279943.279962)

```mermaid
flowchart TD
    D["Labeled samples with two feature views"] --> M1["Train model 1 on view 1"]
    D --> M2["Train model 2 on view 2"]
    U1["Unlabeled view 1"] --> P1["Model 1 confidence"]
    U2["Unlabeled view 2"] --> P2["Model 2 confidence"]
    M1 --> P1
    M2 --> P2
    P1 --> A2["Donate top pseudo-labels to model 2 data"]
    P2 --> A1["Donate top pseudo-labels to model 1 data"]
    A1 --> R["Remove donated points from both pools"]
    A2 --> R
    R -. next round .-> M1
    R -. next round .-> M2
    M1 --> O["Final pair of classifiers"]
    M2 --> O
```
