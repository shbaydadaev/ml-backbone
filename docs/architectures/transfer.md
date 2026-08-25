# Transfer-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## Frozen feature extraction

Implementation: [feature_extraction.py](../../transfer/feature_extraction.py)

Reference anchor: [Yosinski et al., transferable features](https://arxiv.org/abs/1411.1792)

```mermaid
flowchart TD
    P["Requested ResNet-18 weights"] --> L{"Weights available?"}
    L -->|yes| B["Pretrained ResNet-18 backbone"]
    L -->|no and explicit fallback| R["Randomly initialized backbone"]
    L -->|no and no fallback| E["Raise clear error"]
    B --> F["Freeze all backbone parameters"]
    R --> F
    F --> H["Replace final FC with new trainable head"]
    X["Task images"] --> F
    H --> Y["Task logits"]
    Y --> C["Cross-entropy loss"]
    C -. update head only .-> H
```

## Discriminative fine-tuning

Implementation: [fine_tuning.py](../../transfer/fine_tuning.py)

Reference anchors: [Yosinski et al., transferable features](https://arxiv.org/abs/1411.1792), [Howard and Ruder, discriminative fine-tuning](https://arxiv.org/abs/1801.06146)

```mermaid
flowchart TD
    P["Requested ResNet-18 weights"] --> L{"Weights available?"}
    L -->|yes| B["Pretrained backbone"]
    L -->|no and explicit fallback| R["Randomly initialized model"]
    L -->|no and no fallback| E["Raise clear error"]
    B --> H["Replace final classifier head"]
    R --> H
    X["Task images"] --> B
    H --> Y["Task logits and loss"]
    Y --> O["AdamW parameter groups"]
    O --> G1["Backbone: small learning rate"]
    O --> G2["Fresh head: larger learning rate"]
    G1 -. gentle update .-> B
    G2 -. faster update .-> H
```
