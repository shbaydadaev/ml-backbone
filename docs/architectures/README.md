# Architecture Graph Catalog

This catalog contains one original Mermaid architecture graph for every
implemented teaching module in ML Backbone. The graphs follow the actual code
paths in this repository; canonical papers and official documentation are used
as conceptual reference anchors, not copied artwork.

## Coverage

| Family | Module graphs | Catalog |
| --- | ---: | --- |
| Supervised learning | 8 | [Supervised architectures](supervised.md) |
| Unsupervised learning | 13 | [Unsupervised architectures](unsupervised.md) |
| Deep learning | 9 | [Deep-learning architectures](deep_learning.md) |
| Ensemble learning | 5 | [Ensemble architectures](ensemble.md) |
| Probabilistic models | 3 | [Probabilistic architectures](probabilistic.md) |
| Reinforcement learning | 6 | [Reinforcement architectures](reinforcement.md) |
| Self-supervised learning | 3 | [Self-supervised architectures](self_supervised.md) |
| Semi-supervised learning | 2 | [Semi-supervised architectures](semi_supervised.md) |
| Transfer learning | 2 | [Transfer-learning architectures](transfer.md) |
| Generative AI | 4 | [Generative-AI architectures](generative_ai.md) |
| **Total** | **55** | |

## Reading the graphs

- Solid arrows show the primary data or control flow.
- Dashed arrows show a training signal, parameter update, or repeated loop.
- Diamonds are decisions or stopping conditions.
- A graph may contain several named algorithms when the corresponding Python
  module implements those variants together.

## Reference policy

References prioritize original papers, official project documentation, and
official library documentation. Each graph links to its implementation and its
closest authoritative visual or algorithmic reference. The graph itself is
redrawn around the compact implementation in this repository, so it can differ
from a full production architecture in the cited source.
