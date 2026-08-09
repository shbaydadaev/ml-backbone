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
