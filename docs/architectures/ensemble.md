# Ensemble-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## AdaBoost

Implementation: [adaboost.py](../../ensemble/adaboost.py)

Reference anchor: [Freund and Schapire, AdaBoost](https://doi.org/10.1006/jcss.1997.1504)

```mermaid
flowchart TD
    D["Training data with uniform sample weights"] --> S["Fit best weighted decision stump"]
    S --> E["Measure weighted error epsilon"]
    E --> A["Compute learner weight alpha"]
    A --> W["Upweight mistakes and normalize"]
    W --> Q{"More boosting rounds?"}
    Q -->|yes| S
    Q -->|no| V["Weighted vote of all stumps"]
    V --> Y["Final binary prediction"]
```

## Bagging and random forest

Implementation: [bagging_random_forest.py](../../ensemble/bagging_random_forest.py)

Reference anchors: [Breiman, Random Forests](https://doi.org/10.1023/A:1010933404324), [scikit-learn forests](https://scikit-learn.org/stable/modules/ensemble.html#forests-of-randomized-trees)

```mermaid
flowchart TD
    D["Training data"] --> B["Bootstrap sample per tree"]
    B --> F["Random feature subset per tree"]
    F --> T["Fit CART decision tree"]
    T -. repeat n_trees .-> B
    Q["Query samples"] --> P["Predictions from every tree"]
    T --> P
    P --> V["Average binary votes"]
    V --> Y["Majority prediction"]
```

## Gradient boosting

Implementation: [gradient_boosting.py](../../ensemble/gradient_boosting.py)

Reference anchor: [Friedman, Greedy Function Approximation](https://doi.org/10.1214/aos/1013203451)

```mermaid
flowchart TD
    D["Regression data X, y"] --> I["Initialize prediction with mean y"]
    I --> R["Residuals y minus current prediction"]
    R --> T["Fit shallow regression tree to residuals"]
    T --> U["Add learning-rate-scaled tree prediction"]
    U --> Q{"More estimators?"}
    Q -->|yes| R
    Q -->|no| O["Initial mean plus sum of scaled trees"]
```

## Stacking

Implementation: [stacking.py](../../ensemble/stacking.py)

Reference anchor: [Wolpert, Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1)

```mermaid
flowchart TD
    D["Training data"] --> K["Split into k folds"]
    K --> B["Fit each base model on k-1 folds"]
    B --> O["Predict held-out fold"]
    O -. repeat models and folds .-> B
    O --> Z["Complete out-of-fold meta-feature matrix Z"]
    Z --> M["Fit meta-model on Z and y"]
    D --> R["Refit every base model on all data"]
    Q["Query samples"] --> P["Base-model predictions"]
    R --> P
    P --> MP["Meta-model prediction"]
    M --> MP
```

## Hard and soft voting

Implementation: [voting.py](../../ensemble/voting.py)

Reference anchor: [scikit-learn voting classifier](https://scikit-learn.org/stable/modules/ensemble.html#voting-classifier)

```mermaid
flowchart TD
    D["Same training data"] --> M1["Model 1"]
    D --> M2["Model 2"]
    D --> M3["Model N"]
    Q["Query samples"] --> M1
    Q --> M2
    Q --> M3
    M1 --> K{"Voting mode"}
    M2 --> K
    M3 --> K
    K -->|hard| H["Majority of class labels"]
    K -->|soft| S["Average probabilities or scores"]
    H --> Y["Final class"]
    S --> Y
```
