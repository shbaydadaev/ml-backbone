# Supervised-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## Linear regression

Implementation: [linear_regression.py](../../supervised/regression/linear_regression.py)

Reference anchor: [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html)

```mermaid
flowchart TD
    D["Training data X, y"] --> B["Add bias column"]
    B --> M{"Fit method"}
    M -->|normal| N["Pseudoinverse normal equation"]
    M -->|gradient descent| I["Initialize weights"]
    I --> P["Predict Xw"]
    P --> G["MSE gradient"]
    G --> U["Update weights"]
    U -. next iteration .-> P
    N --> W["Learned weights"]
    U --> W
    W --> O["Prediction: X_new w"]
```

## Polynomial regression

Implementation: [polynomial_regression.py](../../supervised/regression/polynomial_regression.py)

Reference anchor: [scikit-learn polynomial interpolation example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_polynomial_interpolation.html)

```mermaid
flowchart TD
    X["Scalar input x"] --> F["Expand features: x, x^2, ..., x^d"]
    F --> B["Add bias"]
    B --> L["Fit linear regression"]
    L --> W["Polynomial coefficients"]
    Q["New x"] --> QF["Apply same expansion"]
    QF --> Y["Prediction"]
    W --> Y
```

## Ridge and Lasso regression

Implementation: [ridge_lasso.py](../../supervised/regression/ridge_lasso.py)

Reference anchor: [scikit-learn linear-model regularization](https://scikit-learn.org/stable/modules/linear_model.html)

```mermaid
flowchart TD
    D["Training data X, y"] --> K{"Regularizer"}
    K -->|Ridge L2| RB["Add unpenalized bias"]
    RB --> RC["Solve regularized normal equation"]
    RC --> RW["Dense, shrunk weights"]
    K -->|Lasso L1| LC["Center X and y"]
    LC --> LI["Initialize coefficients and residual"]
    LI --> LJ["Select coordinate j"]
    LJ --> LR["Restore j contribution to residual"]
    LR --> LS["Soft-threshold correlation"]
    LS --> LU["Update coefficient and residual"]
    LU -. coordinates and iterations .-> LJ
    LU --> LB["Recover intercept from means"]
    RW --> P["Linear prediction"]
    LB --> P
```

## Logistic regression

Implementation: [logistic_regression.py](../../supervised/classification/logistic_regression.py)

Reference anchor: [scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

```mermaid
flowchart TD
    D["Binary training data"] --> B["Add bias"]
    B --> Z["Logits: Xw"]
    Z --> S["Sigmoid probabilities"]
    S --> G["Cross-entropy gradient plus L2"]
    G --> U["Gradient-descent update"]
    U -. training loop .-> Z
    S --> T{"Probability at least 0.5?"}
    T -->|yes| C1["Class 1"]
    T -->|no| C0["Class 0"]
```

## Linear support-vector machine

Implementation: [svm.py](../../supervised/classification/svm.py)

Reference anchor: [scikit-learn support-vector machines](https://scikit-learn.org/stable/modules/svm.html)

```mermaid
flowchart TD
    D["Training data with labels -1 or +1"] --> I["Initialize w and b"]
    I --> M["Compute margins y(Xw+b)"]
    M --> V["Select margin violators below 1"]
    V --> G["Hinge subgradient plus L2 penalty"]
    G --> U["Update w and b"]
    U -. training loop .-> M
    U --> Q["Decision score X_new w+b"]
    Q --> T{"Score at least 0?"}
    T -->|yes| C1["Class 1"]
    T -->|no| C0["Class 0"]
```

## CART decision tree

Implementation: [decision_tree.py](../../supervised/classification/decision_tree.py)

Reference anchor: [scikit-learn decision trees](https://scikit-learn.org/stable/modules/tree.html)

```mermaid
flowchart TD
    D["Samples at current node"] --> S{"Stop condition?"}
    S -->|yes| L["Leaf: majority class"]
    S -->|no| C["Evaluate feature thresholds"]
    C --> G["Compute weighted Gini gain"]
    G --> B["Choose best split"]
    B --> Q{"x_j at most threshold?"}
    Q -->|yes| A["Left subset"]
    Q -->|no| R["Right subset"]
    A -. recursive grow .-> D
    R -. recursive grow .-> D
```

## k-nearest neighbors

Implementation: [knn.py](../../supervised/classification/knn.py)

Reference anchor: [scikit-learn nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html)

```mermaid
flowchart TD
    F["Fit"] --> S["Store training X and labels"]
    Q["Query samples"] --> D["Pairwise squared distances"]
    S --> D
    D --> K["Select k smallest distances"]
    K --> V["Collect neighbor labels"]
    V --> M["Majority vote"]
    M --> Y["Predicted label"]
```

## Gaussian Naive Bayes

Implementation: [naive_bayes.py](../../supervised/classification/naive_bayes.py)

Reference anchor: [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)

```mermaid
flowchart TD
    D["Training data X, y"] --> C["Partition samples by class"]
    C --> P["Estimate class prior"]
    C --> G["Estimate per-feature mean and variance"]
    Q["Query sample"] --> L["Gaussian log-likelihood per feature"]
    P --> S["Class score: log prior plus summed likelihood"]
    G --> L
    L --> S
    S --> A["Argmax over classes"]
    A --> Y["Predicted class"]
```
