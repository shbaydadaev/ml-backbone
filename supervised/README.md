# Supervised Learning

Learn a mapping f: X → y from labeled pairs. Two sub-tasks: **regression** (continuous y) and **classification** (discrete y).

| Algorithm | File | One-liner | Complexity (train) | Use when |
|---|---|---|---|---|
| Linear Regression | `regression/linear_regression.py` | Least squares line: w = (XᵀX)⁻¹Xᵀy | O(nd² + d³) | Baseline, interpretable, linear signal |
| Polynomial Regression | `regression/polynomial_regression.py` | Linear regression on powers of x | same, larger d | Smooth nonlinearity, low-dim |
| Ridge / Lasso | `regression/ridge_lasso.py` | L2 shrinks, L1 zeroes coefficients | ridge closed-form; lasso coord. descent | Many/correlated features; feature selection (lasso) |
| Logistic Regression | `classification/logistic_regression.py` | Sigmoid of linear score, cross-entropy loss | O(n d · iters) | Calibrated probabilities, baseline |
| Naive Bayes | `classification/naive_bayes.py` | Bayes rule + feature independence | O(nd) | Text, tiny data, speed |
| k-NN | `classification/knn.py` | Vote of k nearest points | O(1) train, O(nd) query | Small data, irregular boundaries |
| Decision Tree | `classification/decision_tree.py` | Greedy splits maximizing purity (Gini) | O(n d log n) | Interpretability, mixed features |
| SVM | `classification/svm.py` | Max-margin hyperplane (hinge loss) | O(n d · iters) linear | High-dim, clear margin; kernels for nonlinearity |

## Key ideas to be able to whiteboard
- **Bias–variance**: linear = high bias; deep tree / 1-NN = high variance. Regularization & ensembles move you along the axis.
- **Loss functions**: MSE (regression), cross-entropy (logistic), hinge (SVM), Gini/entropy (trees).
- **Regularization**: L2 = Gaussian prior / shrinkage; L1 = Laplace prior / sparsity.

## Interview questions
1. Derive the normal equation; when does it fail and what do you do? (singular XᵀX → ridge or pseudo-inverse)
2. Why does lasso produce exact zeros but ridge doesn't? (corners of the L1 ball)
3. Logistic regression: why cross-entropy instead of MSE? (convexity, gradient ∝ error)
4. Why is Naive Bayes surprisingly good despite the wrong independence assumption? (only the argmax must be right)
5. SVM: role of C; primal vs dual; what a kernel buys you.
6. How does a tree decide a split? Compute Gini gain by hand on 6 points.
7. k-NN: effect of k on bias/variance; why feature scaling matters.

## Architecture (diagram)

```mermaid
flowchart LR
    D[(Labeled data<br/>X, y)] --> S{y type?}
    S -->|continuous| R[Regression]
    S -->|discrete| C[Classification]
    R --> R1[Linear] & R2[Polynomial] & R3[Ridge / Lasso]
    C --> C1[Logistic] & C2[Naive Bayes] & C3[k-NN] & C4[Decision Tree] & C5[SVM]
    R1 & R2 & R3 & C1 & C2 & C3 & C4 & C5 --> F[fit: minimize loss + regularizer]
    F --> P[predict on new X] --> E[evaluate: R² / accuracy / F1]
```

```mermaid
flowchart TD
    subgraph "Logistic regression as a 1-layer net"
        X2[x ∈ ℝᵈ] --> W[w·x + b] --> SIG[σ sigmoid] --> P2[P y=1]
    end
```

## Reference papers
- Legendre (1805) / Gauss — least squares (linear regression origin)
- Hoerl & Kennard (1970), *Ridge Regression: Biased Estimation for Nonorthogonal Problems*
- Tibshirani (1996), *Regression Shrinkage and Selection via the Lasso*
- Cox (1958), *The Regression Analysis of Binary Sequences* (logistic regression)
- Cover & Hart (1967), *Nearest Neighbor Pattern Classification*
- Breiman et al. (1984), *Classification and Regression Trees (CART)*; Quinlan (1993), *C4.5*
- Cortes & Vapnik (1995), *Support-Vector Networks*
