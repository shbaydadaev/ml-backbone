# Ensemble Learning

Combine many weak/diverse models into one strong one. The workhorse of tabular ML.

| Method | File | Combines | Reduces | Parallel? |
|---|---|---|---|---|
| Bagging / Random Forest | `bagging_random_forest.py` | deep trees on bootstrap samples (+ random feature subsets) | **variance** | yes |
| Boosting: AdaBoost | `adaboost.py` | stumps reweighted toward mistakes | **bias** | no (sequential) |
| Boosting: Gradient Boosting | `gradient_boosting.py` | trees fit to residuals (gradients of the loss) | bias | no |
| Stacking | `stacking.py` | heterogeneous models via a meta-learner on out-of-fold predictions | both | base: yes |
| Voting | `voting.py` | hard (majority) or soft (avg probability) vote | variance | yes |

## The production boosters (use these, know these)
- **XGBoost**: second-order (Hessian) approximation, L1/L2 regularized leaves, sparsity-aware splits, histogram mode.
- **LightGBM**: histogram + **leaf-wise** growth + GOSS sampling + EFB feature bundling → fastest on big data.
- **CatBoost**: **ordered target statistics** for categorical features + ordered boosting to prevent target leakage; great defaults.

```python
# identical API shape; start here on any tabular problem
from xgboost import XGBClassifier;   XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6)
from lightgbm import LGBMClassifier; LGBMClassifier(n_estimators=500, num_leaves=63)
from catboost import CatBoostClassifier; CatBoostClassifier(iterations=500, cat_features=[...])
```

## Interview questions
1. Why does bagging reduce variance but not bias? Why decorrelate trees with random feature subsets?
2. Show gradient boosting with squared loss fits residuals literally; what changes for log-loss?
3. AdaBoost's weight update — derive α = ½ ln((1−ε)/ε).
4. Level-wise (XGBoost default) vs leaf-wise (LightGBM) growth: trade-offs?
5. What is target leakage with categorical mean-encoding and how does CatBoost avoid it?
6. Why must stacking use out-of-fold predictions for the meta-learner?
