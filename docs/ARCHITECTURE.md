# Architecture & System Design

Two skills the map doesn't teach by itself: **picking the right tool** and **composing tools into pipelines**.

## 1. Select the Right Tool

Ask these five questions in order; they prune most of the map immediately.

| # | Question | Branch it points to |
|---|----------|--------------------|
| 1 | Do I have labels? | Yes → **Supervised / Deep Learning**. No → **Unsupervised / Self-Supervised**. Few → **Semi-Supervised**. Reward signal only → **Reinforcement**. |
| 2 | What is the data type? | Tabular → trees/**Ensembles** first. Images → **CNN/ViT**. Text → **Transformers/LLMs**. Sequences/time series → **RNN/Transformer**. Graphs → **GNN**. Transactions → **Association Rules**. |
| 3 | Predict, group, compress, or generate? | Predict → supervised. Group → clustering. Compress/visualize → dimensionality reduction. Generate → **Generative AI**. Explain dependencies/uncertainty → **Probabilistic Graphical Models**. |
| 4 | How much data & compute? | Small data → linear models, Naive Bayes, k-NN, Gaussian processes. Medium tabular → gradient boosting. Large + unstructured → deep learning / **Transfer Learning** from pretrained models. |
| 5 | What constraints matter? | Interpretability → linear/trees/BNs. Latency → small models, distillation. Label cost → self/semi-supervised + transfer. |

### Cheat sheet by symptom

- "Tabular business data, need best accuracy fast" → **XGBoost/LightGBM**, baseline with logistic regression.
- "Millions of unlabeled images/texts" → **self-supervised pretraining** (SimCLR/MLM) → fine-tune.
- "Need to explain each prediction to a regulator" → linear/logistic + monotonic GBM, or Bayesian network.
- "Segment customers with no labels" → K-Means (spherical) / DBSCAN (arbitrary shapes, noise) / GMM (soft).
- "Market basket / co-purchase" → FP-Growth (Apriori only for teaching).
- "Small labeled set, huge unlabeled pool" → self-training or fine-tune a pretrained encoder.
- "Sequential decisions with feedback" → RL: tabular Q-learning → DQN → policy gradient/actor-critic as state/action spaces grow.
- "Generate text/images/code" → LLMs / diffusion; fine-tune or prompt before training anything.

### Classic trade-off axes to name in interviews
bias–variance, accuracy–interpretability, accuracy–latency, label-efficiency–compute, exploration–exploitation (RL), precision–recall.

## 2. Design Multi-Model Pipelines

Real systems chain models. Core patterns:

### Pattern A — Preprocess → Represent → Decide
```
raw data → cleaning/features → embedding model (PCA / autoencoder / pretrained encoder)
        → task head (classifier / regressor / clusterer)
```
Used everywhere; the representation stage is what transfer & self-supervised learning improve.

### Pattern B — Retrieval-Augmented Generation (RAG)
```
docs → chunk → embed (encoder) → vector index
query → embed → k-NN retrieve → rerank (cross-encoder) → LLM with retrieved context → answer
```
Combines: k-NN (map: classification), embeddings (self-supervised/transformers), LLMs (generative AI).

### Pattern C — Cascade / Router (cost control)
```
request → cheap model (logistic / small LLM) → confident? answer : escalate → big model
```
Route by predicted difficulty; log escalation rate. Same idea powers moderation-before-generation.

### Pattern D — Two-Tower Retrieval + Ranker (search / recsys)
```
user tower ┐
           ├→ dot-product ANN retrieval (top-1000) → GBM/DNN ranker (top-10) → business-rules re-rank
item tower ┘
```

### Pattern E — Ensemble / Stacking
Parallel diverse models → meta-learner combines (see `ensemble/`). Use when squeezing final accuracy.

### Pattern F — Generative pipeline with guardrails
```
prompt → input filter → LLM (tool calls: search, code, retrieval) → output filter/critic model → user
```
Critic can be a smaller classifier or an LLM-as-judge; log everything for eval.

### Cross-cutting system concerns (say these in design interviews)
- **Training vs serving skew**: share feature code; use a feature store.
- **Evaluation**: offline metrics + online A/B; separate eval set per pipeline stage.
- **Monitoring**: data drift (PSI/KL), model drift, latency p99, cost per request.
- **Feedback loops**: log outcomes to create labels; beware degenerate loops (recsys feedback bias).
- **Versioning & rollback**: models are artifacts — hash data + code + weights.

### Worked example — "AI support assistant"
1. Intent classifier (logistic/DistilBERT) routes ticket.
2. RAG over help-center docs (Pattern B) drafts an answer.
3. Confidence low → escalate to human (Pattern C).
4. Weekly: cluster unresolved tickets (K-Means on embeddings) to find missing docs.
5. Monthly: fine-tune the intent model on newly labeled tickets (transfer learning).

One product, six branches of the map.
