# Study Plans & Hands-On Projects

## The 12-Week Full-Map Roadmap

| Week | Branch | Read | Build / Run |
|------|--------|------|-------------|
| 1 | Supervised: regression | `supervised/regression/` | Implement linear regression twice (normal equation & GD); verify they match. |
| 2 | Supervised: classification | `supervised/classification/` | Decision tree from scratch; compare with k-NN and logistic on same synthetic data. |
| 3 | Ensembles | `ensemble/` | Random Forest on top of your tree; then gradient boosting; benchmark vs XGBoost. |
| 4 | Unsupervised: clustering | `unsupervised/clustering/` | K-Means vs DBSCAN on two-moons data; observe where K-Means fails. |
| 5 | Dim. reduction + association | `unsupervised/` | PCA → 2-D plot of clusters; FP-Growth on a toy basket dataset. |
| 6 | Probabilistic models | `probabilistic/` | HMM: implement Viterbi; decode a hidden weather sequence. |
| 7 | Deep learning core | `deep_learning/fnn`, `cnn`, `rnn` | NumPy MLP passes gradient check; then a torch CNN. |
| 8 | Transformers | `deep_learning/transformers/` | Train the mini char-level GPT on a small text; sample from it. |
| 9 | Transfer + semi/self-supervised | `transfer/`, `semi_supervised/`, `self_supervised/` | Fine-tune a pretrained ResNet; run self-training and measure the gain from unlabeled data. |
| 10 | Reinforcement learning | `reinforcement/` | Tabular Q-learning on GridWorld → DQN on the same env; compare curves. |
| 11 | Generative AI | `generative_ai/` | Toy GAN and toy DDPM on 2-D data; watch samples converge. |
| 12 | Architecture capstone | `docs/ARCHITECTURE.md` | Design + build a mini RAG or router pipeline end-to-end. |

## Per-Branch Deep-Dive Plans (pick one)

### Track A — "Classical ML / Data Scientist interview" (3 weeks)
Supervised → Ensembles → Unsupervised → Probabilistic.
**Project:** Kaggle-style tabular pipeline: EDA → baseline logistic → feature engineering → LightGBM → stacking; write a model card explaining bias–variance choices.

### Track B — "Deep Learning engineer" (4 weeks)
FNN → CNN → RNN → Transformers → Autoencoders.
**Project:** Train mini-GPT on your own corpus (chat logs, song lyrics you wrote, code); add top-k sampling and temperature; measure perplexity vs model size.

### Track C — "GenAI / LLM application engineer" (3 weeks)
Transformers → LLMs → RAG (ARCHITECTURE Pattern B) → multimodal.
**Project:** Build a RAG Q&A bot over this very repository: embed the READMEs, retrieve, answer with an LLM, and add a router that answers easy questions with a small model.

### Track D — "RL specialist" (3 weeks)
Q-learning → SARSA → DQN → REINFORCE → Actor-Critic; read PPO/DDPG notes.
**Project:** Extend GridWorld with stochastic wind and a cliff; show Q-learning vs SARSA behavioral difference (SARSA takes the safe path); then solve with A2C.

### Track E — "Unsupervised / representation learning" (3 weeks)
Clustering → dim. reduction → autoencoders → contrastive/BYOL.
**Project:** Customer-segmentation study: PCA vs autoencoder embeddings → K-Means vs DBSCAN → t-SNE visualization → name and profile each segment.

## Interview drill (any track)
1. Explain the algorithm in 2 minutes with one equation.
2. Code it from scratch in 20 minutes (compare with this repo's version).
3. State complexity, failure modes, and one production war story.
4. Name the trade-off axis it sits on (see ARCHITECTURE.md).
