# ML Backbone — A From-Scratch Machine Learning Reference Library

A study / interview / project-planning library that mirrors the **Machine Learning landscape map (2026 update)**.
Every branch of the map has its own folder with:

- **README.md** — intuition, math sketch, complexity, when to use, and interview questions
- **Architecture diagrams** — Mermaid block diagrams of each algorithm family (rendered natively by GitHub)
- **Reference papers** — the canonical / most-cited paper for every topic on the map
- **Python code** — compact, dependency-light, from-scratch implementations (NumPy first, PyTorch where needed), each runnable as a demo: `python -m <package>.<module>`
- **Tests** — `tests/` verifies every branch on a small real dataset (mini-MNIST digits, a sine time series, GridWorld, toy 2-D distributions); **the whole suite runs on the GPU automatically** when CUDA is available (with a transparent CPU fallback), finishing in well under a minute

## Repository Map (mirrors the mind map)

```
ml-backbone/
├── supervised/                  Supervised Learning
│   ├── regression/              Linear, Polynomial, Ridge/Lasso
│   └── classification/          Logistic, SVM, Decision Tree, k-NN, Naive Bayes
├── unsupervised/                Unsupervised Learning
│   ├── clustering/              K-Means, DBSCAN, Agglomerative, Mean Shift, Fuzzy C-Means
│   ├── dimensionality_reduction/  PCA, SVD, LDA, t-SNE, UMAP
│   └── association_rules/       Apriori, Eclat, FP-Growth
├── reinforcement/               Q-Learning, SARSA, DQN, Policy Gradient, Actor-Critic (A2C/PPO/DDPG)
├── self_supervised/             Contrastive (SimCLR), Masked LM, BYOL, Generative Pretext
├── semi_supervised/             Self-Training, Co-Training
├── transfer/                    Fine-Tuning, Feature Extraction
├── deep_learning/
│   ├── fnn/                     MLP from scratch (backprop in NumPy)
│   ├── cnn/                     Simple CNN, ResNet block, ViT (EfficientNet notes)
│   ├── rnn/                     LSTM, GRU, BiLSTM
│   ├── transformers/            Mini-Transformer from scratch (BERT/GPT/T5/LLaMA notes)
│   ├── gnn/                     GCN, GraphSAGE, GAT
│   └── autoencoders/            Autoencoder, VAE, Contrastive representation notes
├── generative_ai/
│   ├── llms/                    GPT-4o, Claude, Llama, Gemini, Mistral — comparison + API patterns
│   ├── diffusion/               Toy DDPM (Stable Diffusion / DALL·E / Imagen notes)
│   ├── gans/                    Toy GAN (StyleGAN / CycleGAN / Pix2Pix / BigGAN notes)
│   └── multimodal/              GPT-4V, Gemini Pro, LLaVA, Qwen-VL notes + CLIP zero-shot
├── ensemble/                    Bagging/Random Forest, Boosting (AdaBoost, GBM, XGBoost/LightGBM/CatBoost), Stacking, Voting
├── probabilistic/               Bayesian Networks, HMM, Markov Random Fields
├── tests/                       Branch-by-branch tests on mini-MNIST / time series / GridWorld
└── docs/
    ├── ARCHITECTURE.md          Select the Right Tool + Multi-Model Pipeline design
    └── STUDY_PLANS.md           12-week roadmap + per-branch study plans and projects
```

## Run the tests

```bash
python -m pytest tests/ -q        # 48 tests, <1 min, no downloads
                                  # -> runs on the GPU automatically if CUDA is available
ML_BACKBONE_CPU=1 python -m pytest tests/ -q     # force CPU explicitly
```

## GPU support

Every PyTorch demo and every test is GPU-first: `common/utils.py:use_gpu()` sets
`torch.set_default_device("cuda")` when a GPU is present, so all models, data and
training steps land on the GPU with zero `.to(device)` boilerplate. Without CUDA the
identical code runs on CPU. `tests/test_gpu.py` asserts real GPU placement (auto-skipped
on CPU-only machines), and `ML_BACKBONE_CPU=1` forces CPU when you want it.

## Quickstart

**Option A — pip**

```bash
pip install -r requirements.txt       # numpy + torch + torchvision (runs everything)
# or minimal:  pip install numpy      # NumPy-only modules run with just this
python -m supervised.regression.linear_regression      # run any module as a demo
python -m unsupervised.clustering.kmeans
python -m deep_learning.transformers.mini_transformer
```

Run modules **from the repo root** so package imports resolve.
Extras used only in README comparisons: `pip install -r requirements-optional.txt`.

**Option B — Docker (PyTorch base image)**

```bash
docker build -t ml-backbone .
docker run --rm ml-backbone                                  # default demo: mini-GPT
docker run --rm ml-backbone python -m reinforcement.dqn      # run any module
docker run --rm --gpus all ml-backbone python -m generative_ai.diffusion.ddpm_toy
docker run --rm -it ml-backbone bash                         # interactive shell
```

## How to use this repo

- **Study**: read a branch README top-to-bottom, then step through the code — every file is < ~150 lines.
- **Interview prep**: each README ends with interview questions; the code is the answer to "implement X from scratch."
- **Project planning**: see `docs/ARCHITECTURE.md` for tool selection and pipeline design, and `docs/STUDY_PLANS.md` for hands-on projects per branch.

## Design principles

1. **From scratch first** — NumPy implementations expose the math; library wrappers are noted in READMEs.
2. **Self-contained demos** — every module has a `__main__` block with synthetic data; no downloads required.
3. **Honest simplifications** — where a full method is impractical (t-SNE tricks, StyleGAN, PPO), the code implements the core idea and the README states exactly what was simplified.
