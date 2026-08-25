# ML Backbone — A From-Scratch Machine Learning Reference Library

[![CI](https://github.com/shbaydadaev/ml-backbone/actions/workflows/ci.yml/badge.svg)](https://github.com/shbaydadaev/ml-backbone/actions/workflows/ci.yml)

A study / interview / project-planning library that mirrors the **Machine Learning landscape map (2026 update)**.
Every branch of the map has its own folder with:

- **README.md** — intuition, math sketch, complexity, when to use, and interview questions
- **Architecture diagrams** — Mermaid block diagrams of each algorithm family (rendered natively by GitHub)
- **Reference papers** — the canonical / most-cited paper for every topic on the map
- **Python code** — compact, dependency-light, from-scratch implementations (NumPy first, PyTorch where needed), each runnable as a demo: `python -m <package>.<module>`
- **Tests** — `tests/` exercises every branch on small datasets (mini-MNIST digits, a sine time series, GridWorld, and toy 2-D distributions); PyTorch tests use CUDA automatically when available, while NumPy/scikit-learn tests remain on CPU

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
    ├── architectures/           55 code-matched Mermaid architecture graphs
    └── STUDY_PLANS.md           12-week roadmap + per-branch study plans and projects
```

## Run the tests

```bash
python -m pip install -e ".[test]"
python -m pytest tests/ -q
ML_BACKBONE_CPU=1 python -m pytest tests/ -q     # force PyTorch tests onto CPU
python -m pytest tests/ -q --cov                 # coverage, enforced at >=75%
```

## GPU support

Every PyTorch demo and PyTorch-based test is GPU-first: `common/utils.py:use_gpu()` sets
`torch.set_default_device("cuda")` when a GPU is present, so all models, data and
training steps land on the GPU with zero `.to(device)` boilerplate. NumPy and
scikit-learn code remains CPU-based. Without CUDA, the PyTorch code runs on CPU.
`tests/test_gpu.py` asserts real GPU placement (auto-skipped on CPU-only machines),
and `ML_BACKBONE_CPU=1` forces CPU when you want it.

## Quickstart

**Option A — pip**

```bash
python -m pip install -e .            # install the core library
# or minimal: python -m pip install numpy  # NumPy-only modules
python -m supervised.regression.linear_regression      # run any module as a demo
python -m unsupervised.clustering.kmeans
python -m deep_learning.transformers.mini_transformer
```

Development tools and tests: `python -m pip install -e ".[dev]"`.
Optional production wrappers: `python -m pip install -e ".[optional]"`.
On CPU-only Linux systems, install the PyTorch CPU wheels first from
`https://download.pytorch.org/whl/cpu` to avoid downloading CUDA runtimes.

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
- **Visualize**: browse the [architecture graph catalog](docs/architectures/README.md) for one graph per implemented module.
- **Interview prep**: each README ends with interview questions; the code is the answer to "implement X from scratch."
- **Project planning**: see `docs/ARCHITECTURE.md` for tool selection and pipeline design, and `docs/STUDY_PLANS.md` for hands-on projects per branch.

## Design principles

1. **From scratch first** — NumPy implementations expose the math; library wrappers are noted in READMEs.
2. **Self-contained demos** — modules use synthetic data; transfer-learning demos may download explicitly requested pretrained weights.
3. **Honest simplifications** — where a full method is impractical (t-SNE tricks, StyleGAN, PPO), the code implements the core idea and the README states exactly what was simplified.
