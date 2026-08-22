# Test Suite — every branch verified on a small real dataset

Run everything (typically one to two minutes on CPU; PyTorch tests use CUDA automatically when available):

```bash
python -m pip install -e ".[test]"
python -m pytest tests/ -q
python -m pytest tests/ -q --cov
```

| Test file | Branch | Dataset | What it proves |
|---|---|---|---|
| `test_supervised.py` | Supervised | **mini-MNIST** (sklearn digits, 8×8) + sine windows | ≥90–95 % accuracy; normal equation ≡ gradient descent; lasso sparsity |
| `test_unsupervised.py` | Unsupervised | blobs, two-moons, digits, toy baskets | K-Means edge cases; DBSCAN; PCA/SVD; UMAP wrapper; Apriori ≡ FP-Growth ≡ Eclat |
| `test_ensemble.py` | Ensembles | binary digits + sine **time series** | RF/AdaBoost/stacking/voting ≥90–95 %; GBM forecasts the sine |
| `test_deep_learning.py` | Deep Learning | digits, bars images, sine sequences, tiny text, 2-community graph | NumPy backprop passes gradient check; MLP ≥95 % on digits; LSTM/GRU/BiLSTM ≥85 % on the series; MiniGPT memorizes text; GCN/SAGE/GAT ≥90 % node accuracy; AE/VAE compress digits |
| `test_reinforcement.py` | RL | GridWorld | Q-learning/SARSA reach the goal; PG & A2C returns improve; DQN runs stably |
| `test_semi_self_transfer.py` | Semi/Self/Transfer | binary digits with only 8–10 labels | self-training; co-training; NT-Xent; transfer wiring and safe pretrained fallback |
| `test_generative.py` | Generative AI | toy 2-D distributions and paired toy modalities | GAN; DDPM; CLIP zero-shot; LLM API patterns |
| `test_probabilistic.py` | PGMs | sprinkler net, weather HMM, noisy image | Viterbi decodes; Baum-Welch raises likelihood; explaining-away holds; MRF denoises |

Design rules: no test-time downloads, deterministic seeds, CUDA for PyTorch with CPU fallback (`ML_BACKBONE_CPU=1` forces CPU), and at least 75% branch-aware coverage. `test_gpu.py` verifies CUDA placement and auto-skips without a GPU.
