# Test Suite — every branch verified on a small real dataset

Run everything (~45 s; uses the GPU automatically when CUDA is available):

```bash
pip install -r requirements.txt pytest scikit-learn
python -m pytest tests/ -q
```

| Test file | Branch | Dataset | What it proves |
|---|---|---|---|
| `test_supervised.py` | Supervised | **mini-MNIST** (sklearn digits, 8×8) + sine windows | ≥90–95 % accuracy; normal equation ≡ gradient descent; lasso sparsity |
| `test_unsupervised.py` | Unsupervised | blobs, two-moons, digits, toy baskets | K-Means recovers blobs; DBSCAN solves two-moons; PCA/SVD reconstruct digits; Apriori ≡ FP-Growth ≡ Eclat |
| `test_ensemble.py` | Ensembles | binary digits + sine **time series** | RF/AdaBoost/stacking/voting ≥90–95 %; GBM forecasts the sine |
| `test_deep_learning.py` | Deep Learning | digits, bars images, sine sequences, tiny text, 2-community graph | NumPy backprop passes gradient check; MLP ≥95 % on digits; LSTM/GRU/BiLSTM ≥85 % on the series; MiniGPT memorizes text; GCN/SAGE/GAT ≥90 % node accuracy; AE/VAE compress digits |
| `test_reinforcement.py` | RL | GridWorld | Q-learning/SARSA reach the goal; PG & A2C returns improve; DQN runs stably |
| `test_semi_self_transfer.py` | Semi/Self/Transfer | binary digits with only 8–10 labels | self-training ≥90 % from 8 labels; co-training on split views; NT-Xent prefers aligned pairs; transfer builders freeze/split LRs correctly |
| `test_generative.py` | Generative AI | toy 2-D distributions | short GAN & DDPM runs stay finite and near the data |
| `test_probabilistic.py` | PGMs | sprinkler net, weather HMM, noisy image | Viterbi decodes; Baum-Welch raises likelihood; explaining-away holds; MRF denoises |

Design rules: no downloads, deterministic seeds, GPU-first with CPU fallback (`ML_BACKBONE_CPU=1` forces CPU), whole suite < 1 minute. `test_gpu.py` verifies CUDA placement and auto-skips without a GPU.
