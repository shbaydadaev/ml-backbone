# Deep Learning

Stacked differentiable layers trained end-to-end by backpropagation.

| Family | Files | Inductive bias | Canonical use |
|---|---|---|---|
| FNN / MLP | `fnn/mlp_numpy.py` | none (fully connected) | tabular, heads on top of encoders |
| CNN | `cnn/simple_cnn.py`, `cnn/resnet_block.py`, `cnn/vit.py` | locality + translation equivariance | images (ResNet, EfficientNet); ViT trades bias for data |
| RNN | `rnn/rnn_variants.py` | sequential recurrence | pre-transformer text/time-series (LSTM, GRU, BiLSTM) |
| Transformers | `transformers/mini_transformer.py` | attention: content-based global mixing | everything (BERT, GPT, T5, LLaMA, ViT) |
| GNN | `gnn/gnn_layers.py` | permutation-invariant message passing | molecules, social/knowledge graphs (GCN, GraphSAGE, GAT) |
| Autoencoders | `autoencoders/autoencoder.py`, `autoencoders/vae.py` | bottleneck reconstruction | compression, denoising, generation (VAE), anomaly detection |

## Named models on the map — one-line IDs
- **ResNet**: skip connections y = F(x) + x fix vanishing gradients → 100+ layers.
- **EfficientNet**: compound scaling of depth/width/resolution found by NAS.
- **ViT**: image = sequence of 16×16 patches → standard Transformer encoder.
- **LSTM/GRU**: gated cells that protect long-range memory; GRU = cheaper 2-gate LSTM.
- **BiLSTM**: two LSTMs over both directions; for tagging/encoding, not generation.
- **BERT** (encoder, MLM) / **GPT** (decoder, next-token) / **T5** (enc-dec, text-to-text) / **LLaMA** (open decoder family: RMSNorm, RoPE, SwiGLU).
- **GCN**: mean-of-neighbors × weights; **GraphSAGE**: sample & aggregate (inductive); **GAT**: attention-weighted neighbors.
- **VAE**: encoder outputs a distribution q(z|x); ELBO = reconstruction − KL(q‖p).

## Interview questions
1. Derive backprop for a 2-layer MLP (the code in `fnn/` passes a numerical gradient check).
2. Why do residual connections help optimization? What do BatchNorm/LayerNorm each normalize over?
3. Attention: write scaled dot-product; why the √d_k? Why multi-head? Cost in sequence length?
4. Why did transformers displace RNNs? (parallel training, direct long-range paths)
5. VAE: why the reparameterization trick? What does β-VAE's β trade off?
6. GNN oversmoothing: what happens as layers grow?
