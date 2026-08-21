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

## Architecture (diagrams)

```mermaid
flowchart LR
    subgraph "MLP (fnn/) — the atom of deep learning"
        X[x] --> H1[Linear + ReLU] --> H2[Linear + ReLU] --> O[Linear] --> SM[softmax] --> Y[p̂]
        Y -.backprop ∂L/∂W.-> H1
    end
```

```mermaid
flowchart LR
    subgraph "CNN (cnn/)"
        I[image 1×16×16] --> C1[Conv3×3 ×8 + ReLU] --> P1[MaxPool] --> C2[Conv3×3 ×16 + ReLU] --> P2[MaxPool] --> FL[Flatten] --> FC[Linear] --> CY[class]
    end
    subgraph "ResNet block"
        RX[x] --> CB[Conv-BN-ReLU-Conv-BN] --> ADD((+)) --> RO[ReLU]
        RX -->|skip connection| ADD
    end
```

```mermaid
flowchart LR
    subgraph "RNN family (rnn/) on a sequence x₁…x_T"
        X1[x₁] --> R1[cell] --> R2[cell] --> R3[cell] --> HN[h_T] --> HEAD[Linear head]
        X2[x₂] --> R2
        X3[x_T] --> R3
    end
    L[LSTM: gates i,f,o + cell state<br/>GRU: gates z,r merged<br/>BiLSTM: read both directions] -.variants.-> R2
```

```mermaid
flowchart TD
    subgraph "Transformer block (transformers/)"
        TX[tokens + positions] --> LN1[LayerNorm] --> MHA[Masked Multi-Head<br/>Self-Attention] --> A1((+)) --> LN2[LayerNorm] --> FF[FeedForward 4×] --> A2((+)) --> OUT[next block]
        TX --> A1
        A1 --> A2
    end
```

```mermaid
flowchart LR
    subgraph "GNN message passing (gnn/)"
        N1((v)) ---|edges A| N2((u₁)) & N3((u₂))
        N2 & N3 -->|aggregate neighbors| AGG[mean / sum / attention]
        AGG --> UPD["h_v' = σ(W·agg)"]
    end
    G[GCN: normalized adjacency<br/>GraphSAGE: sample + concat self<br/>GAT: learned attention weights] -.variants.-> AGG
```

```mermaid
flowchart LR
    subgraph "Autoencoder / VAE (autoencoders/)"
        AX[x] --> EN[encoder] --> Z[z bottleneck<br/>VAE: μ, σ + sample] --> DE[decoder] --> XR[x̂]
        Z -.VAE adds KL to N 0,1.-> Z
    end
```

## Reference papers
- Rumelhart, Hinton & Williams (1986), *Learning Representations by Back-propagating Errors*
- LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition* (LeNet, MNIST)
- He et al. (2016), *Deep Residual Learning for Image Recognition* (ResNet)
- Tan & Le (2019), *EfficientNet: Rethinking Model Scaling for CNNs*
- Dosovitskiy et al. (2021), *An Image is Worth 16×16 Words* (ViT)
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder-Decoder* (GRU)
- Vaswani et al. (2017), *Attention Is All You Need* (Transformer)
- Devlin et al. (2019), *BERT*; Radford et al. (2018/2019), *GPT/GPT-2*; Raffel et al. (2020), *T5*; Touvron et al. (2023), *LLaMA*
- Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*
- Hamilton, Ying & Leskovec (2017), *Inductive Representation Learning on Large Graphs (GraphSAGE)*
- Veličković et al. (2018), *Graph Attention Networks*
- Hinton & Salakhutdinov (2006), *Reducing the Dimensionality of Data with Neural Networks* (autoencoders)
- Kingma & Welling (2014), *Auto-Encoding Variational Bayes* (VAE)
