# Deep-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## Feedforward MLP

Implementation: [mlp_numpy.py](../../deep_learning/fnn/mlp_numpy.py)

Reference anchor: [Deep Learning Book, feedforward networks](https://www.deeplearningbook.org/contents/mlp.html)

```mermaid
flowchart TD
    X["Input features"] --> H1["Linear layer plus ReLU"]
    H1 --> HN["More hidden linear-ReLU layers"]
    HN --> L["Output logits"]
    L --> S["Softmax probabilities"]
    S --> C["Cross-entropy loss"]
    C --> B["Backpropagate through layers"]
    B --> U["Update weights and biases"]
    U -. next training step .-> X
```

## Simple convolutional neural network

Implementation: [simple_cnn.py](../../deep_learning/cnn/simple_cnn.py)

Reference anchor: [LeCun et al., gradient-based document recognition](https://doi.org/10.1109/5.726791)

```mermaid
flowchart TD
    I["Image: 1 x 16 x 16"] --> C1["Conv 3x3: 1 to 8"]
    C1 --> R1["ReLU"]
    R1 --> P1["MaxPool: 16 to 8"]
    P1 --> C2["Conv 3x3: 8 to 16"]
    C2 --> R2["ReLU"]
    R2 --> P2["MaxPool: 8 to 4"]
    P2 --> F["Flatten 16 x 4 x 4"]
    F --> H["Linear classifier"]
    H --> Y["Two class logits"]
```

## Residual block

Implementation: [resnet_block.py](../../deep_learning/cnn/resnet_block.py)

Reference anchor: [He et al., Deep Residual Learning](https://arxiv.org/abs/1512.03385)

```mermaid
flowchart TD
    X["Input x"] --> C1["Conv 3x3"]
    C1 --> B1["BatchNorm plus ReLU"]
    B1 --> C2["Conv 3x3"]
    C2 --> B2["BatchNorm"]
    X --> A["Elementwise add"]
    B2 --> A
    A --> R["ReLU"]
    R --> O["Output F(x)+x"]
```

## Tiny Vision Transformer

Implementation: [vit.py](../../deep_learning/cnn/vit.py)

Reference anchor: [Dosovitskiy et al., Vision Transformer](https://arxiv.org/abs/2010.11929)

```mermaid
flowchart TD
    I["Input image"] --> P["Non-overlapping patch extraction"]
    P --> F["Flatten each patch"]
    F --> E["Linear patch embedding"]
    E --> C["Prepend CLS token"]
    C --> O["Add learned positions"]
    O --> T["Transformer encoder blocks"]
    T --> S["Select final CLS representation"]
    S --> H["Linear classification head"]
    H --> Y["Class logits"]
```

## Sequence classifier with LSTM, GRU, and BiLSTM

Implementation: [rnn_variants.py](../../deep_learning/rnn/rnn_variants.py)

Reference anchors: [PyTorch recurrent layers](https://docs.pytorch.org/docs/stable/nn.html#recurrent-layers), [Hochreiter and Schmidhuber, LSTM](https://doi.org/10.1162/neco.1997.9.8.1735)

```mermaid
flowchart TD
    X["Sequence x_1 ... x_T"] --> K{"Configured variant"}
    K -->|LSTM| L["Input, forget, output gates plus cell state"]
    K -->|GRU| G["Reset and update gates"]
    K -->|BiLSTM| B["Forward LSTM and backward LSTM"]
    L --> F["Final-timestep representation"]
    G --> F
    B --> C["Concatenated bidirectional representation"]
    C --> F
    F --> H["Linear head"]
    H --> Y["Sequence class logits"]
```

## Mini GPT-style Transformer

Implementation: [mini_transformer.py](../../deep_learning/transformers/mini_transformer.py)

Reference anchor: [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762)

```mermaid
flowchart TD
    I["Token IDs"] --> E["Token embedding plus position embedding"]
    E --> N1["Pre-LayerNorm"]
    N1 --> Q["Linear Q, K, V and split heads"]
    Q --> A["Scaled dot-product attention"]
    A --> M["Apply causal mask and softmax"]
    M --> O["Merge heads and output projection"]
    O --> R1["Attention residual add"]
    E --> R1
    R1 --> N2["Pre-LayerNorm"]
    N2 --> F["MLP: d to 4d to d"]
    F --> R2["MLP residual add"]
    R1 --> R2
    R2 -. repeated blocks .-> N1
    R2 --> LN["Final LayerNorm"]
    LN --> H["Vocabulary logits"]
    H --> S["Next-token sampling"]
```

## GCN, GraphSAGE, and GAT layers

Implementation: [gnn_layers.py](../../deep_learning/gnn/gnn_layers.py)

Reference anchors: [GCN](https://arxiv.org/abs/1609.02907), [GraphSAGE](https://arxiv.org/abs/1706.02216), [GAT](https://arxiv.org/abs/1710.10903)

```mermaid
flowchart TD
    D["Node features X and adjacency A"] --> K{"Layer type"}
    K -->|GCN| G1["Add self-loops and normalize adjacency"]
    G1 --> G2["Normalized neighbor sum times W"]
    K -->|GraphSAGE| S1["Mean of neighbor features"]
    S1 --> S2["Concatenate self and neighbor mean, then W"]
    K -->|GAT| A1["Project node features"]
    A1 --> A2["Masked pairwise attention scores"]
    A2 --> A3["Softmax-weighted neighbor sum"]
    G2 --> H["Updated node features"]
    S2 --> H
    A3 --> H
    H --> L["Second graph layer and node logits"]
    L --> Y["Node classification"]
```

## Autoencoder

Implementation: [autoencoder.py](../../deep_learning/autoencoders/autoencoder.py)

Reference anchor: [Deep Learning Book, autoencoders](https://www.deeplearningbook.org/contents/autoencoders.html)

```mermaid
flowchart TD
    X["Input vector x"] --> E1["Linear: d_in to 32"]
    E1 --> R1["ReLU"]
    R1 --> Z["Linear bottleneck z"]
    Z --> D1["Linear: z to 32"]
    D1 --> R2["ReLU"]
    R2 --> O["Linear reconstruction x_hat"]
    O --> L["Reconstruction MSE against x"]
    L -. backpropagation .-> E1
    O --> A["Optional anomaly score: reconstruction error"]
```

## Variational autoencoder

Implementation: [vae.py](../../deep_learning/autoencoders/vae.py)

Reference anchor: [Kingma and Welling, Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)

```mermaid
flowchart TD
    X["Input x"] --> E["Encoder: Linear plus ReLU"]
    E --> M["Mean mu"]
    E --> V["Log variance"]
    N["Noise epsilon from standard normal"] --> R["Reparameterize z = mu + sigma epsilon"]
    M --> R
    V --> R
    R --> D["Decoder"]
    D --> O["Reconstruction x_hat"]
    O --> RL["Reconstruction loss"]
    X --> RL
    M --> KL["KL divergence to standard normal"]
    V --> KL
    RL --> L["Total loss: reconstruction plus beta KL"]
    KL --> L
    P["Prior sample z"] --> D
```
