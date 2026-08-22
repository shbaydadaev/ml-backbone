# CvT-13 on MNIST

PyTorch implementation of **CvT (Convolutional vision Transformer)** with a complete training pipeline for the **MNIST handwritten digit classification** dataset.

CvT is a **hybrid CNN–Transformer architecture**. It introduces convolution into Vision Transformers in two main places:

1. **Convolutional Token Embedding** instead of fixed non-overlapping patch embedding.
2. **Convolutional Q/K/V Projection** inside multi-head self-attention.

This preserves useful convolutional inductive biases while retaining the global-context modeling capability of Transformers.

Paper: [CvT: Introducing Convolutions to Vision Transformers](https://arxiv.org/abs/2103.15808)  
Official reference implementation: [microsoft/CvT](https://github.com/microsoft/CvT)

---

## Project Structure

```text
project/
├── cvt.py                  # CvT model implementation
├── train_mnist_cvt.py      # MNIST training / validation / testing
├── README.md
├── data/                   # Created automatically after MNIST download
└── runs/
    └── cvt13_mnist/
        ├── best_cvt13_mnist.pt
        └── history.csv
```

---

## Architecture

The implementation contains three hierarchical CvT stages:

```text
Input Image
    │
    ▼
┌─────────────────────────────┐
│ Stage 1                     │
│ Convolutional Token Embed   │
│ Transformer Block × N1      │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Stage 2                     │
│ Convolutional Token Embed   │
│ Transformer Block × N2      │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Stage 3                     │
│ Convolutional Token Embed   │
│ + CLS Token                 │
│ Transformer Block × N3      │
└──────────────┬──────────────┘
               │
               ▼
          LayerNorm
               │
               ▼
          Linear Head
               │
               ▼
        Class Prediction
```

Inside each CvT Transformer block:

```text
Input Tokens
    │
    ▼
 LayerNorm
    │
    ├──────────────┬──────────────┐
    ▼              ▼              ▼
 Conv → Q       Conv → K       Conv → V
    │              │              │
    └──────────────┼──────────────┘
                   ▼
          Multi-Head Attention
                   │
                   ▼
              Residual Add
                   │
                   ▼
               LayerNorm
                   │
                   ▼
                  MLP
                   │
                   ▼
              Residual Add
```

The implementation does **not use positional embeddings**, consistent with the CvT design.

---

## CvT-13 Configuration

The MNIST experiment uses `cvt_13()` with the standard CvT-13 hierarchy:

| Stage | Embedding Dim | Heads | Blocks | Conv Token Kernel | Stride | CLS Token |
|------:|--------------:|------:|-------:|------------------:|-------:|:---------:|
| 1 | 64 | 1 | 1 | 7×7 | 4 | No |
| 2 | 192 | 3 | 2 | 3×3 | 2 | No |
| 3 | 384 | 6 | 10 | 3×3 | 2 | Yes |

For the standard attention projection:

- Q/K/V convolution kernel: `3×3`
- Query stride: `1`
- Key/value stride: `2`
- Projection method: depthwise convolution + BatchNorm

---

## MNIST Adaptation

MNIST differs from ImageNet in two important model-level properties:

- MNIST images have **1 grayscale channel** instead of 3 RGB channels.
- MNIST has **10 classes** instead of 1000 ImageNet classes.

Therefore the model is created as:

```python
from cvt import cvt_13

model = cvt_13(
    in_channels=1,
    num_classes=10,
)
```

No modification to the internal CvT architecture is required.

For a native `28×28` MNIST image, the approximate feature-map hierarchy is:

```text
Input        [B,   1, 28, 28]
    │
    ▼
Stage 1      [B,  64,  7,  7]
    │
    ▼
Stage 2      [B, 192,  4,  4]
    │
    ▼
Stage 3      [B, 384,  2,  2]
    │
    ▼
CLS feature  [B, 384]
    │
    ▼
Classifier   [B,  10]
```

---

## Requirements

Recommended:

- Python 3.10+
- PyTorch
- torchvision
- NumPy

Install dependencies:

```bash
pip install torch torchvision numpy
```

For GPU training, install the PyTorch build appropriate for your CUDA version from the official PyTorch installation instructions.

---

## Training

### Recommended: native MNIST resolution

```bash
python train_mnist_cvt.py \
    --image-size 28 \
    --epochs 10 \
    --batch-size 128
```

The shorter equivalent is:

```bash
python train_mnist_cvt.py --epochs 10 --batch-size 128
```

because `28` is the default image size.

### Train with augmentation

```bash
python train_mnist_cvt.py \
    --epochs 10 \
    --batch-size 128 \
    --augment
```

The augmentation applies a small random affine transformation during training.

### Resize MNIST to 224×224

```bash
python train_mnist_cvt.py \
    --image-size 224 \
    --epochs 10 \
    --batch-size 64
```

This produces the same spatial hierarchy normally used by CvT-13 on `224×224` images:

```text
[B,   1, 224, 224]
        ↓
[B,  64,  56,  56]
        ↓
[B, 192,  28,  28]
        ↓
[B, 384,  14,  14]
```

For MNIST, `28×28` is usually preferable because resizing to `224×224` increases computation without adding new image information.

---

## Training Configuration

Default training settings:

```text
Optimizer:       AdamW
Learning rate:   3e-4
Weight decay:    5e-2
Loss:            CrossEntropyLoss
Scheduler:       CosineAnnealingLR
Epochs:          10
Batch size:      128
Validation size: 5000
Random seed:     42
```

The original MNIST training split contains 60,000 images. The script divides it into:

```text
Training:   55,000
Validation:  5,000
Test:       10,000
```

The test set is kept separate and is evaluated only after training.

---

## Command-Line Arguments

```bash
python train_mnist_cvt.py --help
```

Available options:

| Argument | Default | Description |
|---|---:|---|
| `--data-dir` | `./data` | MNIST dataset directory |
| `--output-dir` | `./runs/cvt13_mnist` | Checkpoint and history directory |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `128` | Batch size |
| `--lr` | `3e-4` | Initial learning rate |
| `--weight-decay` | `5e-2` | AdamW weight decay |
| `--image-size` | `28` | Input size: `28` or `224` |
| `--val-size` | `5000` | Number of validation samples |
| `--num-workers` | `2` | DataLoader worker processes |
| `--seed` | `42` | Random seed |
| `--augment` | Off | Enable random affine augmentation |

Example with custom settings:

```bash
python train_mnist_cvt.py \
    --epochs 20 \
    --batch-size 64 \
    --lr 1e-4 \
    --weight-decay 0.01 \
    --augment
```

---

## Training Output

During training, the script prints metrics similar to:

```text
Device: cuda
Parameters: 19.xxM

CvT feature-map shapes:
  Stage 1: (2, 64, 7, 7)
  Stage 2: (2, 192, 4, 4)
  Stage 3: (2, 384, 2, 2)
  Final features: (2, 384)
  Logits:         (2, 10)

Epoch 01/10 | lr 3.00e-04 | train loss ... | train acc ... | val loss ... | val acc ...
...
```

After training, the model with the highest validation accuracy is loaded and evaluated on the MNIST test set.

---

## Saved Files

By default, training creates:

```text
runs/cvt13_mnist/
├── best_cvt13_mnist.pt
└── history.csv
```

### `best_cvt13_mnist.pt`

Contains:

```python
{
    "model_state_dict": ...,
    "optimizer_state_dict": ...,
    "epoch": ...,
    "best_val_acc": ...,
    "args": ...,
}
```

### `history.csv`

Contains one row per epoch:

```text
epoch,lr,train_loss,train_acc,val_loss,val_acc
```

This can be used later to plot learning curves.

---

## Loading a Trained Model

```python
import torch
from cvt import cvt_13

# Select the same device strategy used by your application.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = cvt_13(
    in_channels=1,
    num_classes=10,
).to(device)

checkpoint = torch.load(
    "runs/cvt13_mnist/best_cvt13_mnist.pt",
    map_location=device,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

---

## Inference Example

```python
import torch
from torchvision import datasets, transforms
from cvt import cvt_13

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MNIST_MEAN, MNIST_STD),
])

test_set = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform,
)

model = cvt_13(in_channels=1, num_classes=10).to(device)
checkpoint = torch.load(
    "./runs/cvt13_mnist/best_cvt13_mnist.pt",
    map_location=device,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

image, target = test_set[0]
image = image.unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(image)
    prediction = logits.argmax(dim=1).item()

print("Ground truth:", target)
print("Prediction:", prediction)
```

---

## Extracting CvT Features

The model can also be used as a feature extractor:

```python
features = model.forward_features(images)
print(features.shape)
```

For CvT-13:

```text
[B, 384]
```

To inspect the three hierarchical feature maps:

```python
features, stage_maps = model.forward_features(
    images,
    return_intermediates=True,
)

for i, feature_map in enumerate(stage_maps, start=1):
    print(f"Stage {i}: {feature_map.shape}")
```

---

## Other Included CvT Variants

`cvt.py` also includes:

```python
from cvt import cvt_13, cvt_21, cvt_w24
```

### CvT-13

```python
model = cvt_13(num_classes=10, in_channels=1)
```

### CvT-21

```python
model = cvt_21(num_classes=10, in_channels=1)
```

### CvT-W24

```python
model = cvt_w24(num_classes=10, in_channels=1)
```

For MNIST, CvT-13 is already very large relative to the complexity of the dataset. CvT-21 and especially CvT-W24 are generally unnecessary unless the goal is architectural experimentation.

---

## Why Use CvT for MNIST?

MNIST does not require a large architecture such as CvT to achieve high classification accuracy. A small CNN can solve the task much more efficiently.

Using CvT on MNIST is nevertheless useful for:

- learning how convolution and self-attention are combined;
- testing a CvT implementation on a simple dataset;
- studying hierarchical Transformer features;
- comparing CNN, ViT, and CvT architectures under the same classification task;
- experimenting with attention and convolutional projections before moving to larger datasets.

Therefore this project should primarily be considered an **architecture-learning and experimentation setup**, rather than an efficiency-optimized MNIST solution.

---

## Method Type

CvT can be described as:

> **A hierarchical hybrid convolutional Vision Transformer architecture for visual recognition.**

For this project, the complete learning setup is:

> **Supervised image classification using a hybrid CNN–Transformer architecture.**

The training process is:

```text
MNIST Image
     │
     ▼
    CvT
     │
     ▼
10-class logits
     │
     ▼
Cross-Entropy Loss
     │
     ▼
Backpropagation
     │
     ▼
AdamW Optimization
```

---

## References

1. Haiping Wu, Bin Xiao, Noel Codella, Mengchen Liu, Xiyang Dai, Lu Yuan, Lei Zhang. **CvT: Introducing Convolutions to Vision Transformers.** ICCV 2021.  
   https://arxiv.org/abs/2103.15808

2. Microsoft CvT reference implementation.  
   https://github.com/microsoft/CvT

3. MNIST handwritten digit dataset.  
   http://yann.lecun.com/exdb/mnist/

---

## License Note

This repository contains an independent PyTorch implementation inspired by the CvT paper and its publicly available reference architecture. Check the licenses of the original CvT repository, PyTorch, torchvision, and any datasets before redistributing or using the project in another software package.
