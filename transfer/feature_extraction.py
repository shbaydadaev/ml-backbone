"""Feature extraction: frozen pretrained backbone as a fixed featurizer + new linear head.
Demo pattern with torchvision ResNet-18 (downloads weights on first run)."""
try:
    import torch, torch.nn as nn
    from torchvision import models
except ImportError:
    torch = None


def build(num_classes=10, pretrained=True):
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        raise ImportError("pip install torch torchvision")
    try:
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    except Exception as e:                                     # offline: fall back to random init
        print(f"[transfer] pretrained weights unavailable ({type(e).__name__}); using random init")
        backbone = models.resnet18(weights=None)
    for p in backbone.parameters():
        p.requires_grad = False                      # freeze everything
    backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)  # new trainable head
    trainable = [p for p in backbone.parameters() if p.requires_grad]
    return backbone, torch.optim.Adam(trainable, lr=1e-3)


if __name__ == "__main__":
    try:
        model, opt = build()
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"trainable params: {n:,} (head only) out of "
              f"{sum(p.numel() for p in model.parameters()):,}")
    except ImportError as e:
        print(e)
