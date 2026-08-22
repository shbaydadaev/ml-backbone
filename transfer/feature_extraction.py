"""Feature extraction: frozen pretrained backbone as a fixed featurizer + new linear head.
Demo pattern with torchvision ResNet-18 (downloads weights on first run)."""
try:
    import torch
    import torch.nn as nn
    from torchvision import models
except ImportError:
    torch = None


def build(num_classes=10, pretrained=True, allow_random_fallback=False):
    """Build a frozen ResNet-18 backbone and trainable classification head.

    A failed pretrained-weight download raises by default. Freezing silently
    randomized features defeats feature extraction, so callers must explicitly
    opt into that fallback.
    """
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        raise ImportError("pip install torch torchvision")
    try:
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    except (OSError, RuntimeError) as exc:
        if not allow_random_fallback:
            raise RuntimeError(
                "pretrained ResNet-18 weights are unavailable; pass pretrained=False "
                "or allow_random_fallback=True explicitly"
            ) from exc
        print(f"[transfer] pretrained weights unavailable ({type(exc).__name__}); using random init")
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
