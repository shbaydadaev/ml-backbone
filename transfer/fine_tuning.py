"""Fine-tuning with discriminative learning rates: small LR for the pretrained
backbone, larger LR for the fresh head — the standard recipe."""
try:
    import torch
    import torch.nn as nn
    from torchvision import models
except ImportError:
    torch = None


def build(num_classes=10, backbone_lr=1e-5, head_lr=1e-3, pretrained=True,
          allow_random_fallback=False):
    """Build ResNet-18 parameter groups for discriminative fine-tuning."""
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        raise ImportError("pip install torch torchvision")
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    except (OSError, RuntimeError) as exc:
        if not allow_random_fallback:
            raise RuntimeError(
                "pretrained ResNet-18 weights are unavailable; pass pretrained=False "
                "or allow_random_fallback=True explicitly"
            ) from exc
        print(f"[transfer] pretrained weights unavailable ({type(exc).__name__}); using random init")
        model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.startswith("fc")],
         "lr": backbone_lr},                          # gentle updates: keep pretrained knowledge
        {"params": model.fc.parameters(), "lr": head_lr},
    ])
    return model, opt


if __name__ == "__main__":
    try:
        model, opt = build()
        print("param groups (lr):", [g["lr"] for g in opt.param_groups])
        print("Training loop: standard cross-entropy; consider unfreezing gradually.")
    except ImportError as e:
        print(e)
