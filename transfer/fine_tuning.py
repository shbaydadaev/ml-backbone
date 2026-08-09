"""Fine-tuning with discriminative learning rates: small LR for the pretrained
backbone, larger LR for the fresh head — the standard recipe."""
try:
    import torch, torch.nn as nn
    from torchvision import models
except ImportError:
    torch = None


def build(num_classes=10, backbone_lr=1e-5, head_lr=1e-3):
    if torch is None:
        raise ImportError("pip install torch torchvision")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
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
