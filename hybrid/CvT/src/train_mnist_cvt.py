"""Train CvT-13 on MNIST.

Uses the CvT implementation in cvt.py.

Examples
--------
# Native MNIST resolution (fastest/recommended for a first test)
python train_mnist_cvt.py --epochs 10 --batch-size 128

# Upsample to the original CvT ImageNet input size
python train_mnist_cvt.py --image-size 224 --epochs 10 --batch-size 64
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from cvt import cvt_13


MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CvT-13 on MNIST")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./runs/cvt13_mnist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--image-size", type=int, default=28, choices=[28, 224])
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transform(image_size: int, augment: bool) -> transforms.Compose:
    ops: list[object] = []

    if image_size != 28:
        ops.append(transforms.Resize((image_size, image_size)))

    if augment:
        ops.append(
            transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.95, 1.05),
            )
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )
    return transforms.Compose(ops)


def make_loaders(args: argparse.Namespace):
    train_transform = build_transform(args.image_size, args.augment)
    eval_transform = build_transform(args.image_size, augment=False)

    # Two dataset objects are used so train augmentation does not leak into validation.
    full_train_aug = datasets.MNIST(
        root=args.data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )
    full_train_eval = datasets.MNIST(
        root=args.data_dir,
        train=True,
        download=False,
        transform=eval_transform,
    )
    test_set = datasets.MNIST(
        root=args.data_dir,
        train=False,
        download=True,
        transform=eval_transform,
    )

    n_total = len(full_train_aug)
    n_val = args.val_size
    n_train = n_total - n_val
    if n_train <= 0:
        raise ValueError("--val-size must be smaller than the MNIST training set")

    generator = torch.Generator().manual_seed(args.seed)
    train_subset, val_subset_aug = random_split(
        full_train_aug, [n_train, n_val], generator=generator
    )

    # Reuse exactly the same validation indices but with the evaluation transform.
    val_subset = torch.utils.data.Subset(full_train_eval, val_subset_aug.indices)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_subset, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> int:
    return int((logits.argmax(dim=1) == targets).sum().item())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += accuracy_from_logits(logits, targets)
        total_samples += batch_size

    return total_loss / total_samples, 100.0 * total_correct / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += accuracy_from_logits(logits, targets)
        total_samples += batch_size

    return total_loss / total_samples, 100.0 * total_correct / total_samples


def show_shapes(model: nn.Module, image_size: int, device: torch.device) -> None:
    model.eval()
    x = torch.randn(2, 1, image_size, image_size, device=device)
    with torch.no_grad():
        features, maps = model.forward_features(x, return_intermediates=True)
        logits = model.head(features)

    print("CvT feature-map shapes:")
    for i, fmap in enumerate(maps, start=1):
        print(f"  Stage {i}: {tuple(fmap.shape)}")
    print(f"  Final features: {tuple(features.shape)}")
    print(f"  Logits:         {tuple(logits.shape)}")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_cvt13_mnist.pt"
    history_path = output_dir / "history.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = make_loaders(args)

    # MNIST differs from ImageNet in only two required model-level settings:
    #   1 input channel instead of RGB's 3 channels
    #   10 output classes instead of 1000 ImageNet classes
    model = cvt_13(num_classes=10, in_channels=1).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {parameter_count / 1e6:.2f}M")
    show_shapes(model, args.image_size, device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    best_val_acc = -1.0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"lr {current_lr:.2e} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.2f}% | "
            f"val loss {val_loss:.4f}, acc {val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                    "args": vars(args),
                },
                checkpoint_path,
            )

        scheduler.step()

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print("\nBest validation accuracy: " f"{checkpoint['best_val_acc']:.2f}%")
    print(f"Final MNIST test loss:     {test_loss:.4f}")
    print(f"Final MNIST test accuracy: {test_acc:.2f}%")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"History CSV:    {history_path}")


if __name__ == "__main__":
    main()