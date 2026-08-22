"""Semi-supervised, self-supervised, transfer learning branches."""
import numpy as np
import pytest
import torch
from conftest import accuracy

from self_supervised import byol, masked_lm
from self_supervised.contrastive_simclr import nt_xent
from semi_supervised.co_training import co_train
from semi_supervised.self_training import self_train
from supervised.classification.logistic_regression import LogisticRegression
from transfer import feature_extraction, fine_tuning


def test_self_training_beats_supervised_baseline(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    lab = np.arange(8)                                  # only 8 labels!
    unlab = np.arange(8, len(ytr))
    base = LogisticRegression(n_iters=800).fit(Xtr[lab], ytr[lab])
    st = self_train(Xtr[lab], ytr[lab], Xtr[unlab], threshold=0.95)
    a0 = accuracy(yte, base.predict(Xte)); a1 = accuracy(yte, st.predict(Xte))
    assert a1 >= a0 - 0.02 and a1 > 0.9                 # unlabeled data helps (or ties)

def test_co_training_runs_on_split_views(digits_binary):
    Xtr, ytr, Xte, yte = digits_binary
    X1, X2 = Xtr[:, :32], Xtr[:, 32:]                   # two feature views
    lab, unlab = np.arange(10), np.arange(10, len(ytr))
    m = co_train(X1[lab], X2[lab], ytr[lab], X1[unlab], X2[unlab], per_round=15, rounds=4)
    m1, m2 = m if isinstance(m, tuple) else (m, None)
    pred = (m1.predict_proba(Xte[:, :32]) +
            (m2.predict_proba(Xte[:, 32:]) if m2 else 0)) / (2 if m2 else 1)
    assert accuracy(yte, (pred >= 0.5).astype(int)) > 0.85

def test_nt_xent_prefers_aligned_pairs():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(32, 16), dim=1)
    aligned = nt_xent(z, z + 0.01 * torch.randn(32, 16))
    random = nt_xent(z, torch.nn.functional.normalize(torch.randn(32, 16), dim=1))
    assert aligned.item() < random.item()

def test_byol_and_mlm_demos_run():
    byol.demo(steps=30, n=32, d=8)
    masked_lm.demo(steps=30)

def test_transfer_builders_and_lr_groups():
    # pretrained=False -> same wiring, no weight download (offline-safe)
    m, opt = fine_tuning.build(num_classes=4, pretrained=False)
    lrs = sorted(g["lr"] for g in opt.param_groups)
    assert len(lrs) == 2 and lrs[0] < lrs[1]            # backbone lr << head lr
    model, _ = feature_extraction.build(num_classes=4, pretrained=False)
    frozen = [p for p in model.parameters() if not p.requires_grad]
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(frozen) > 0 and len(trainable) > 0       # frozen backbone + live head
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 4)


def test_transfer_pretrained_failure_requires_explicit_fallback(monkeypatch):
    original = feature_extraction.models.resnet18

    def offline_resnet18(*, weights):
        if weights is not None:
            raise OSError("offline")
        return original(weights=None)

    monkeypatch.setattr(feature_extraction.models, "resnet18", offline_resnet18)
    with pytest.raises(RuntimeError, match="pretrained ResNet-18 weights"):
        feature_extraction.build(pretrained=True)
    model, _ = feature_extraction.build(pretrained=True, allow_random_fallback=True)
    assert model.fc.out_features == 10

    with pytest.raises(RuntimeError, match="pretrained ResNet-18 weights"):
        fine_tuning.build(pretrained=True)
