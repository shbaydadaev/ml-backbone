"""CLIP mechanics in miniature: two encoders trained contrastively into a shared
space; zero-shot classification = nearest text embedding. Toy modalities:
'images' = 8-D vectors, 'texts' = 6-D vectors, with paired data. (torch)"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


def demo(steps=400, n_classes=3, per=60):
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        print("pip install torch"); return
    torch.manual_seed(0)
    # ground truth: each class c has an image prototype and a text prototype
    img_proto = torch.randn(n_classes, 8) * 2
    txt_proto = torch.randn(n_classes, 6) * 2
    y = torch.arange(n_classes).repeat_interleave(per)
    imgs = img_proto[y] + 0.4 * torch.randn(len(y), 8)
    txts = txt_proto[y] + 0.4 * torch.randn(len(y), 6)
    img_enc = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16))
    txt_enc = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16))
    logit_scale = nn.Parameter(torch.tensor(2.0))
    opt = torch.optim.Adam([*img_enc.parameters(), *txt_enc.parameters(), logit_scale], lr=1e-3)
    for s in range(steps):
        idx = torch.randperm(len(y))[:64]
        zi = F.normalize(img_enc(imgs[idx]), dim=1)
        zt = F.normalize(txt_enc(txts[idx]), dim=1)
        logits = logit_scale.exp() * zi @ zt.T                 # (64,64) similarity
        labels = torch.arange(64)                              # diagonal pairs match
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    # zero-shot: embed one canonical "text prompt" per class, classify images by cosine
    with torch.no_grad():
        class_emb = F.normalize(txt_enc(txt_proto), dim=1)
        zi = F.normalize(img_enc(imgs), dim=1)
        pred = (zi @ class_emb.T).argmax(1)
    accuracy = (pred == y).float().mean().item()
    print(f"zero-shot accuracy (no classifier ever trained): {accuracy:.3f}")
    return accuracy


if __name__ == "__main__":
    demo()
