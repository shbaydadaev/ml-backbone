"""Vision Transformer (ViT), minimal: image -> patches -> linear embed -> [CLS] +
positional embeddings -> Transformer encoder -> classify from [CLS]."""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class TinyViT(nn.Module if torch else object):
    def __init__(self, img=16, patch=4, d=64, heads=4, depth=2, classes=2):
        super().__init__()
        n = (img // patch) ** 2
        self.patch = patch
        self.embed = nn.Linear(patch * patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.head = nn.Linear(d, classes)

    def forward(self, x):                                     # x: (B, 1, H, W)
        B = x.shape[0]; p = self.patch
        patches = x.unfold(2, p, p).unfold(3, p, p).reshape(B, -1, p * p)
        tok = torch.cat([self.cls.expand(B, -1, -1), self.embed(patches)], 1) + self.pos
        return self.head(self.encoder(tok)[:, 0])             # classify from [CLS]


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    from deep_learning.cnn.simple_cnn import make_data
    torch.manual_seed(0)
    from common.utils import use_gpu; use_gpu()
    X, y = make_data()
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(60):
        loss = nn.functional.cross_entropy(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print("ViT train accuracy:", (model(X).argmax(1) == y).float().mean().item())
