"""Masked Language Modeling (BERT-style) on a toy character corpus:
mask 15% of tokens, predict them with a small Transformer encoder. (torch)"""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

TEXT = "the quick brown fox jumps over the lazy dog " * 40


def demo(steps=400, ctx=32, d=64):
    from common.utils import use_gpu; use_gpu()
    torch.manual_seed(0)
    chars = sorted(set(TEXT)); stoi = {c: i for i, c in enumerate(chars)}
    V, MASK = len(chars) + 1, len(chars)                 # extra id = [MASK]
    data = torch.tensor([stoi[c] for c in TEXT])
    emb = nn.Embedding(V, d)
    pos = nn.Parameter(torch.zeros(ctx, d))
    layer = nn.TransformerEncoderLayer(d, 4, 128, batch_first=True)
    encoder = nn.TransformerEncoder(layer, 2)
    head = nn.Linear(d, V)
    params = list(emb.parameters()) + [pos] + list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=3e-4)
    for t in range(steps):
        ix = torch.randint(0, len(data) - ctx, (16,))
        x = torch.stack([data[i:i + ctx] for i in ix])
        mask = torch.rand_like(x, dtype=torch.float) < 0.15
        xin = x.clone(); xin[mask] = MASK                # corrupt input
        logits = head(encoder(emb(xin) + pos))
        loss = nn.functional.cross_entropy(logits[mask], x[mask])   # predict only masked
        opt.zero_grad(); loss.backward(); opt.step()
        if t % 100 == 0:
            print(f"step {t:3d} masked-token loss {loss.item():.3f}")
    print("Loss falling = the encoder learned bidirectional context. That's BERT's pretraining.")


if __name__ == "__main__":
    demo() if torch else print("pip install torch")
