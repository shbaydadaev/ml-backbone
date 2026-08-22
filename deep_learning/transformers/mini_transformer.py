"""Mini GPT-style Transformer from scratch (torch): scaled dot-product attention,
multi-head, causal mask, pre-LayerNorm blocks. Trains a char-level LM and samples.

Family notes:
  BERT  = this encoder-style stack, bidirectional, MLM objective (see self_supervised/masked_lm.py)
  GPT   = exactly this file: decoder-only, causal mask, next-token prediction
  T5    = encoder-decoder with cross-attention; every task cast as text-to-text
  LLaMA = this + RMSNorm instead of LayerNorm, RoPE instead of learned positions, SwiGLU MLP
"""
import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


class MultiHeadAttention(nn.Module if torch else object):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        split = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)   # (B,h,T,dk)
        q, k, v = map(split, (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)              # scaled dot-product
        mask = torch.triu(torch.ones(T, T, device=x.device), 1).bool()
        att = att.masked_fill(mask, float("-inf"))                        # causal: no peeking
        y = F.softmax(att, -1) @ v
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module if torch else object):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))            # pre-norm residual
        return x + self.mlp(self.ln2(x))


class MiniGPT(nn.Module if torch else object):
    def __init__(self, vocab, ctx=64, d=96, heads=4, depth=3):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(depth)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        return self.head(self.ln(self.blocks(x)))

    @torch.no_grad()
    def sample(self, idx, n, temp=1.0):
        for _ in range(n):
            logits = self(idx[:, -self.ctx:])[:, -1] / temp
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
        return idx


TEXT = ("to be or not to be that is the question whether tis nobler in the mind "
        "to suffer the slings and arrows of outrageous fortune ") * 20

if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    torch.manual_seed(0)
    from common.utils import use_gpu; use_gpu()
    chars = sorted(set(TEXT)); stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in TEXT])
    model = MiniGPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(400):
        ix = torch.randint(0, len(data) - model.ctx - 1, (16,))
        x = torch.stack([data[i:i + model.ctx] for i in ix])
        y = torch.stack([data[i + 1:i + model.ctx + 1] for i in ix])
        loss = F.cross_entropy(model(x).reshape(-1, len(chars)), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            print(f"step {step:3d} loss {loss.item():.3f}")
    out = model.sample(torch.tensor([[stoi['t']]]), 80)[0]
    print("sample:", "".join(chars[i] for i in out))
