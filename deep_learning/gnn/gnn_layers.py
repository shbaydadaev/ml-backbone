"""GCN, GraphSAGE, GAT layers (dense-adjacency teaching versions, torch) +
node-classification demo on a two-community synthetic graph.

GCN:       H' = σ( D̂^{-1/2} Â D̂^{-1/2} H W ),  Â = A + I  (normalized neighbor mean)
GraphSAGE: H' = σ( [H ‖ mean(neighbors)] W )    (concat self with aggregate; inductive)
GAT:       H' = σ( Σ_j α_ij H_j W ),  α = softmax over learned attention scores
"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


class GCNLayer(nn.Module if torch else object):
    def __init__(self, i, o):
        super().__init__(); self.W = nn.Linear(i, o, bias=False)

    def forward(self, X, A):
        Ah = A + torch.eye(len(A))
        d = Ah.sum(1)
        norm = Ah / torch.sqrt(d[:, None] * d[None, :])
        return norm @ self.W(X)


class SAGELayer(nn.Module if torch else object):
    def __init__(self, i, o):
        super().__init__(); self.W = nn.Linear(2 * i, o)

    def forward(self, X, A):
        neigh = A @ X / A.sum(1, keepdim=True).clamp(min=1)
        return self.W(torch.cat([X, neigh], 1))


class GATLayer(nn.Module if torch else object):
    def __init__(self, i, o):
        super().__init__()
        self.W = nn.Linear(i, o, bias=False)
        self.a = nn.Linear(2 * o, 1, bias=False)

    def forward(self, X, A):
        H = self.W(X); n = len(H)
        pairs = torch.cat([H.repeat_interleave(n, 0), H.repeat(n, 1)], 1)
        e = F.leaky_relu(self.a(pairs)).view(n, n)
        e = e.masked_fill((A + torch.eye(n)) == 0, float("-inf"))
        return F.softmax(e, 1) @ H                     # attention-weighted aggregation


def two_communities(n=40, p_in=0.35, p_out=0.03, seed=0):
    from common.utils import seeded_generator
    g = seeded_generator(seed)
    y = torch.tensor([0] * (n // 2) + [1] * (n // 2))
    prob = torch.where(y[:, None] == y[None, :], p_in, p_out)
    A = (torch.rand(n, n, generator=g) < prob).float()
    A = torch.triu(A, 1); A = A + A.T
    X = torch.randn(n, 8, generator=g)                 # uninformative features: structure matters
    return X, A, y


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    from common.utils import use_gpu; use_gpu()
    X, A, y = two_communities()
    for name, Layer in (("GCN", GCNLayer), ("SAGE", SAGELayer), ("GAT", GATLayer)):
        torch.manual_seed(0)
        l1, l2 = Layer(8, 16), Layer(16, 2)
        opt = torch.optim.Adam(list(l1.parameters()) + list(l2.parameters()), lr=1e-2)
        for _ in range(150):
            out = l2(torch.relu(l1(X, A)), A)
            loss = F.cross_entropy(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
        acc = (out.argmax(1) == y).float().mean()
        print(f"{name:4s} node-classification accuracy: {acc:.3f} (learned from graph structure)")
