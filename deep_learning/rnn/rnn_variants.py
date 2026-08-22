"""LSTM / GRU / BiLSTM sequence classifiers (torch) on a toy task:
classify whether a noisy sequence's early tokens sum positive — requires memory."""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


class SeqClassifier(nn.Module if torch else object):
    def __init__(self, kind="lstm", hidden=32):
        super().__init__()
        bidir = kind == "bilstm"
        cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = cls(1, hidden, batch_first=True, bidirectional=bidir)
        self.head = nn.Linear(hidden * (2 if bidir else 1), 2)

    def forward(self, x):
        out, _ = self.rnn(x)                     # take final timestep's features
        return self.head(out[:, -1])


def make_data(n=512, T=30, seed=0):
    from common.utils import seeded_generator
    g = seeded_generator(seed)
    x = torch.randn(n, T, 1, generator=g)
    y = (x[:, :5, 0].sum(1) > 0).long()          # label depends on the FIRST 5 steps
    return x, y


if __name__ == "__main__":
    if torch is None:
        print("pip install torch"); raise SystemExit
    from common.utils import use_gpu; use_gpu()
    X, y = make_data()
    for kind in ("lstm", "gru", "bilstm"):
        torch.manual_seed(0)
        m = SeqClassifier(kind)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for _ in range(150):
            loss = nn.functional.cross_entropy(m(X), y)
            opt.zero_grad(); loss.backward(); opt.step()
        acc = (m(X).argmax(1) == y).float().mean()
        print(f"{kind:6s} accuracy={acc:.3f}  (gates carry early info across 30 steps)")
