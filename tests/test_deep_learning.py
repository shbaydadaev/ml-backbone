"""Deep learning branch: MLP on mini-MNIST, CNN, RNNs on time series,
Transformer, GNN, Autoencoder/VAE."""
import numpy as np, torch, torch.nn as nn
from conftest import accuracy
from deep_learning.fnn.mlp_numpy import MLP, grad_check
from deep_learning.cnn.simple_cnn import SimpleCNN, make_data as cnn_data
from deep_learning.cnn.resnet_block import ResidualBlock
from deep_learning.cnn.vit import TinyViT
from deep_learning.rnn.rnn_variants import SeqClassifier
from deep_learning.transformers.mini_transformer import MiniGPT
from deep_learning.gnn.gnn_layers import GCNLayer, SAGELayer, GATLayer, two_communities
from deep_learning.autoencoders.autoencoder import Autoencoder
from deep_learning.autoencoders.vae import VAE, loss_fn


def test_mlp_gradient_check_and_digits(digits_multiclass):
    Xtr, ytr, Xte, yte = digits_multiclass
    net = MLP([64, 32, 4], seed=0)
    assert grad_check(net, Xtr[:16], ytr[:16]) < 1e-4          # backprop is correct
    for _ in range(300):
        net.loss(Xtr, ytr); gW, gb = net.backward(ytr); net.step(gW, gb, lr=0.5)
    assert accuracy(yte, net.forward(Xte).argmax(1)) > 0.95

def _train_torch(model, X, y, epochs=60, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad(); loss = nn.functional.cross_entropy(model(X), y)
        loss.backward(); opt.step()
    return model

def test_cnn_on_bars():
    torch.manual_seed(0)
    X, y = cnn_data(256)
    m = _train_torch(SimpleCNN(), X, y, epochs=40)
    assert (m(X).argmax(1) == y).float().mean() > 0.95

def test_resnet_block_preserves_shape_and_vit_runs(digits):
    x = torch.randn(4, 8, 16, 16)
    assert ResidualBlock(8).forward(x).shape == x.shape
    Xd = torch.tensor(digits[0][:8], dtype=torch.float32).reshape(-1, 1, 8, 8)
    try:
        out = TinyViT()(Xd)
    except Exception:
        out = TinyViT()(torch.randn(4, 1, 16, 16))             # whatever its native size
    assert out.dim() == 2

def test_rnn_variants_on_sine(sine_series):
    Xw, _, ycls = sine_series
    X = torch.tensor(Xw[:600, :, None], dtype=torch.float32)
    y = torch.tensor(ycls[:600])
    for kind in ("lstm", "gru", "bilstm"):
        torch.manual_seed(0)
        m = _train_torch(SeqClassifier(kind, hidden=16), X, y, epochs=30, lr=5e-3)
        assert (m(X).argmax(1) == y).float().mean() > 0.85, kind

def test_minigpt_memorizes_tiny_text():
    text = "hello world. " * 20
    chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text])
    torch.manual_seed(0)
    m = MiniGPT(vocab=len(chars), ctx=32, d=64, heads=4, depth=2)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    x, y = ids[:-1][None, :32], ids[1:][None, :32]
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x).reshape(-1, len(chars)), y.reshape(-1))
        loss.backward(); opt.step()
    assert loss.item() < 0.5                                    # overfits tiny corpus

def test_gnn_layers_on_two_communities():
    X, A, y = two_communities()
    X, A, y = map(lambda t: torch.tensor(np.asarray(t), dtype=torch.float32), (X, A, y))
    y = y.long()
    for Layer in (GCNLayer, SAGELayer, GATLayer):
        torch.manual_seed(0)
        l1, l2 = Layer(X.shape[1], 16), Layer(16, 2)
        params = list(l1.parameters()) + list(l2.parameters())
        opt = torch.optim.Adam(params, lr=1e-2)
        for _ in range(120):
            opt.zero_grad()
            out = l2(torch.relu(l1(X, A)), A)
            loss = nn.functional.cross_entropy(out, y)
            loss.backward(); opt.step()
        assert (out.argmax(1) == y).float().mean() > 0.9, Layer.__name__

def test_autoencoder_and_vae_compress_digits(digits):
    X = torch.tensor(digits[0][:512], dtype=torch.float32)
    torch.manual_seed(0)
    ae = Autoencoder(d_in=64, d_z=8)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad(); xr = ae(X)
        xr = xr[0] if isinstance(xr, tuple) else xr
        loss = nn.functional.mse_loss(xr, X); loss.backward(); opt.step()
    assert loss.item() < 0.02
    vae = VAE(d_in=64, d_z=8)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad(); xr, mu, lv = vae(X)
        l = loss_fn(X, xr, mu, lv); l.backward(); opt.step()
    assert nn.functional.mse_loss(xr, X).item() < 0.12   # KL term trades off reconstruction
