"""DQN: Q-learning with a neural network, experience replay, and a target network.
Runs on GridWorld with one-hot states (requires torch)."""
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

from reinforcement.gridworld import GridWorld


def train(episodes=300, gamma=0.95, eps=0.2, lr=1e-3, batch=64, buf_size=5000, sync=200):
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        print("pip install torch to run DQN"); return None
    env = GridWorld()
    S, A = env.n_states, env.n_actions
    net = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, A))
    target = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, A))
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    onehot = lambda s: torch.eye(S)[s]
    buf, step, rng = [], 0, np.random.default_rng(0)
    returns = []
    for _ in range(episodes):
        s, done, G = env.reset(), False, 0.0
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(A))
            else:
                with torch.no_grad():
                    a = int(net(onehot(s)).argmax())
            s2, r, done = env.step(a)
            buf.append((s, a, r, s2, done)); buf = buf[-buf_size:]
            s, G, step = s2, G + r, step + 1
            if len(buf) >= batch:
                idx = rng.choice(len(buf), batch, replace=False)
                bs, ba, br, bs2, bd = zip(*[buf[i] for i in idx])
                q = net(torch.eye(S)[list(bs)])[range(batch), list(ba)]
                with torch.no_grad():                          # target net = stable bootstrap
                    q2 = target(torch.eye(S)[list(bs2)]).max(1).values
                    tgt = torch.tensor(br, dtype=torch.float32) + \
                          gamma * q2 * (1 - torch.tensor(bd, dtype=torch.float32))
                loss = nn.functional.mse_loss(q, tgt)
                opt.zero_grad(); loss.backward(); opt.step()
            if step % sync == 0:
                target.load_state_dict(net.state_dict())
        returns.append(G)
    print(f"DQN avg return last 50 eps: {np.mean(returns[-50:]):.2f}")
    return net, returns


if __name__ == "__main__":
    train()
