"""Advantage Actor-Critic (A2C, single worker): actor π(a|s) updated with
advantage A = r + γV(s') − V(s) computed by the critic V. (requires torch)
PPO adds ratio clipping on top of exactly this structure; DDPG swaps the
stochastic actor for a deterministic one over continuous actions."""
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

from reinforcement.gridworld import GridWorld


def train(episodes=800, gamma=0.95, lr=3e-3):
    from common.utils import use_gpu; use_gpu()
    if torch is None:
        print("pip install torch to run A2C"); return
    env = GridWorld()
    S, A = env.n_states, env.n_actions
    actor = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, A))
    critic = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr)
    onehot = lambda s: torch.eye(S)[s]
    hist = []
    for _ in range(episodes):
        s, done, G, steps = env.reset(), False, 0.0, 0
        while not done and steps < 60:
            x = onehot(s)
            logits = actor(x)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            s2, r, done = env.step(int(a))
            with torch.no_grad():
                v2 = 0.0 if done else critic(onehot(s2)).item()
            v = critic(x)
            adv = r + gamma * v2 - v.item()
            actor_loss = -dist.log_prob(a) * adv - 0.01 * dist.entropy()   # entropy bonus
            critic_loss = (r + gamma * v2 - v) ** 2
            opt.zero_grad(); (actor_loss + critic_loss).backward(); opt.step()
            s, G, steps = s2, G + r, steps + 1
        hist.append(G)
    print(f"A2C avg return last 100 eps: {np.mean(hist[-100:]):.2f}")
    return actor, hist


if __name__ == "__main__":
    train()
