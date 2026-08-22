"""Tabular Q-Learning (off-policy TD control)."""
import numpy as np

from reinforcement.gridworld import GridWorld, greedy_path


def train(episodes=500, alpha=0.2, gamma=0.95, eps=0.2, seed=0):
    env, rng = GridWorld(), np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        s, done, G = env.reset(), False, 0.0
        while not done:
            a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            # off-policy: bootstrap from the BEST next action, not the one we'll take
            Q[s, a] += alpha * (r + gamma * (0 if done else Q[s2].max()) - Q[s, a])
            s, G = s2, G + r
        returns.append(G)
    return Q, returns


if __name__ == "__main__":
    Q, R = train()
    print(f"avg return first 50 eps: {np.mean(R[:50]):.2f}  last 50: {np.mean(R[-50:]):.2f}")
    print("greedy path:", greedy_path(GridWorld(), Q))
