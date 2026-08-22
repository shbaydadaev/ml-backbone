"""SARSA (on-policy TD control): bootstraps from the action actually taken —
learns the value of the ε-greedy policy itself, so it prefers safer routes."""
import numpy as np

from reinforcement.gridworld import GridWorld, greedy_path


def train(episodes=500, alpha=0.2, gamma=0.95, eps=0.2, seed=0):
    env, rng = GridWorld(), np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    pick = lambda s: rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))
    for _ in range(episodes):
        s, done = env.reset(), False
        a = pick(s)
        while not done:
            s2, r, done = env.step(a)
            a2 = pick(s2)
            Q[s, a] += alpha * (r + gamma * (0 if done else Q[s2, a2]) - Q[s, a])
            s, a = s2, a2
    return Q


if __name__ == "__main__":
    Q = train()
    print("greedy path (compare with q_learning near the pit):",
          greedy_path(GridWorld(), Q))
