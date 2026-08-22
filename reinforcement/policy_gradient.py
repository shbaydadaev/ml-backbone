"""REINFORCE (Monte-Carlo policy gradient) with a softmax tabular policy.
∇J = E[ (G_t − b) ∇ log π(a_t|s_t) ];  baseline b reduces variance, keeps it unbiased."""
import numpy as np

from reinforcement.gridworld import GridWorld


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def train(episodes=2000, gamma=0.95, lr=0.05, seed=0):
    env, rng = GridWorld(), np.random.default_rng(seed)
    theta = np.zeros((env.n_states, env.n_actions))            # policy logits
    hist = []
    for _ in range(episodes):
        s, done, traj = env.reset(), False, []
        while not done and len(traj) < 60:
            p = softmax(theta[s])
            a = rng.choice(4, p=p)
            s2, r, done = env.step(a)
            traj.append((s, a, r))
            s = s2
        G, returns = 0.0, []
        for (_, _, r) in reversed(traj):                       # discounted returns
            G = r + gamma * G
            returns.append(G)
        returns = np.array(returns[::-1])
        # normalize advantages: unbiased-ish, hugely reduces gradient variance
        adv = (returns - returns.mean()) / (returns.std() + 1e-8)
        for (s, a, _), G in zip(traj, adv):
            p = softmax(theta[s])
            grad_log = -p; grad_log[a] += 1                    # ∇ log softmax
            theta[s] += lr * G * grad_log
        hist.append(sum(r for *_, r in traj))
    return theta, hist


if __name__ == "__main__":
    theta, hist = train()
    print(f"avg return first 100: {np.mean(hist[:100]):.2f}  last 100: {np.mean(hist[-100:]):.2f}")
