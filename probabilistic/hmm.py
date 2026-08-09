"""Hidden Markov Model: forward, backward, Viterbi, and Baum-Welch (EM).
Demo: hidden weather {Sunny, Rainy} emits observed activities {walk, shop, clean}."""
import numpy as np


class HMM:
    def __init__(self, pi, A, B):
        self.pi, self.A, self.B = map(np.asarray, (pi, A, B))   # init, transition, emission

    def forward(self, obs):
        T, K = len(obs), len(self.pi)
        a = np.zeros((T, K))
        a[0] = self.pi * self.B[:, obs[0]]
        for t in range(1, T):
            a[t] = (a[t - 1] @ self.A) * self.B[:, obs[t]]
        return a                                                # P(obs) = a[-1].sum()

    def backward(self, obs):
        T, K = len(obs), len(self.pi)
        b = np.zeros((T, K)); b[-1] = 1
        for t in range(T - 2, -1, -1):
            b[t] = self.A @ (self.B[:, obs[t + 1]] * b[t + 1])
        return b

    def viterbi(self, obs):
        T, K = len(obs), len(self.pi)
        d = np.log(self.pi + 1e-12) + np.log(self.B[:, obs[0]] + 1e-12)
        back = np.zeros((T, K), int)
        for t in range(1, T):
            scores = d[:, None] + np.log(self.A + 1e-12)
            back[t] = scores.argmax(0)
            d = scores.max(0) + np.log(self.B[:, obs[t]] + 1e-12)
        path = [int(d.argmax())]
        for t in range(T - 1, 0, -1):
            path.append(back[t, path[-1]])
        return path[::-1]

    def baum_welch(self, obs, n_iters=30):
        obs = np.asarray(obs)
        T, K = len(obs), len(self.pi)
        for _ in range(n_iters):
            a, b = self.forward(obs), self.backward(obs)
            gamma = a * b / (a * b).sum(1, keepdims=True)               # P(z_t | obs)
            xi = np.zeros((T - 1, K, K))
            for t in range(T - 1):
                x = a[t][:, None] * self.A * self.B[:, obs[t + 1]] * b[t + 1]
                xi[t] = x / x.sum()
            self.pi = gamma[0]
            self.A = xi.sum(0) / gamma[:-1].sum(0)[:, None]
            for k in range(self.B.shape[1]):
                self.B[:, k] = gamma[obs == k].sum(0) / gamma.sum(0)
        return self


if __name__ == "__main__":
    # states: 0=Sunny 1=Rainy; obs: 0=walk 1=shop 2=clean
    hmm = HMM(pi=[0.6, 0.4],
              A=[[0.7, 0.3], [0.4, 0.6]],
              B=[[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]])
    obs = [0, 0, 2, 1, 2, 2, 0]
    print("P(observations) =", hmm.forward(obs)[-1].sum().round(6))
    names = np.array(["Sunny", "Rainy"])
    print("Viterbi hidden path:", list(names[hmm.viterbi(obs)]))
    hmm.baum_welch(obs)
    print("re-estimated transition matrix:\n", hmm.A.round(2))
