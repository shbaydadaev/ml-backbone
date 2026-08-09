"""Tiny deterministic GridWorld: start S at (0,0), goal G at (H-1,W-1) reward +10,
a pit at (1,1) reward −10 (episode ends). Step reward −0.1. Actions: 0↑ 1↓ 2← 3→."""
import numpy as np


class GridWorld:
    def __init__(self, h=4, w=4):
        self.h, self.w = h, w
        self.goal, self.pit = (h - 1, w - 1), (1, 1)
        self.n_states, self.n_actions = h * w, 4

    def s2i(self, s):
        return s[0] * self.w + s[1]

    def reset(self):
        self.pos = (0, 0)
        return self.s2i(self.pos)

    def step(self, a):
        dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
        r, c = self.pos
        self.pos = (min(max(r + dr, 0), self.h - 1), min(max(c + dc, 0), self.w - 1))
        if self.pos == self.goal:
            return self.s2i(self.pos), 10.0, True
        if self.pos == self.pit:
            return self.s2i(self.pos), -10.0, True
        return self.s2i(self.pos), -0.1, False


def greedy_path(env, Q, max_steps=30):
    s, path = env.reset(), [env.pos]
    for _ in range(max_steps):
        s, _, done = env.step(int(np.argmax(Q[s])))
        path.append(env.pos)
        if done:
            break
    return path
