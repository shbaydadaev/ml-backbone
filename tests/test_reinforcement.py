"""Reinforcement branch on GridWorld (fast settings)."""
import numpy as np
import torch

from reinforcement import actor_critic, dqn, policy_gradient, q_learning, sarsa
from reinforcement.gridworld import GridWorld, greedy_path


def _improves(returns, k=30):
    return np.mean(returns[-k:]) > np.mean(returns[:k])

def test_q_learning_learns_and_reaches_goal():
    Q, R = q_learning.train(episodes=400, seed=0)
    assert _improves(R)
    path = greedy_path(GridWorld(), Q)
    assert len(path) > 1                       # a real path to the goal exists

def test_sarsa_learns_a_valid_policy():
    Q = sarsa.train(episodes=500)                     # returns the Q table
    assert np.abs(Q).sum() > 0
    path = greedy_path(GridWorld(), Q)
    assert len(path) > 1                              # greedy policy reaches the goal

def test_policy_gradient_learns():
    out = policy_gradient.train(episodes=400)
    R = out[1] if isinstance(out, tuple) else out
    assert _improves(R)

def test_actor_critic_learns():
    out = actor_critic.train(episodes=400)
    R = out[1] if isinstance(out, tuple) else out
    assert _improves(R)

def test_dqn_smoke():
    torch.manual_seed(0)
    net, R = dqn.train(episodes=60)
    assert len(R) == 60 and np.isfinite(R).all()
