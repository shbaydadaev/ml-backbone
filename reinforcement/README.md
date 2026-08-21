# Reinforcement Learning

An agent learns a policy π(a|s) by interacting with an environment to maximize expected discounted return G = Σ γᵗ rₜ. All demos run on the shared `gridworld.py` (no gym needed).

| Algorithm | File | Type | Key update |
|---|---|---|---|
| Q-Learning | `q_learning.py` | value, **off-policy** | Q(s,a) += α [r + γ max_a' Q(s',a') − Q(s,a)] |
| SARSA | `sarsa.py` | value, **on-policy** | Q(s,a) += α [r + γ Q(s',a') − Q(s,a)] (a' actually taken) |
| DQN | `dqn.py` | value, deep | Q-learning + neural net + replay buffer + target network |
| Policy Gradient (REINFORCE) | `policy_gradient.py` | policy | ∇J = E[G_t ∇log π(a_t|s_t)] |
| Actor-Critic (A2C) | `actor_critic.py` | both | actor uses advantage A = r + γV(s') − V(s) from critic |

**PPO** = A2C with a clipped ratio objective min(rA, clip(r,1±ε)A) for stable multi-epoch updates — the default for LLM RLHF. **DDPG** = actor-critic for *continuous* actions: deterministic actor + Q critic + target nets + replay (successors: TD3, SAC). Both are noted here; implementing them is Track D's stretch goal.

## Concepts to master
- Exploration vs exploitation (ε-greedy, entropy bonus), on- vs off-policy, bootstrapping vs Monte Carlo, the deadly triad (function approx + bootstrap + off-policy), reward shaping pitfalls.

## Interview questions
1. Q-learning vs SARSA on the cliff-walking task — who walks the edge and why?
2. Why does DQN need a replay buffer *and* a target network?
3. Derive the REINFORCE gradient via the log-derivative trick; why subtract a baseline?
4. Why is PPO's clipping needed? What breaks with plain policy gradient + large steps?
5. When do you need DDPG/SAC instead of DQN? (continuous action spaces)

## Architecture (diagram)

```mermaid
flowchart LR
    A[Agent<br/>policy π / Q-table / network] -->|action aₜ| E[Environment<br/>GridWorld]
    E -->|state sₜ₊₁, reward rₜ| A
    A --> U{Update rule}
    U --> QL["Q-Learning (off-policy):<br/>Q += α(r + γ·max Q(s') − Q)"]
    U --> SA["SARSA (on-policy):<br/>Q += α(r + γ·Q(s',a') − Q)"]
    U --> PG["Policy Gradient:<br/>∇ log π(a|s) · Gₜ"]
    U --> AC["Actor-Critic:<br/>advantage = r + γV(s') − V(s)"]
```

```mermaid
flowchart LR
    subgraph "DQN additions over tabular Q"
        S[state] --> N[Q-network] --> QV[Q values per action]
        B[(Replay buffer)] --> N
        TN[Target network<br/>synced every k steps] -.stable bootstrap.-> N
    end
```

## Reference papers
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (the textbook)
- Watkins & Dayan (1992), *Q-Learning*
- Rummery & Niranjan (1994) — SARSA
- Williams (1992), *Simple Statistical Gradient-Following Algorithms* (REINFORCE)
- Mnih et al. (2015), *Human-level Control through Deep RL* (DQN, Nature)
- Mnih et al. (2016), *Asynchronous Methods for Deep RL* (A3C/A2C)
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms* (PPO)
- Lillicrap et al. (2016), *Continuous Control with Deep RL* (DDPG)
