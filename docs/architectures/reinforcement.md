# Reinforcement-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## GridWorld environment

Implementation: [gridworld.py](../../reinforcement/gridworld.py)

Reference anchor: [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)

```mermaid
flowchart TD
    A["Agent selects up, down, left, or right"] --> E["GridWorld transition"]
    E --> B{"New cell"}
    B -->|goal| G["Reward +10 and done"]
    B -->|pit| P["Reward -10 and done"]
    B -->|ordinary or wall-clipped| S["Reward -0.1 and next state"]
    S --> A
    Q["Learned Q table"] --> GP["Greedy path helper"]
    GP --> A
```

## Q-Learning

Implementation: [q_learning.py](../../reinforcement/q_learning.py)

Reference anchor: [Sutton and Barto, off-policy TD control](http://incompleteideas.net/book/the-book-2nd.html)

```mermaid
flowchart TD
    S["Current state s"] --> A["Epsilon-greedy action"]
    A --> E["Environment step"]
    E --> T["Reward r, next state s2, done"]
    T --> M["Off-policy target: r plus gamma max Q(s2)"]
    M --> U["Update Q(s,a) by TD error"]
    U --> D{"Episode done?"}
    D -->|no| S2["Set s = s2"]
    S2 --> S
    D -->|yes| R["Record episode return"]
```

## SARSA

Implementation: [sarsa.py](../../reinforcement/sarsa.py)

Reference anchor: [Sutton and Barto, on-policy TD control](http://incompleteideas.net/book/the-book-2nd.html)

```mermaid
flowchart TD
    S["Current state s and chosen action a"] --> E["Environment step"]
    E --> T["Reward r, next state s2"]
    T --> A2["Choose actual epsilon-greedy action a2"]
    A2 --> B["On-policy target: r plus gamma Q(s2,a2)"]
    B --> U["Update Q(s,a) by TD error"]
    U --> D{"Episode done?"}
    D -->|no| N["Set s,a = s2,a2"]
    N --> S
    D -->|yes| O["Learned Q table"]
```

## Deep Q-Network

Implementation: [dqn.py](../../reinforcement/dqn.py)

Reference anchor: [Mnih et al., Deep Q-Learning](https://arxiv.org/abs/1312.5602)

```mermaid
flowchart TD
    S["One-hot state"] --> P["Online Q-network"]
    P --> A["Epsilon-greedy action"]
    A --> E["GridWorld step"]
    E --> X["Store transition in replay buffer"]
    X --> B["Random replay minibatch"]
    B --> Q["Online Q(s,a)"]
    B --> T["Target network max Q(s2)"]
    T --> Y["TD target r plus discounted next value"]
    Q --> L["MSE TD loss"]
    Y --> L
    L -. gradient update .-> P
    P -. periodic parameter copy .-> T
```

## REINFORCE policy gradient

Implementation: [policy_gradient.py](../../reinforcement/policy_gradient.py)

Reference anchor: [Sutton et al., policy-gradient theorem](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)

```mermaid
flowchart TD
    S["State s"] --> P["Softmax policy from logits theta"]
    P --> A["Sample action"]
    A --> E["Environment step"]
    E --> T["Append state, action, reward to trajectory"]
    T --> D{"Episode done?"}
    D -->|no| S
    D -->|yes| R["Compute discounted Monte Carlo returns"]
    R --> N["Normalize returns as advantages"]
    N --> G["Advantage times gradient log policy"]
    G --> U["Update policy logits"]
```

## Advantage actor-critic

Implementation: [actor_critic.py](../../reinforcement/actor_critic.py)

Reference anchor: [Mnih et al., asynchronous advantage actor-critic](https://arxiv.org/abs/1602.01783)

```mermaid
flowchart TD
    S["One-hot state"] --> A["Actor network: action logits"]
    A --> P["Categorical policy and sampled action"]
    P --> E["Environment step"]
    E --> T["Reward, next state, done"]
    S --> C["Critic network V(s)"]
    T --> C2["Critic target r plus gamma V(s2)"]
    C --> ADV["Advantage: target minus V(s)"]
    C2 --> ADV
    ADV --> AL["Actor loss: negative log probability times advantage"]
    ADV --> CL["Critic squared-error loss"]
    P --> ENT["Entropy bonus"]
    ENT --> AL
    AL --> U["Joint optimizer update"]
    CL --> U
```
