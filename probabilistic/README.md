# Probabilistic Graphical Models

Encode a joint distribution with a graph: nodes = random variables, edges = direct dependencies. Buy you: explicit uncertainty, interpretability, principled handling of missing data.

| Model | File | Graph | Factorization |
|---|---|---|---|
| Bayesian Network | `bayesian_network.py` | directed acyclic | P(X) = Π P(Xᵢ | parents(Xᵢ)) |
| Hidden Markov Model | `hmm.py` | directed chain with hidden states | P(z₁)Π P(zₜ|zₜ₋₁)Π P(xₜ|zₜ) |
| Markov Random Field | `mrf_ising.py` | undirected | P(X) ∝ Π ψ_c(X_c) over cliques |

## HMM: the three classic problems (all in `hmm.py`)
1. **Evaluation** P(observations) → forward algorithm
2. **Decoding** best hidden path → Viterbi
3. **Learning** parameters → Baum-Welch (EM with forward-backward)

## Interview questions
1. D-separation: when does observing a collider's child *open* a path? (explaining away)
2. Derive the forward recursion; why does naive enumeration cost O(Kᵀ) but forward O(K²T)?
3. Viterbi vs forward: max-product vs sum-product — when does the most likely path differ from per-step most likely states?
4. BN vs MRF: what can each express that the other can't? (causal direction vs symmetric constraints; partition function pain in MRFs)
5. Where do HMMs still beat transformers? (tiny data, interpretable states, streaming with O(1) memory)

## Architecture (diagram)

```mermaid
flowchart TD
    subgraph "Bayesian network (sprinkler)"
        C[Cloudy] --> S[Sprinkler]
        C --> R[Rain]
        S --> W[WetGrass]
        R --> W
    end
```

```mermaid
flowchart LR
    subgraph "HMM"
        Z1[z₁] --> Z2[z₂] --> Z3[z₃]
        Z1 --> O1[x₁]
        Z2 --> O2[x₂]
        Z3 --> O3[x₃]
    end
    ALG[forward: P obs<br/>Viterbi: best path<br/>Baum-Welch: learn params] -.inference.-> Z2
```

## Reference papers
- Pearl (1988), *Probabilistic Reasoning in Intelligent Systems* (Bayesian networks)
- Rabiner (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*
- Geman & Geman (1984), *Stochastic Relaxation, Gibbs Distributions* (MRFs)
- Koller & Friedman (2009), *Probabilistic Graphical Models: Principles and Techniques* (the textbook)
- Baum et al. (1970) — Baum-Welch / EM for HMMs
