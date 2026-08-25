# Probabilistic-Model Architecture Graphs

Back to the [architecture catalog](README.md).

## Discrete Bayesian network

Implementation: [bayesian_network.py](../../probabilistic/bayesian_network.py)

Reference anchor: [Pearl, Bayesian network foundations](https://doi.org/10.1016/0004-3702(85)90022-X)

```mermaid
flowchart TD
    C["Cloudy"] --> S["Sprinkler"]
    C --> R["Rain"]
    S --> W["Wet grass"]
    R --> W
    CPT["Conditional probability tables"] --> J["Multiply local probabilities for a joint assignment"]
    C --> J
    S --> J
    R --> J
    W --> J
    J --> E["Enumerate hidden-variable assignments"]
    E --> N["Normalize target probability given evidence"]
```

## Hidden Markov model

Implementation: [hmm.py](../../probabilistic/hmm.py)

Reference anchor: [Rabiner, HMM tutorial](https://doi.org/10.1109/5.18626)

```mermaid
flowchart TD
    PI["Initial state probabilities"] --> Z1["Hidden state z_1"]
    Z1 --> Z2["Hidden state z_2"]
    Z2 --> ZT["Hidden state z_T"]
    Z1 --> O1["Observation o_1"]
    Z2 --> O2["Observation o_2"]
    ZT --> OT["Observation o_T"]
    A["Transition matrix A"] --> Z2
    B["Emission matrix B"] --> O1
    B --> O2
    B --> OT
    O1 --> ALG{"Requested algorithm"}
    O2 --> ALG
    OT --> ALG
    ALG -->|likelihood| F["Forward and backward messages"]
    ALG -->|best path| V["Viterbi dynamic program plus backtrace"]
    ALG -->|learn parameters| BW["Baum-Welch E-step and M-step"]
```

## Ising Markov random field denoising

Implementation: [mrf_ising.py](../../probabilistic/mrf_ising.py)

Reference anchor: [Besag, spatial interaction and lattice systems](https://doi.org/10.1111/j.2517-6161.1974.tb00999.x)

```mermaid
flowchart TD
    N["Noisy binary image"] --> X["Initialize latent pixels from observation"]
    X --> P["Select pixel"]
    P --> G["Sum four-neighbor states"]
    N --> F["Data fidelity field"]
    G --> L["Local field: neighbor agreement plus data fidelity"]
    F --> L
    L --> B["Bernoulli probability for pixel = +1"]
    B --> S["Gibbs-sample pixel state"]
    S -. pixels and sweeps .-> P
    S --> O["MAP-like denoised image"]
```
