# Unsupervised-Learning Architecture Graphs

Back to the [architecture catalog](README.md).

## Apriori

Implementation: [apriori.py](../../unsupervised/association_rules/apriori.py)

Reference anchor: [Agrawal and Srikant, VLDB 1994](https://www.vldb.org/conf/1994/P487.PDF)

```mermaid
flowchart TD
    T["Transactions"] --> L1["Count frequent single items L1"]
    L1 --> J["Join frequent sets from level k-1"]
    J --> C["Candidate itemsets of size k"]
    C --> P["Prune when a subset is not frequent"]
    P --> S["Scan support"]
    S --> F["Keep candidates above minimum support"]
    F --> E{"Any frequent sets left?"}
    E -->|yes| J
    E -->|no| R["Generate rules and compute confidence/lift"]
```

## Eclat

Implementation: [eclat.py](../../unsupervised/association_rules/eclat.py)

Reference anchor: [Zaki et al., association-rule discovery](https://www.cs.rpi.edu/~zaki/PaperDir/KDD97.pdf)

```mermaid
flowchart TD
    T["Horizontal transactions"] --> V["Build item to transaction-ID sets"]
    V --> F["Keep frequent singleton TID sets"]
    F --> D["Depth-first prefix expansion"]
    D --> I["Intersect two TID sets"]
    I --> S{"Support count high enough?"}
    S -->|yes| O["Record union itemset"]
    O -. recursive extension .-> D
    S -->|no| P["Prune branch"]
```

## FP-Growth

Implementation: [fp_growth.py](../../unsupervised/association_rules/fp_growth.py)

Reference anchor: [Han, Pei, and Yin, FP-Growth](https://www.cs.sfu.ca/~jpei/publications/dami03_fpgrowth.pdf)

```mermaid
flowchart TD
    T["Transactions"] --> C["Count and prune infrequent items"]
    C --> O["Sort each transaction by global frequency"]
    O --> F["Insert shared prefixes into FP-tree"]
    F --> H["Header links join equal items"]
    H --> S["Choose least-frequent suffix"]
    S --> B["Collect conditional pattern base"]
    B --> CT["Build conditional FP-tree"]
    CT --> R["Record suffix itemset"]
    CT -. recursive mining .-> S
```

## Agglomerative clustering

Implementation: [agglomerative.py](../../unsupervised/clustering/agglomerative.py)

Reference anchor: [scikit-learn hierarchical clustering](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering)

```mermaid
flowchart TD
    X["Input samples"] --> I["Start with one cluster per sample"]
    I --> D["Compute inter-cluster distances"]
    D --> L["Apply single, complete, or average linkage"]
    L --> M["Merge closest pair"]
    M --> K{"Desired number of clusters?"}
    K -->|no| D
    K -->|yes| Y["Assign cluster labels"]
```

## DBSCAN

Implementation: [dbscan.py](../../unsupervised/clustering/dbscan.py)

Reference anchor: [scikit-learn DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)

```mermaid
flowchart TD
    X["Input samples"] --> N["Build epsilon-neighborhoods"]
    N --> U["Select an unassigned point"]
    U --> C{"At least min_pts neighbors?"}
    C -->|no| Z["Keep as noise"]
    C -->|yes| S["Seed a new cluster and queue neighbors"]
    S --> Q["Pop queued point"]
    Q --> A["Assign it to current cluster"]
    A --> E{"Is it also a core point?"}
    E -->|yes| P["Append its unassigned neighbors"]
    P --> Q
    E -->|no| R{"Queue empty?"}
    R -->|no| Q
    R -->|yes| U
```

## Fuzzy C-Means

Implementation: [fuzzy_cmeans.py](../../unsupervised/clustering/fuzzy_cmeans.py)

Reference anchor: [scikit-fuzzy C-Means documentation](https://scikit-fuzzy.readthedocs.io/en/latest/auto_examples/plot_cmeans.html)

```mermaid
flowchart TD
    X["Input samples"] --> U["Random normalized memberships U"]
    U --> W["Raise memberships to fuzzifier m"]
    W --> C["Weighted-mean cluster centers"]
    C --> D["Distances from samples to centers"]
    D --> N["Inverse-distance membership update"]
    N --> Q{"Membership change below tolerance?"}
    Q -->|no| W
    Q -->|yes| O["Soft memberships U and hard argmax labels"]
```

## K-Means

Implementation: [kmeans.py](../../unsupervised/clustering/kmeans.py)

Reference anchors: [scikit-learn K-Means](https://scikit-learn.org/stable/modules/clustering.html#k-means), [k-means++ paper](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)

```mermaid
flowchart TD
    X["Validated input X"] --> R["Start one of n_init restarts"]
    R --> I["Choose k centers with k-means++"]
    I --> A["Assign each point to nearest center"]
    A --> M["Replace each center by cluster mean"]
    M --> Q{"Centers converged?"}
    Q -->|no| A
    Q -->|yes| E["Compute inertia"]
    E --> B["Keep lowest-inertia restart"]
    B --> N{"More restarts?"}
    N -->|yes| R
    N -->|no| O["Best centers and labels"]
```

## Mean Shift

Implementation: [mean_shift.py](../../unsupervised/clustering/mean_shift.py)

Reference anchor: [Comaniciu and Meer, Mean Shift](https://doi.org/10.1109/34.1000236)

```mermaid
flowchart TD
    X["Each input point starts as a mode candidate"] --> D["Distance from candidate to all samples"]
    D --> W["Gaussian kernel weights"]
    W --> M["Move candidate to weighted mean"]
    M --> Q{"Maximum shift below tolerance?"}
    Q -->|no| D
    Q -->|yes| C["Converged modes"]
    C --> G["Merge modes closer than half bandwidth"]
    G --> O["Discovered centers and labels"]
```

## Fisher Linear Discriminant Analysis

Implementation: [lda.py](../../unsupervised/dimensionality_reduction/lda.py)

Reference anchor: [scikit-learn LDA dimensionality reduction](https://scikit-learn.org/stable/modules/lda_qda.html#dimensionality-reduction-using-linear-discriminant-analysis)

```mermaid
flowchart TD
    D["Labeled data X, y"] --> M["Global and class means"]
    M --> W["Within-class scatter Sw"]
    M --> B["Between-class scatter Sb"]
    W --> E["Eigenvectors of pinv(Sw) Sb"]
    B --> E
    E --> K["Select top components, at most C-1"]
    K --> Z["Projection Z = XW"]
```

## Principal component analysis

Implementation: [pca.py](../../unsupervised/dimensionality_reduction/pca.py)

Reference anchor: [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)

```mermaid
flowchart TD
    X["Input matrix X"] --> M["Estimate feature mean"]
    M --> C["Center X"]
    C --> V["Covariance matrix"]
    V --> E["Eigenvalues and eigenvectors"]
    E --> K["Sort and keep top k directions"]
    K --> Z["Project centered data"]
    Z --> R["Optional inverse projection plus mean"]
```

## Truncated singular value decomposition

Implementation: [svd.py](../../unsupervised/dimensionality_reduction/svd.py)

Reference anchor: [scikit-learn TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)

```mermaid
flowchart TD
    X["Input matrix X"] --> S["Factorize X = U S Vt"]
    S --> K["Keep top k singular triplets"]
    K --> Z["Row embedding Z = U_k S_k"]
    Z --> O["Low-dimensional representation"]
    Z --> R["Reconstruct X_hat = Z Vt_k"]
```

## t-SNE

Implementation: [tsne.py](../../unsupervised/dimensionality_reduction/tsne.py)

Reference anchor: [van der Maaten and Hinton, JMLR](https://jmlr.org/papers/v9/vandermaaten08a.html)

```mermaid
flowchart TD
    X["High-dimensional samples"] --> D["Pairwise squared distances"]
    D --> P["Per-point Gaussian probabilities"]
    P --> H["Binary-search precision for target perplexity"]
    H --> S["Symmetrize high-dimensional P"]
    S --> Y["Initialize low-dimensional points Y"]
    Y --> Q["Student-t affinities Q"]
    Q --> G["KL-divergence gradient"]
    G --> U["Momentum update and recenter Y"]
    U --> I{"Iterations complete?"}
    I -->|no| Q
    I -->|yes| O["Low-dimensional embedding"]
```

## UMAP wrapper

Implementation: [umap_wrapper.py](../../unsupervised/dimensionality_reduction/umap_wrapper.py)

Reference anchors: [official UMAP explanation](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html), [UMAP paper](https://arxiv.org/abs/1802.03426)

```mermaid
flowchart TD
    X["High-dimensional X"] --> L["Load umap-learn UMAP"]
    L --> K["Approximate k-nearest-neighbor graph"]
    K --> F["Local fuzzy simplicial sets"]
    F --> G["Fuzzy union into weighted graph"]
    G --> I["Initialize low-dimensional layout"]
    I --> O["Negative-sampling SGD on cross-entropy"]
    O --> Z["Embedding with n_components dimensions"]
```
