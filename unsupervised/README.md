# Unsupervised Learning

Find structure without labels: **clustering** (group), **dimensionality reduction** (compress/visualize), **association rules** (co-occurrence).

## Clustering
| Algorithm | File | Shape it finds | K needed? | Noise? | Complexity |
|---|---|---|---|---|---|
| K-Means | `clustering/kmeans.py` | Convex/spherical | yes | no | O(nkd·iters) |
| DBSCAN | `clustering/dbscan.py` | Arbitrary, density-based | no (eps, minPts) | yes (labels −1) | O(n²) naive |
| Agglomerative | `clustering/agglomerative.py` | Hierarchy/dendrogram | cut later | no | O(n³) naive |
| Mean Shift | `clustering/mean_shift.py` | Modes of density | no (bandwidth) | robust | O(n²·iters) |
| Fuzzy C-Means | `clustering/fuzzy_cmeans.py` | Soft memberships | yes | no | O(nkd·iters) |

## Dimensionality Reduction
| Algorithm | File | Linear? | Preserves | Use for |
|---|---|---|---|---|
| PCA | `dimensionality_reduction/pca.py` | linear | global variance | compression, denoising, pre-processing |
| SVD | `dimensionality_reduction/svd.py` | linear | low-rank structure | recsys, LSA, PCA engine |
| LDA (Fisher) | `dimensionality_reduction/lda.py` | linear, *supervised* | class separability | ≤ C−1 dims before a classifier |
| t-SNE | `dimensionality_reduction/tsne.py` | nonlinear | local neighborhoods | 2-D visualization only |
| UMAP | `dimensionality_reduction/umap_wrapper.py` | nonlinear | local + some global | faster t-SNE alternative, reusable transform |

Note: the map's "LDA" under dimensionality reduction is Fisher's Linear Discriminant Analysis; the text-topic model with the same acronym is Latent Dirichlet Allocation.

## Association Rule Learning
| Algorithm | File | Idea |
|---|---|---|
| Apriori | `association_rules/apriori.py` | Breadth-first candidate generation; prune by "every subset of a frequent set is frequent" |
| Eclat | `association_rules/eclat.py` | Depth-first on vertical TID-lists; support = intersection size |
| FP-Growth | `association_rules/fp_growth.py` | Compress DB into FP-tree; mine without candidate generation (fastest) |

Metrics: support = P(A∪B), confidence = P(B|A), lift = conf / P(B) (lift > 1 ⇒ positive association).

## Interview questions
1. Why does K-Means fail on two-moons and DBSCAN succeed? How is K chosen (elbow, silhouette)?
2. K-Means is EM on what model? (isotropic GMM, hard assignments)
3. PCA: why eigenvectors of the covariance matrix? Relation to SVD of centered X?
4. t-SNE: why can't you trust between-cluster distances in the plot? What does perplexity control?
5. Derive lift; why can confidence be misleading? (popular consequents)
6. Why is FP-Growth faster than Apriori? (no candidate explosion, 2 DB scans)
