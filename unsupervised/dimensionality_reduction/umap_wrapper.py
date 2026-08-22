"""UMAP: builds a fuzzy k-NN graph in high-D and optimizes a low-D layout that
preserves it. Faster than t-SNE, keeps more global structure, and supports
.transform() on new data. The full algorithm (fuzzy simplicial sets + negative
sampling SGD) is beyond a teaching file — use the reference library:

    pip install umap-learn
"""
import numpy as np


def _load_umap():
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("pip install umap-learn to run UMAP") from exc
    return UMAP


def embed(X, n_components=2, n_neighbors=15, min_dist=0.1):
    umap = _load_umap()
    return umap(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    ).fit_transform(X)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, .5, (100, 20)) for c in (0, 5)])
    try:
        print("embedded shape:", embed(X).shape)
    except ImportError as e:
        print(e, "- key params: n_neighbors (local vs global), min_dist (cluster tightness)")
