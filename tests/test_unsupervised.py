"""Unsupervised branch: clustering, dimensionality reduction, association rules."""
import numpy as np
import pytest

from unsupervised.association_rules.apriori import apriori, rules
from unsupervised.association_rules.eclat import eclat
from unsupervised.association_rules.fp_growth import fp_growth
from unsupervised.clustering.agglomerative import Agglomerative
from unsupervised.clustering.dbscan import DBSCAN, two_moons
from unsupervised.clustering.fuzzy_cmeans import FuzzyCMeans
from unsupervised.clustering.kmeans import KMeans
from unsupervised.clustering.mean_shift import MeanShift
from unsupervised.dimensionality_reduction import umap_wrapper
from unsupervised.dimensionality_reduction.lda import LDA
from unsupervised.dimensionality_reduction.pca import PCA
from unsupervised.dimensionality_reduction.svd import TruncatedSVD
from unsupervised.dimensionality_reduction.tsne import tsne

BLOBS = np.vstack([np.random.default_rng(0).normal(c, .35, (60, 2))
                   for c in ([0, 0], [3, 3], [0, 4])])
BASKETS = [{"milk", "bread"}, {"milk", "bread", "eggs"}, {"bread", "eggs"},
           {"milk", "eggs"}, {"milk", "bread", "eggs"}, {"bread"}] * 3


def _pair_agreement(a, b):
    """Label-permutation-free clustering check via co-assignment agreement."""
    a, b = np.asarray(a), np.asarray(b)
    A = a[:, None] == a[None]; B = b[:, None] == b[None]
    return (A == B).mean()

def test_kmeans_recovers_blobs():
    truth = np.repeat([0, 1, 2], 60)
    km = KMeans(k=3, seed=0).fit(BLOBS)
    assert _pair_agreement(km.labels, truth) > 0.9


def test_kmeans_handles_identical_points_and_validates_k():
    X = np.zeros((4, 2))
    km = KMeans(k=2, seed=0).fit(X)
    assert np.isfinite(km.centers).all() and km.inertia == 0
    with pytest.raises(ValueError):
        KMeans(k=5).fit(X)

def test_dbscan_solves_two_moons():
    X = two_moons(300)                                # returns X only
    y = np.r_[np.zeros(150), np.ones(150)]            # moon a then moon b
    labels = DBSCAN(eps=0.25, min_pts=4).fit(X).labels
    core = labels >= 0
    assert _pair_agreement(labels[core], y[core]) > 0.95

def test_agglomerative_and_meanshift_and_fcm():
    truth = np.repeat([0, 1, 2], 60)
    ag = Agglomerative(n_clusters=3).fit(BLOBS)
    assert _pair_agreement(ag.labels, truth) > 0.9
    ms = MeanShift(bandwidth=1.0).fit(BLOBS)
    assert len(np.unique(ms.labels)) >= 2
    f = FuzzyCMeans(c=3).fit(BLOBS)
    assert _pair_agreement(f.labels, truth) > 0.9

def test_pca_reconstruction_on_digits(digits):
    X, _ = digits
    p = PCA(n_components=16).fit(X)
    Xr = p.inverse_transform(p.transform(X))
    assert np.mean((X - Xr) ** 2) < 0.02                # 16/64 comps ≈ most variance

def test_svd_low_rank(digits):
    X, _ = digits
    sv = TruncatedSVD(k=16)
    Z = sv.fit_transform(X[:300])
    assert np.mean((X[:300] - sv.reconstruct(Z)) ** 2) < 0.02

def test_lda_separates_digit_classes(digits_multiclass):
    Xtr, ytr, Xte, yte = digits_multiclass
    ld = LDA(n_components=2).fit(Xtr + 1e-3 * np.random.default_rng(0).normal(size=Xtr.shape), ytr)
    Z = ld.transform(Xtr)
    within = np.mean([Z[ytr == c].var(0).sum() for c in np.unique(ytr)])
    between = Z.mean(0).var() + np.var([Z[ytr == c].mean(0) for c in np.unique(ytr)])
    assert between > within * 0.5

def test_tsne_smoke(digits):
    X, y = digits
    Z = tsne(X[:120], n_iters=120)
    assert Z.shape == (120, 2) and np.isfinite(Z).all()


def test_umap_wrapper_contract(monkeypatch):
    class FakeUMAP:
        def __init__(self, n_components, **kwargs):
            self.n_components = n_components

        def fit_transform(self, X):
            return np.asarray(X)[:, :self.n_components]

    monkeypatch.setattr(umap_wrapper, "_load_umap", lambda: FakeUMAP)
    X = np.arange(20, dtype=float).reshape(5, 4)
    assert umap_wrapper.embed(X, n_components=2).shape == (5, 2)

def test_association_rules_all_three_agree():
    ap = apriori(BASKETS, min_support=0.3)            # {frozenset: support}
    fp = fp_growth(BASKETS, min_support=0.3)
    ec = eclat(BASKETS, min_support=0.3)
    assert set(ap) == set(fp) == set(ec)
    assert frozenset({"milk", "bread"}) in ap
    for k in ap:                                      # identical supports too
        assert abs(ap[k] - fp[k]) < 1e-9
    r = rules(ap, min_conf=0.6)
    assert len(list(r)) > 0
