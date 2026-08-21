"""Probabilistic graphical models."""
import numpy as np
from probabilistic.hmm import HMM
from probabilistic.bayesian_network import joint, query
from probabilistic.mrf_ising import denoise


def test_hmm_forward_prob_sums():
    pi = [0.6, 0.4]
    A = [[0.7, 0.3], [0.4, 0.6]]
    B = [[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]]
    h = HMM(pi, A, B)
    obs = [0, 1, 2, 1, 0]
    assert 0 < h.forward(obs)[-1].sum() < 1

def test_hmm_viterbi_recovers_obvious_sequence():
    # near-deterministic emissions -> Viterbi should read states off observations
    h = HMM([0.5, 0.5], [[0.8, 0.2], [0.2, 0.8]], [[0.95, 0.05], [0.05, 0.95]])
    obs = [0, 0, 0, 1, 1, 1, 0, 0]
    assert h.viterbi(obs) == obs

def test_hmm_baum_welch_improves_likelihood():
    h = HMM([0.5, 0.5], [[0.6, 0.4], [0.4, 0.6]], [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    obs = [0, 0, 1, 2, 2, 2, 1, 0, 0, 1, 2, 2]
    before = np.log(h.forward(obs)[-1].sum())
    h.baum_welch(obs, n_iters=15)
    after = np.log(h.forward(obs)[-1].sum())
    assert after >= before - 1e-9

def test_bayesian_network_sprinkler_queries():
    # Classic sanity checks on the Sprinkler network
    p_rain_wet = query("Rain", {"WetGrass": True})
    p_rain = query("Rain", {})
    assert 0 <= p_rain <= 1 and 0 <= p_rain_wet <= 1
    assert p_rain_wet > p_rain                        # wet grass raises P(rain)
    # explaining away: knowing the sprinkler ran lowers P(rain | wet)
    assert query("Rain", {"WetGrass": True, "Sprinkler": True}) < p_rain_wet

def test_mrf_denoise_reduces_noise():
    rng = np.random.default_rng(0)
    img = np.ones((20, 20)); img[:, :10] = -1                    # clean 2-block image
    noisy = img * np.where(rng.random(img.shape) < 0.15, -1, 1)  # flip 15%
    out = denoise(noisy)
    assert (out == img).mean() > (noisy == img).mean()
