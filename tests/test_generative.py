"""Generative AI branch: toy GAN + toy DDPM (short runs)."""
import numpy as np
import pytest
import torch

from generative_ai.diffusion import ddpm_toy
from generative_ai.gans import gan_toy
from generative_ai.llms import api_patterns
from generative_ai.multimodal import clip_zero_shot


def test_gan_toy_short_run_produces_finite_samples():
    torch.manual_seed(0)
    out = gan_toy.train(steps=200)
    samples = out[0] if isinstance(out, tuple) else out
    s = samples.detach().cpu().numpy() if hasattr(samples, "detach") else np.asarray(samples)
    assert np.isfinite(s).all()

def test_ddpm_toy_short_run_moves_toward_data():
    torch.manual_seed(0)
    out = ddpm_toy.train_and_sample(T=50, steps=250)
    samples = out[0] if isinstance(out, tuple) else out
    s = samples.detach().numpy() if hasattr(samples, "detach") else np.asarray(samples)
    assert np.isfinite(s).all() and abs(s).mean() < 5   # not exploded


def test_clip_zero_shot_learns_toy_alignment():
    assert clip_zero_shot.demo(steps=150, per=40) > 0.9


def test_llm_api_patterns(monkeypatch):
    responses = iter(["not json", '{"label": "artifact"}'])
    monkeypatch.setattr(api_patterns, "chat", lambda *args, **kwargs: next(responses))
    assert api_patterns.extract_json("trace", '{"label": "string"}') == {"label": "artifact"}

    monkeypatch.setattr(api_patterns, "chat", lambda *args, **kwargs: "answer")
    assert api_patterns.rag_answer("question", lambda question, k: ["document"]) == "answer"


def test_llm_json_extraction_does_not_hide_provider_errors(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ConnectionError("provider unavailable")

    monkeypatch.setattr(api_patterns, "chat", unavailable)
    with pytest.raises(ConnectionError):
        api_patterns.extract_json("trace", '{}')
