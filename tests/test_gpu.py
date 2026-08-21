"""GPU placement checks — skipped automatically on CPU-only machines.

On a CUDA box these verify that use_gpu() really routes models, data and
training to the GPU, i.e. that "all tests run on a GPU" is true by
construction, not by accident.
"""
import pytest

torch = pytest.importorskip("torch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@cuda
def test_default_device_is_cuda_after_use_gpu():
    from common.utils import use_gpu
    dev = use_gpu(verbose=False)
    assert dev.type == "cuda"
    assert torch.randn(3).is_cuda                       # plain factory -> GPU


@cuda
def test_model_and_generator_land_on_gpu():
    from common.utils import use_gpu, seeded_generator
    use_gpu(verbose=False)
    from deep_learning.cnn.simple_cnn import SimpleCNN, make_data
    m, (X, y) = SimpleCNN(), make_data(32)
    assert next(m.parameters()).is_cuda and X.is_cuda and y.is_cuda
    g = seeded_generator(0)
    assert torch.randn(2, generator=g).is_cuda


@cuda
def test_one_training_step_runs_on_gpu():
    from common.utils import use_gpu
    use_gpu(verbose=False)
    from deep_learning.cnn.vit import TinyViT
    from deep_learning.cnn.simple_cnn import make_data
    X, y = make_data(64)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = torch.nn.functional.cross_entropy(model(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
    assert loss.is_cuda and torch.isfinite(loss)
