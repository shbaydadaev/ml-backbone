"""Shared device utilities — makes every demo and test run on GPU automatically.

Usage inside any entry point (demo() / train() / __main__ block):

    from common.utils import use_gpu
    use_gpu()            # all tensors & modules created afterwards live on CUDA

`use_gpu()` calls `torch.set_default_device("cuda")` when a GPU is present, so
existing code needs no `.to(device)` calls. On machines without CUDA everything
silently stays on CPU — same code, same results, just slower.
"""
import os

try:
    import torch
except ImportError:                      # numpy-only install: helpers become no-ops
    torch = None

_announced = False


def get_device():
    """Return the best available device without changing any global state."""
    if torch is None:
        return "cpu"
    if os.environ.get("ML_BACKBONE_CPU"):                 # escape hatch: force CPU
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def use_gpu(verbose=True):
    """Route ALL subsequently created tensors/modules to the GPU (if any).

    Idempotent; safe to call at the top of every demo. Returns the device.
    """
    global _announced
    dev = get_device()
    if torch is not None:
        torch.set_default_device(dev)
    if verbose and not _announced:
        name = torch.cuda.get_device_name(0) if (torch and dev.type == "cuda") else "no CUDA -> CPU fallback"
        print(f"[ml-backbone] device: {dev} ({name})")
        _announced = True
    return dev


def seeded_generator(seed):
    """torch.Generator on the CURRENT default device (CPU or CUDA).

    A plain `torch.Generator()` is always a CPU generator and crashes when the
    default device is CUDA — this helper keeps demos device-agnostic.
    """
    dev = torch.empty(0).device                            # respects set_default_device
    return torch.Generator(device=dev).manual_seed(seed)
