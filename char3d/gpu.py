"""GPU budget helpers: one model on the GPU at a time, freed before the next stage.

Everything here imports torch lazily, so the CPU-only parts of the pipeline (and the tests)
never need it. On an 8 GB card the rules are:

* weights in fp16 (SAM 3D Body stays fp32: its MHR body model is TorchScript and ~3.5 GB fp32 fits);
* load a model, run it, ``del`` it, ``gc.collect()``, ``torch.cuda.empty_cache()``;
* ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` so freed blocks can be reused by the
  next model instead of fragmenting;
* ``--offload`` moves idle sub-modules to the CPU where a pipeline supports it (slower, less VRAM).
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import time

log = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def torch_mod():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("this model needs PyTorch: pip install -r requirements-3d.txt "
                           "(see README: 3D pipeline)") from exc
    return torch


def require_cuda(what: str) -> str:
    torch = torch_mod()
    if not torch.cuda.is_available():
        raise RuntimeError(f"{what} needs an NVIDIA GPU with CUDA (none found). On Docker Desktop run the "
                           "GPU image with --gpus all; or pick the 'inflate' mesh / a 2D skeleton model.")
    return "cuda"


def free() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def vram() -> str:
    try:
        import torch
    except ImportError:
        return "no torch"
    if not torch.cuda.is_available():
        return "no GPU"
    free_b, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_allocated()
    return f"{(total - free_b) / 2**30:.1f}/{total / 2**30:.1f} GB used, peak {peak / 2**30:.1f} GB"


@contextlib.contextmanager
def stage(name: str):
    """Log time and VRAM around a GPU stage and free everything it left behind."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass
    t = time.time()
    log.info("%s: start (%s)", name, vram())
    try:
        yield
    finally:
        free()
        log.info("%s: done in %.1f s (%s)", name, time.time() - t, vram())


def total_vram_gb() -> float:
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 2**30
