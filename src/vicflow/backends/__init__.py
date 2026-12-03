"""Array backends: where and how the solver's arrays live and are computed.

``numpy``
    The reference implementation (``vicflow.poisson``, ``vicflow.advect``,
    ``vicflow.diffusion``), on the CPU, float64 by default.
``torch``
    The same algorithm with PyTorch, on CUDA, Apple Silicon (MPS) or CPU,
    float32 by default. Needs the ``torch`` extra: ``pip install vicflow[torch]``.
"""

from __future__ import annotations

from typing import Literal

from ..grid import Grid
from ..poisson import Scheme

BackendName = Literal["numpy", "torch"]


def get_backend(
    name: BackendName, grid: Grid, poisson: Scheme, dtype=None, device: str | None = None
):
    if name == "numpy":
        if device not in (None, "cpu"):
            raise ValueError(f"the numpy backend runs on the CPU only, got device={device!r}")
        from .numpy_backend import NumpyBackend

        return NumpyBackend(grid, poisson, dtype)
    if name == "torch":
        try:
            from .torch_backend import TorchBackend
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "the torch backend needs PyTorch: pip install 'vicflow[torch]'"
            ) from e
        return TorchBackend(grid, poisson, dtype, device)
    raise ValueError(f"unknown backend {name!r}, expected 'numpy' or 'torch'")
