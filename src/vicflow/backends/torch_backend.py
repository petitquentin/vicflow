"""PyTorch backend: the reference algorithm on CUDA, Apple Silicon (MPS) or CPU.

Every function mirrors its NumPy counterpart in ``vicflow.poisson``,
``vicflow.advect`` and ``vicflow.diffusion``; see those for the maths. The
differences are only about speed: interpolation gathers from flattened
arrays, and the node coordinates and Fourier symbols are built once.

The advection takes about 97 % of a step in pure PyTorch, so on GPUs in
float32 it runs as one fused native kernel instead (``kernels/``): Triton on
CUDA and ROCm, Metal on Apple Silicon. The kernel is test-compiled when the
backend is created; if that fails, a warning is issued and PyTorch is used.
Set ``use_fused_kernel = False`` on a backend to force the pure-PyTorch
path, which stays the reference.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from ..diffusion import MAX_DIFFUSION_NUMBER
from ..grid import Grid
from ..poisson import PeriodicPoisson, Scheme

_DTYPES = {np.dtype(np.float32): torch.float32, np.dtype(np.float64): torch.float64}


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def m4p_weights(t: torch.Tensor) -> torch.Tensor:
    """M4' weights of the nodes at offsets -1, 0, 1, 2 from floor(x); see vicflow.advect."""
    t2 = t * t
    t3 = t2 * t
    return torch.stack(
        [
            0.5 * (-t3 + 2 * t2 - t),
            1.5 * t3 - 2.5 * t2 + 1,
            -1.5 * t3 + 2 * t2 + 0.5 * t,
            0.5 * (t3 - t2),
        ]
    )


def interpolate(fields: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """M4' interpolation of periodic fields ``(k, nx, ny)`` at grid-index positions."""
    k, nx, ny = fields.shape
    flat = fields.reshape(k, nx * ny)
    fx = torch.floor(px)
    fy = torch.floor(py)
    wx = m4p_weights(px - fx)
    wy = m4p_weights(py - fy)
    ix = fx.to(torch.int64) - 1
    iy = fy.to(torch.int64) - 1
    cols = [(iy + b) % ny for b in range(4)]

    out = torch.zeros((k, *px.shape), dtype=fields.dtype, device=fields.device)
    for a in range(4):
        row = ((ix + a) % nx) * ny
        for b in range(4):
            out += (wx[a] * wy[b]) * flat[:, row + cols[b]]
    return out


class TorchBackend:
    name = "torch"

    def __init__(self, grid: Grid, poisson: Scheme, dtype=None, device=None) -> None:
        self.device = default_device() if device is None else torch.device(device)
        np_dtype = np.dtype(np.float32 if dtype is None else dtype)
        if np_dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype {np_dtype}, use float32 or float64")
        if self.device.type == "mps" and np_dtype == np.float64:
            raise ValueError("Apple's MPS backend has no float64: use dtype=np.float32")
        self.dtype = _DTYPES[np_dtype]
        self.grid = grid

        # Fourier symbols: computed in float64 by the NumPy solver, then moved over
        ref = PeriodicPoisson(grid, poisson)
        cdtype = torch.complex64 if self.dtype == torch.float32 else torch.complex128
        self._u_sym = torch.as_tensor(ref._u, dtype=cdtype, device=self.device)
        self._v_sym = torch.as_tensor(ref._v, dtype=cdtype, device=self.device)

        # node positions in grid-index units
        ix = torch.arange(grid.nx, dtype=self.dtype, device=self.device)
        iy = torch.arange(grid.ny, dtype=self.dtype, device=self.device)
        self._x, self._y = torch.meshgrid(ix, iy, indexing="ij")

        self._fused_advect = self._find_fused_kernel()
        self._use_fused = self._fused_advect is not None

    @property
    def fused_kernel_name(self) -> str | None:
        """``"triton"``, ``"metal"`` or None when only plain PyTorch is available."""
        if self._fused_advect is None:
            return None
        return self._fused_advect.__module__.rsplit(".", 1)[-1].removesuffix("_advect")

    @property
    def use_fused_kernel(self) -> bool:
        return self._use_fused

    @use_fused_kernel.setter
    def use_fused_kernel(self, value: bool) -> None:
        if value and self._fused_advect is None:
            raise ValueError(f"no fused advection kernel for {self.device} in {self.dtype}")
        self._use_fused = bool(value)

    def _find_fused_kernel(self):
        """The native advection kernel for this device, or None to use plain PyTorch."""
        if self.dtype != torch.float32:
            return None
        if self.device.type == "cuda":
            try:
                from .kernels import triton_advect
            except ImportError:  # Triton not installed
                return None
            kernel = triton_advect.advect
        elif self.device.type == "mps" and hasattr(torch.mps, "compile_shader"):
            from .kernels import metal_advect

            kernel = metal_advect.advect
        else:
            return None
        # compile it now on a tiny grid, so that a toolchain problem shows up
        # here as a fallback rather than as an exception in the middle of a run
        try:
            z = torch.zeros((4, 4), dtype=self.dtype, device=self.device)
            kernel(z[None], (z, z), (z, z), (z, z), 0.0)
        except Exception as e:
            warnings.warn(
                f"fused advection kernel unavailable on {self.device} ({e!r}); using PyTorch",
                RuntimeWarning,
                stacklevel=3,
            )
            return None
        return kernel

    def _on_device_float32(self, *tensors) -> bool:
        dev = self.device
        return all(
            t.dtype == torch.float32
            and t.device.type == dev.type
            and (dev.index is None or t.device.index == dev.index)
            for t in tensors
            if t is not None
        )

    def asarray(self, a) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device).clone()

    def to_numpy(self, a: torch.Tensor) -> np.ndarray:
        return a.detach().cpu().numpy()

    def velocity(self, omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.fft.rfft2(omega)
        u = torch.fft.irfft2(w * self._u_sym, s=omega.shape)
        v = torch.fft.irfft2(w * self._v_sym, s=omega.shape)
        return u, v

    def diffuse(self, field: torch.Tensor, nu: float, dt: float, h: float) -> torch.Tensor:
        if nu <= 0:
            return field.clone()
        mult = dt * nu / h**2
        nsub = 1 + int(mult / MAX_DIFFUSION_NUMBER)
        m = mult / nsub
        f = field.clone()
        for _ in range(nsub):
            lap = (
                torch.roll(f, 1, 0)
                + torch.roll(f, -1, 0)
                + torch.roll(f, 1, 1)
                + torch.roll(f, -1, 1)
                - 4 * f
            )
            f += m * lap
        return f

    def backtrace_rk4(self, u, v, dt, h, u_prev=None, v_prev=None):
        x, y = self._x, self._y
        s = dt / h
        vel_now = torch.stack([u, v])
        if u_prev is None or v_prev is None:
            vel_end = vel_mid = vel_now
        else:
            vel_prev = torch.stack([u_prev, v_prev])
            vel_end = 2 * vel_now - vel_prev
            vel_mid = 1.5 * vel_now - 0.5 * vel_prev

        k1 = vel_end
        k2 = interpolate(vel_mid, x - 0.5 * s * k1[0], y - 0.5 * s * k1[1])
        k3 = interpolate(vel_mid, x - 0.5 * s * k2[0], y - 0.5 * s * k2[1])
        k4 = interpolate(vel_now, x - s * k3[0], y - s * k3[1])
        ubar = (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        vbar = (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
        return x - s * ubar, y - s * vbar

    def advect(self, fields, u, v, dt, h, u_prev=None, v_prev=None):
        if self._use_fused and self._on_device_float32(fields, u, v, u_prev, v_prev):
            vel_now = (u, v)
            if u_prev is None or v_prev is None:
                vel_mid = vel_end = vel_now
            else:
                vel_end = (2 * u - u_prev, 2 * v - v_prev)
                vel_mid = (1.5 * u - 0.5 * u_prev, 1.5 * v - 0.5 * v_prev)
            return self._fused_advect(fields, vel_now, vel_mid, vel_end, dt / h)
        px, py = self.backtrace_rk4(u, v, dt, h, u_prev, v_prev)
        return interpolate(fields, px, py)
