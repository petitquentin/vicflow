"""PyTorch backend: the reference algorithm on CUDA, Apple Silicon (MPS) or CPU.

Every function mirrors its NumPy counterpart in ``vicflow.poisson``,
``vicflow.advect`` and ``vicflow.diffusion``; see those for the maths. The
differences:

- interpolation gathers from flattened arrays, and the Fourier symbols are
  built once;
- the backtrace works with displacements from the departing node instead of
  absolute positions. In float32, an absolute position near index n is only
  known to n * 2^-24 cells, an error that grows with the grid and exceeds the
  scheme's own error at 4096^2; a displacement of a few cells is known to
  about 1e-7 cells at any grid size. (The NumPy reference always computes
  positions in float64, where this does not matter.)

The advection takes about 97 % of a step in pure PyTorch, so on GPUs in
float32 it runs as one fused native kernel instead (``kernels/``): Triton on
CUDA (and, untested, ROCm), Metal on Apple Silicon. When the backend is
created, the kernel is compiled and checked against the PyTorch path on a
small case; if it is missing, fails or disagrees, a warning is issued and
PyTorch is used. Set ``use_fused_kernel = False`` on a backend to force the
pure-PyTorch path, which stays the reference.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch

from ..advect import extrapolate
from ..diffusion import MAX_DIFFUSION_NUMBER
from ..grid import Grid, boundary_kind
from ..poisson import Poisson, Scheme

Velocity = tuple[torch.Tensor, torch.Tensor]


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_available(device) -> bool:
    """Whether this machine has ``device`` (e.g. ``"cuda:1"``, ``"mps"``)."""
    try:
        d = torch.device(device)
    except RuntimeError:
        return False
    if d.type == "cpu":
        return True
    if d.type == "cuda":
        return torch.cuda.is_available() and (d.index or 0) < torch.cuda.device_count()
    if d.type == "mps":
        return torch.backends.mps.is_available()
    return False


def as_torch_dtype(dtype) -> torch.dtype:
    """float32 (default) or float64, given as a NumPy or a torch dtype."""
    if dtype is None:
        return torch.float32
    if not isinstance(dtype, torch.dtype):
        dtype = {np.dtype(np.float32): torch.float32, np.dtype(np.float64): torch.float64}.get(
            np.dtype(dtype)
        )
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"unsupported dtype {dtype}, use float32 or float64")
    return dtype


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


def node_index(i: torch.Tensor, n_nodes: int, boundary) -> torch.Tensor:
    """Wrap (periodic), reflect (walls) or clamp (open) node indices; see vicflow.advect."""
    kind = boundary_kind(boundary)
    if kind == "periodic":
        return i % n_nodes
    if kind == "open":
        return i.clamp(0, n_nodes - 1)
    period = 2 * (n_nodes - 1)
    r = i % period
    return torch.where(r >= n_nodes, period - r, r)


def interpolate(
    fields: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    ix: torch.Tensor | int = 0,
    iy: torch.Tensor | int = 0,
    boundaries: tuple = ("periodic", "periodic"),
    limit_from: int | None = None,
    zero_outside: int = 0,
) -> torch.Tensor:
    """M4' interpolation of fields ``(k, nx, ny)`` at ``(ix + dx, iy + dy)``.

    Positions are in grid-index units, split into integer node indices
    ``ix, iy`` and float offsets ``dx, dy`` so that small offsets from far
    nodes keep their precision. With the default ``ix = iy = 0``, ``dx, dy``
    are absolute positions. ``boundaries`` are the axes' boundary types. Fields
    ``limit_from`` onwards are clipped to the range of the 4 nodes of the
    cell, and the first ``zero_outside`` read zero beyond open boundaries
    (see vicflow.advect).
    """
    if limit_from is not None and limit_from < 0:
        raise ValueError(f"limit_from must be >= 0, got {limit_from}")
    k, nx, ny = fields.shape
    flat = fields.reshape(k, nx * ny)
    fx = torch.floor(dx)
    fy = torch.floor(dy)
    wx = m4p_weights(dx - fx)
    wy = m4p_weights(dy - fy)
    x0 = ix + fx.to(torch.int64) - 1
    y0 = iy + fy.to(torch.int64) - 1
    kinds = [boundary_kind(b) for b in boundaries]
    rows = [node_index(x0 + a, nx, kinds[0]) * ny for a in range(4)]
    cols = [node_index(y0 + b, ny, kinds[1]) for b in range(4)]
    zeroed = zero_outside > 0 and "open" in kinds

    def inside(a, b):
        """Whether the stencil node (x0 + a, y0 + b) is in the domain along open axes."""
        ok = torch.ones_like(x0, dtype=torch.bool)
        if kinds[0] == "open":
            ok = ok & (x0 + a >= 0) & (x0 + a < nx)
        if kinds[1] == "open":
            ok = ok & (y0 + b >= 0) & (y0 + b < ny)
        return ok

    def node(a, b, f=flat):
        v = f[:, rows[a] + cols[b]]
        if zeroed and f is flat:
            v = v.clone()
            v[:zero_outside] *= inside(a, b)
        return v

    out = torch.zeros((k, *dx.shape), dtype=fields.dtype, device=fields.device)
    for a in range(4):
        for b in range(4):
            out += (wx[a] * wy[b]) * node(a, b)

    if limit_from is not None and limit_from < k:
        corners = [node(a, b)[limit_from:] for a in (1, 2) for b in (1, 2)]
        lo = torch.minimum(torch.minimum(corners[0], corners[1]), torch.minimum(*corners[2:]))
        hi = torch.maximum(torch.maximum(corners[0], corners[1]), torch.maximum(*corners[2:]))
        out[limit_from:] = torch.clamp(out[limit_from:], lo, hi)
    return out


def odd_extension(f: torch.Tensor, axis: int) -> torch.Tensor:
    """See vicflow.poisson.odd_extension."""
    f = f.movedim(axis, 0)
    inner = f[1:-1]
    zero = torch.zeros_like(f[:1])
    return torch.cat([zero, inner, zero, -inner.flip(0)]).movedim(0, axis)


def second_difference(
    f: torch.Tensor, axis: int, boundary, zero_outside: bool = False
) -> torch.Tensor:
    """See vicflow.diffusion.second_difference."""
    kind = boundary_kind(boundary)
    if kind == "periodic":
        return torch.roll(f, 1, axis) + torch.roll(f, -1, axis) - 2 * f
    g = f.movedim(axis, 0)
    d = torch.empty_like(g)
    d[1:-1] = g[2:] + g[:-2] - 2 * g[1:-1]
    if kind == "wall" and zero_outside:
        d[0] = -g[2] + 6 * g[1] - 5 * g[0]
        d[-1] = -g[-3] + 6 * g[-2] - 5 * g[-1]
    elif kind == "wall":
        d[0] = 2 * (g[1] - g[0])
        d[-1] = 2 * (g[-2] - g[-1])
    else:
        c = 2 if zero_outside else 1
        d[0] = g[1] - c * g[0]
        d[-1] = g[-2] - c * g[-1]
    return d.movedim(0, axis)


def first_difference(f: torch.Tensor, axis: int, boundary) -> torch.Tensor:
    """See vicflow.buoyancy.first_difference."""
    if boundary_kind(boundary) == "periodic":
        return 0.5 * (torch.roll(f, -1, axis) - torch.roll(f, 1, axis))
    g = f.movedim(axis, 0)
    d = torch.empty_like(g)
    d[1:-1] = 0.5 * (g[2:] - g[:-2])
    d[0] = 0.5 * (-g[2] + 4 * g[1] - 3 * g[0])
    d[-1] = 0.5 * (g[-3] - 4 * g[-2] + 3 * g[-1])
    return d.movedim(0, axis)


class TorchBackend:
    name = "torch"

    def __init__(self, grid: Grid, poisson: Scheme, dtype=None, device=None) -> None:
        self.device = default_device() if device is None else torch.device(device)
        self.dtype = as_torch_dtype(dtype)
        if self.device.type == "mps" and self.dtype == torch.float64:
            raise ValueError("Apple's MPS backend has no float64: use dtype=np.float32")
        self.grid = grid

        # Fourier symbols: computed in float64 by the NumPy solver, then moved over
        ref = Poisson(grid, poisson, streamfunction=False)
        self._extended_shape = ref.extended_shape
        cdtype = torch.complex64 if self.dtype == torch.float32 else torch.complex128
        self._u_sym = torch.as_tensor(ref._u, dtype=cdtype, device=self.device)
        self._v_sym = torch.as_tensor(ref._v, dtype=cdtype, device=self.device)

        # integer node indices
        ix = torch.arange(grid.shape[0], device=self.device)
        iy = torch.arange(grid.shape[1], device=self.device)
        self._ix, self._iy = torch.meshgrid(ix, iy, indexing="ij")

        self._fused_sample = None  # the interpolation at particles, set with the advection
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
        if self.dtype != torch.float32 or self.device.type not in ("cuda", "mps"):
            return None  # no kernel is expected: no warning
        try:
            if self.device.type == "cuda":
                from .kernels import triton_advect as module
            else:
                from .kernels import metal_advect as module
            kernel = module.advect
            # compile it now on a small case and compare with plain PyTorch, so
            # that a toolchain or ABI problem shows up here as a fallback rather
            # than as an exception or wrong results in the middle of a run
            errors = [self._check_kernel(kernel), self._check_sample(module.sample)]
            # a NaN is a failure: max() would drop it
            error = math.nan if any(math.isnan(x) for x in errors) else max(errors)
        except Exception as e:
            reason = f"{e!r}"
        else:
            if error <= 1e-4:
                self._fused_sample = module.sample
                return kernel
            reason = f"relative error {error:.1e} against PyTorch"
        warnings.warn(
            f"fused advection kernel unavailable on {self.device} ({reason}); "
            "the advection runs in plain PyTorch, about 20 times slower",
            RuntimeWarning,
            stacklevel=3,
        )
        return None

    def _check_kernel(self, kernel) -> float:
        """Relative difference between a kernel and the PyTorch path on a random case."""
        # rectangular, and of the same divisibility by 16 as most grids, so that the
        # Triton variant checked here is the one used: 2^k nodes, 2^k + 1 on walled axes
        bx, by = self.grid.bounded
        nx, ny = 16 + bx, 32 + by
        g = torch.Generator().manual_seed(0)
        rand = [torch.rand((nx, ny), generator=g) * 2 - 1 for _ in range(8)]
        f0, f1, u, v, u1, v1, u2, v2 = [r.to(self.device, self.dtype) for r in rand]
        # two fields, the first one zero beyond open ends and the second one
        # limited: every code path of the kernel
        args = (torch.stack([f0, f1]), (u, v), (u1, v1), (u2, v2), 1.5)  # up to ~2 cells
        bounds = self.grid.boundaries  # the variant this backend will use
        out = kernel(*args, bounds, 1, 1)
        ix, iy = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing="ij")
        ref = self._advect_pytorch(*args, ix.to(self.device), iy.to(self.device), bounds, 1, 1)
        return float((out - ref).abs().max() / ref.abs().max())

    def _check_sample(self, kernel) -> float:
        """Relative difference between the sampling kernel and plain PyTorch."""
        g = torch.Generator().manual_seed(1)
        bx, by = self.grid.bounded
        fields = (torch.rand((2, 16 + bx, 32 + by), generator=g) * 2 - 1).to(self.device)
        # positions inside and up to 3 cells beyond every edge
        px = (torch.rand(500, generator=g) * 22 - 3).to(self.device)
        py = (torch.rand(500, generator=g) * 38 - 3).to(self.device)
        out = kernel(fields, px, py, self.grid.boundaries)
        ref = interpolate(fields, px, py, 0, 0, self.grid.boundaries)
        return float((out - ref).abs().max() / ref.abs().max())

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
        """A new tensor of this backend's dtype and device, from an array or a tensor."""
        if isinstance(a, torch.Tensor):
            return a.detach().to(device=self.device, dtype=self.dtype, copy=True)
        return torch.tensor(np.asarray(a), dtype=self.dtype, device=self.device)  # a copy

    def to_numpy(self, a: torch.Tensor) -> np.ndarray:
        return a.detach().to("cpu", copy=True).numpy()

    def like(self, a) -> torch.Tensor:
        """``a`` as a tensor of this backend, copied only if its type or device differs."""
        if (
            isinstance(a, torch.Tensor)
            and a.dtype == self.dtype
            and a.device.type == self.device.type
            and (a.device.index or 0) == self._device_index()
        ):
            return a
        return self.asarray(a)

    def _device_index(self) -> int:
        """The index of this backend's device ("cuda" is the current CUDA device)."""
        if self.device.index is not None:
            return self.device.index
        return torch.cuda.current_device() if self.device.type == "cuda" else 0

    def uniform(self, shape, seed: int) -> torch.Tensor:
        """Random values in [-1, 1), drawn on the device, the same for the same seed."""
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        r = torch.rand(tuple(shape), generator=g, device=self.device, dtype=self.dtype)
        return 2 * r - 1

    def all_finite(self, arrays) -> list[bool]:
        """Whether each array is free of NaNs and infinities: one device sync for all."""
        return torch.stack([torch.isfinite(a).all() for a in arrays]).tolist()

    def stack(self, arrays) -> torch.Tensor:
        return torch.stack(arrays)

    def baroclinic(self, rho: torch.Tensor, buoyancy: float, gravity) -> torch.Tensor:
        """See vicflow.buoyancy.baroclinic_source."""
        gx, gy = gravity
        out = torch.zeros_like(rho)
        if gy:
            out += gy * first_difference(rho, 0, self.grid.boundaries[0])
        if gx:
            out -= gx * first_difference(rho, 1, self.grid.boundaries[1])
        return out * (buoyancy / self.grid.h)

    def sample(self, fields: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        """See NumpyBackend.sample (absolute positions: fine for particles)."""
        if (
            self._use_fused
            and self._fused_sample is not None
            and self._on_device_float32(fields, px, py)
        ):
            return self._fused_sample(fields, px, py, self.grid.boundaries)
        return interpolate(fields, px, py, 0, 0, self.grid.boundaries)

    def deposit(self, values: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        """See vicflow.advect.deposit.

        On GPUs, float atomic additions land in a different order at every
        run, so the sums would differ in their last bits and a run would not
        repeat (nor resume bit for bit). There the shares are summed as
        64-bit integers, in fixed point, which any order adds up exactly. The
        scale leaves room for all the shares of the call to land on one node
        without overflow: ``2^62 / (16 m)`` units for the largest value, a
        resolution of 1e-11 of it for a million points (finer than float32).
        """
        k = values.shape[0]
        nx, ny = self.grid.shape
        fixed = values.device.type in ("cuda", "mps")
        if fixed:
            shares = 16 * max(values.shape[1], 1)
            vmax = values.abs().amax().clamp_min(torch.finfo(values.dtype).tiny)
            bits = 62 - math.ceil(math.log2(shares)) - torch.ceil(torch.log2(vmax))
            scale = torch.exp2(bits.clamp(-100, 100))  # finite in float32, even for zeros
        fx, fy = torch.floor(px), torch.floor(py)
        wx, wy = m4p_weights(px - fx), m4p_weights(py - fy)
        ix = fx.to(torch.int64) - 1
        iy = fy.to(torch.int64) - 1
        kinds = [boundary_kind(b) for b in self.grid.boundaries]
        acc = torch.int64 if fixed else values.dtype
        out = torch.zeros((k, nx * ny), dtype=acc, device=values.device)
        for a in range(4):
            for b in range(4):
                i, j = ix + a, iy + b
                w = wx[a] * wy[b]
                if kinds[0] == "open":
                    w = torch.where((i >= 0) & (i < nx), w, 0)
                if kinds[1] == "open":
                    w = torch.where((j >= 0) & (j < ny), w, 0)
                flat = node_index(i, nx, kinds[0]) * ny + node_index(j, ny, kinds[1])
                share = w * values
                if fixed:
                    share = torch.round(share * scale).to(torch.int64)
                out.index_add_(1, flat, share)
        if fixed:
            out = out.to(values.dtype) / scale
        return out.reshape(k, nx, ny)

    def curl(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """See vicflow.obstacles.curl."""
        bx, by = self.grid.boundaries
        return (first_difference(v, 0, bx) - first_difference(u, 1, by)) / self.grid.h

    def velocity(self, omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for axis, kind in enumerate(self.grid.boundaries):
            if kind == "wall":
                omega = odd_extension(omega, axis)
            elif kind == "open":
                pad = self._extended_shape[axis] - omega.shape[axis]
                omega = torch.nn.functional.pad(omega, (0, pad) if axis else (0, 0, 0, pad))
        w = torch.fft.rfft2(omega)
        nx, ny = self.grid.shape
        u = torch.fft.irfft2(w * self._u_sym, s=self._extended_shape)[:nx, :ny]
        v = torch.fft.irfft2(w * self._v_sym, s=self._extended_shape)[:nx, :ny]
        return u.contiguous(), v.contiguous()

    def diffuse(
        self, field: torch.Tensor, nu: float, dt: float, h: float, zero_outside: bool = False
    ) -> torch.Tensor:
        if nu <= 0:
            return field.clone()
        mult = dt * nu / h**2
        nsub = 1 + int(mult / MAX_DIFFUSION_NUMBER)
        m = mult / nsub
        f = field.clone()
        bx, by = self.grid.boundaries
        ax = f.dim() - 2  # the x axis: fields may be stacked, (k, nx, ny)
        for _ in range(nsub):
            f += m * (
                second_difference(f, ax, bx, zero_outside)
                + second_difference(f, ax + 1, by, zero_outside)
            )
        return f

    def _advect_pytorch(
        self,
        fields: torch.Tensor,
        vel_now: Velocity,
        vel_mid: Velocity,
        vel_end: Velocity,
        s: float,
        ix: torch.Tensor | None = None,
        iy: torch.Tensor | None = None,
        boundaries: tuple | None = None,
        limit_from: int | None = None,
        zero_outside: int = 0,
    ) -> torch.Tensor:
        """RK4 backtrace from every node, then M4' interpolation of the fields.

        Same arguments as the fused kernels: velocities at t, t + dt/2 and
        t + dt, ``s = dt / h``, the first limited field and the number of
        fields that are zero beyond open ends. Works with displacements from
        the nodes.
        """
        if ix is None or iy is None:
            ix, iy = self._ix, self._iy
        if boundaries is None:
            boundaries = self.grid.boundaries
        now, mid = torch.stack(vel_now), torch.stack(vel_mid)
        k1 = vel_end
        k2 = interpolate(mid, -0.5 * s * k1[0], -0.5 * s * k1[1], ix, iy, boundaries)
        k3 = interpolate(mid, -0.5 * s * k2[0], -0.5 * s * k2[1], ix, iy, boundaries)
        k4 = interpolate(now, -s * k3[0], -s * k3[1], ix, iy, boundaries)
        dx = -s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        dy = -s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
        return interpolate(fields, dx, dy, ix, iy, boundaries, limit_from, zero_outside)

    def advect(
        self,
        fields,
        u,
        v,
        dt,
        h,
        u_prev=None,
        v_prev=None,
        limit_from=None,
        dt_prev=None,
        zero_outside=0,
    ):
        vel_now = (u, v)
        if u_prev is None or v_prev is None:
            vel_mid = vel_end = vel_now
        else:
            u_mid, u_end = extrapolate(u, u_prev, dt, dt_prev)
            v_mid, v_end = extrapolate(v, v_prev, dt, dt_prev)
            vel_mid, vel_end = (u_mid, v_mid), (u_end, v_end)
        if self._use_fused and self._on_device_float32(fields, u, v, u_prev, v_prev):
            s, bounds = dt / h, self.grid.boundaries
            return self._fused_advect(
                fields, vel_now, vel_mid, vel_end, s, bounds, limit_from, zero_outside
            )
        return self._advect_pytorch(
            fields,
            vel_now,
            vel_mid,
            vel_end,
            dt / h,
            limit_from=limit_from,
            zero_outside=zero_outside,
        )
