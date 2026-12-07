"""NumPy backend: the reference implementation."""

from __future__ import annotations

import numpy as np

from .. import advect as _advect
from .. import buoyancy as _buoyancy
from .. import diffusion as _diffusion
from .. import obstacles as _obstacles
from ..grid import Grid
from ..poisson import Poisson, Scheme


class NumpyBackend:
    name = "numpy"
    device = "cpu"

    def __init__(self, grid: Grid, poisson: Scheme, dtype=None) -> None:
        self.dtype = np.dtype(np.float64 if dtype is None else dtype)
        self.grid = grid
        self._poisson = Poisson(grid, poisson, streamfunction=False)

    def asarray(self, a) -> np.ndarray:
        return np.array(a, dtype=self.dtype)

    def to_numpy(self, a) -> np.ndarray:
        return np.array(a, copy=True)

    def like(self, a) -> np.ndarray:
        """``a`` as an array of this backend, copied only if its type differs."""
        return np.asarray(a, dtype=self.dtype)

    def uniform(self, shape, seed: int) -> np.ndarray:
        """Random values in [-1, 1), the same for the same seed."""
        return np.random.default_rng(seed).uniform(-1.0, 1.0, shape).astype(self.dtype)

    def all_finite(self, arrays) -> list[bool]:
        return [bool(np.isfinite(a).all()) for a in arrays]

    def stack(self, arrays):
        return np.stack(arrays)

    def baroclinic(self, rho, buoyancy, gravity):
        return _buoyancy.baroclinic_source(
            rho, self.grid.h, buoyancy, gravity, self.grid.boundaries
        )

    def sample(self, fields, px, py):
        """Fields ``(k, nx, ny)`` at positions in grid-index units: ``(k, *px.shape)``."""
        return _advect.interpolate(fields, px, py, self.grid.boundaries)

    def deposit(self, values, px, py):
        """Values ``(k, m)`` at grid-index positions onto the nodes, ``(k, nx, ny)``."""
        return _advect.deposit(values, px, py, self.grid.shape, self.grid.boundaries)

    def curl(self, u, v):
        return _obstacles.curl(u, v, self.grid.h, self.grid.boundaries)

    def velocity(self, omega):
        return self._poisson.velocity(omega)

    def diffuse(self, field, nu, dt, h, zero_outside=False):
        return _diffusion.diffuse(field, nu, dt, h, self.grid.boundaries, zero_outside)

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
        bounds = self.grid.boundaries
        return _advect.advect(
            fields, u, v, dt, h, u_prev, v_prev, bounds, limit_from, dt_prev, zero_outside
        )
