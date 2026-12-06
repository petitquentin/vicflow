"""NumPy backend: the reference implementation."""

from __future__ import annotations

import numpy as np

from .. import advect as _advect
from .. import buoyancy as _buoyancy
from .. import diffusion as _diffusion
from ..grid import Grid
from ..poisson import Poisson, Scheme


class NumpyBackend:
    name = "numpy"
    device = "cpu"

    def __init__(self, grid: Grid, poisson: Scheme, dtype=None) -> None:
        self.dtype = np.dtype(np.float64 if dtype is None else dtype)
        self.grid = grid
        self._poisson = Poisson(grid, poisson)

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
        return _buoyancy.baroclinic_source(rho, self.grid.h, buoyancy, gravity, self.grid.walls)

    def velocity(self, omega):
        return self._poisson.velocity(omega)

    def diffuse(self, field, nu, dt, h):
        return _diffusion.diffuse(field, nu, dt, h, self.grid.walls)

    def advect(self, fields, u, v, dt, h, u_prev=None, v_prev=None, limit_from=None, dt_prev=None):
        walls = self.grid.walls
        return _advect.advect(fields, u, v, dt, h, u_prev, v_prev, walls, limit_from, dt_prev)
