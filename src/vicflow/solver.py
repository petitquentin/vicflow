"""Time stepping."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .advect import advect
from .diffusion import diffuse
from .grid import Grid
from .poisson import PeriodicPoisson, Scheme


class Simulation:
    """2D incompressible flow in vorticity form on a doubly periodic grid.

    Each step follows vic2d's order of operations:

    1. diffuse the vorticity (explicit, sub-stepped),
    2. advect it semi-Lagrangially through the current velocity,
    3. solve for the new velocity.

    ``time_order`` sets how the velocity is treated during the advection
    backtrace. ``1`` freezes it over the step, exactly like vic2d: first order
    in time, and the kinetic energy drifts upwards at large time steps (about
    +10 % per unit time with a 1.4-cell step). ``2`` extrapolates it in time
    from the last two steps (the first step falls back to order 1): second
    order, and the energy follows the physical viscous decay at any time step.
    Order 1 is the default so that results match vic2d.

    This is the NumPy reference implementation: clear rather than fast.
    """

    def __init__(
        self,
        grid: Grid,
        vorticity: np.ndarray,
        *,
        viscosity: float,
        dt: float,
        freestream: tuple[float, float] = (0.0, 0.0),
        poisson: Scheme = "fd2",
        time_order: Literal[1, 2] = 1,
        dtype: np.dtype | type = np.float64,
    ) -> None:
        vorticity = np.array(vorticity, dtype=dtype)
        if vorticity.shape != grid.shape:
            raise ValueError(f"vorticity has shape {vorticity.shape}, grid is {grid.shape}")
        if time_order not in (1, 2):
            raise ValueError(f"time_order must be 1 or 2, got {time_order!r}")
        self.grid = grid
        self.viscosity = float(viscosity)
        self.dt = float(dt)
        self.freestream = (float(freestream[0]), float(freestream[1]))
        self.time_order = time_order
        self.poisson = PeriodicPoisson(grid, poisson)
        self.vorticity = vorticity
        self.time = 0.0
        self.step_count = 0
        self._update_velocity()
        self._u_prev: np.ndarray | None = None
        self._v_prev: np.ndarray | None = None

    def _update_velocity(self) -> None:
        u, v = self.poisson.velocity(self.vorticity)
        self.u = u + self.freestream[0]
        self.v = v + self.freestream[1]

    def step(self) -> None:
        w = diffuse(self.vorticity, self.viscosity, self.dt, self.grid.h)
        self.vorticity = advect(
            w[np.newaxis], self.u, self.v, self.dt, self.grid.h, self._u_prev, self._v_prev
        )[0]
        if self.time_order == 2:
            self._u_prev, self._v_prev = self.u, self.v
        self._update_velocity()
        self.time += self.dt
        self.step_count += 1

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.step()

    def kinetic_energy(self) -> float:
        """Kinetic energy per unit area, 0.5 * mean(u^2 + v^2), as in vic2d's stat.dat."""
        return 0.5 * float(np.mean(self.u**2 + self.v**2))

    def max_vorticity(self) -> float:
        return float(np.abs(self.vorticity).max())

    def max_speed(self) -> float:
        return float(np.sqrt(self.u**2 + self.v**2).max())
