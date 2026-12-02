"""Time stepping."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .backends import BackendName, get_backend
from .grid import Grid
from .poisson import Scheme
from .walls import apply_no_slip, set_wall_vorticity


class Simulation:
    """2D incompressible flow in vorticity form, periodic or between walls.

    Each step follows vic2d's order of operations:

    1. set the vorticity on the walls from the current velocity (no-slip),
    2. diffuse the vorticity (explicit, sub-stepped): this is how the walls
       feed vorticity into the fluid,
    3. advect it semi-Lagrangially through the current velocity,
    4. set the wall vorticity again (as vic2d does, from the same velocity),
    5. solve for the new velocity, zero on the walls.

    Walls are set on the grid (``Grid(..., x_boundary="wall")``); they are
    fixed and no-slip. A ``freestream`` component must be zero across walls.
    One known difference with vic2d: with a periodic axis and walls on the
    other, vic2d shifts the velocity along the periodic axis by its mean,
    slip velocities on the wall nodes included (``find_vels_2d``), an O(h)
    shift (0.4 % of a freestream at 256 cells); vicflow does not.

    ``time_order`` sets how the velocity is treated during the advection
    backtrace. ``1`` freezes it over the step, exactly like vic2d: first order
    in time, and the kinetic energy drifts upwards at large time steps (about
    +10 % per unit time with a 1.4-cell step). ``2`` extrapolates it in time
    from the last two steps (the first step falls back to order 1): second
    order, and the energy follows the physical viscous decay at any time step.
    Order 1 is the default so that results match vic2d.

    ``backend`` chooses where the computation runs: ``"numpy"`` (reference,
    CPU, float64 by default) or ``"torch"`` (CUDA, Apple MPS or CPU, picked
    automatically unless ``device`` is given; float32 by default). The fields
    ``vorticity``, ``u`` and ``v`` are arrays of that backend; use
    ``to_numpy`` to get NumPy copies.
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
        backend: BackendName = "numpy",
        device: str | None = None,
        dtype: np.dtype | type | None = None,
    ) -> None:
        if np.shape(vorticity) != grid.shape:
            raise ValueError(f"vorticity has shape {np.shape(vorticity)}, grid is {grid.shape}")
        if time_order not in (1, 2):
            raise ValueError(f"time_order must be 1 or 2, got {time_order!r}")
        for axis, wall in enumerate(grid.walls):
            if wall and freestream[axis] != 0:
                raise ValueError(f"freestream {freestream} goes through the walls of axis {axis}")
        self.grid = grid
        self.viscosity = float(viscosity)
        self.dt = float(dt)
        self.freestream = (float(freestream[0]), float(freestream[1]))
        self.time_order = time_order
        self.backend = get_backend(backend, grid, poisson, dtype, device)
        self.vorticity = self.backend.asarray(vorticity)
        self.time = 0.0
        self.step_count = 0
        self._update_velocity()
        self._u_prev = None
        self._v_prev = None

    def _update_velocity(self) -> None:
        u, v = self.backend.velocity(self.vorticity)
        self.u = u + self.freestream[0]
        self.v = v + self.freestream[1]
        apply_no_slip(self.u, self.v, self.grid)

    def step(self) -> None:
        b, g, h = self.backend, self.grid, self.grid.h
        walled = any(g.walls)
        if walled:
            # on a copy: the previous state may be held by the caller
            self.vorticity = b.asarray(self.vorticity)
            set_wall_vorticity(self.vorticity, self.u, self.v, g)
        w = b.diffuse(self.vorticity, self.viscosity, self.dt, h)
        w = b.advect(w[None], self.u, self.v, self.dt, h, self._u_prev, self._v_prev)[0]
        if walled:
            set_wall_vorticity(w, self.u, self.v, g)
        self.vorticity = w
        if self.time_order == 2:
            self._u_prev, self._v_prev = self.u, self.v
        self._update_velocity()
        self.time += self.dt
        self.step_count += 1

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.step()

    def to_numpy(self, array) -> np.ndarray:
        """A NumPy copy of one of the simulation's arrays (e.g. ``sim.vorticity``)."""
        return self.backend.to_numpy(array)

    def kinetic_energy(self) -> float:
        """Kinetic energy per unit area, as in vic2d's stat.dat.

        0.5 * mean(u^2 + v^2) over the cells: the trapezoidal rule, where
        wall nodes count for half (they are shared with the outside).
        """
        e = self.u**2 + self.v**2
        wx, wy = self.grid.walls
        e = e[1:-1].sum(0) + 0.5 * (e[0] + e[-1]) if wx else e.sum(0)
        e = e[1:-1].sum() + 0.5 * (e[0] + e[-1]) if wy else e.sum()
        return 0.5 * float(e) / (self.grid.nx * self.grid.ny)

    def max_vorticity(self) -> float:
        return float(abs(self.vorticity).max())

    def max_speed(self) -> float:
        return float((self.u**2 + self.v**2).max()) ** 0.5
