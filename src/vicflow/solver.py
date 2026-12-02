"""Time stepping."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .backends import BackendName, get_backend
from .grid import Grid
from .poisson import Scheme
from .walls import apply_no_slip, set_wall_vorticity, vic2d_mean

Limiter = Literal["none", "scalars", "all"]
# index of the first advected field the limiter clips (vorticity, then scalars)
LIMIT_FROM = {"none": None, "scalars": 1, "all": 0}


def _shape(a) -> tuple[int, ...]:
    return tuple(a.shape) if hasattr(a, "shape") else np.shape(a)


class Simulation:
    """2D incompressible flow in vorticity form, periodic or between walls.

    Each step follows vic2d's order of operations:

    0. with a density field: add the vorticity buoyancy creates over the step,
    1. set the vorticity on the walls from the current velocity (no-slip),
    2. diffuse the vorticity (explicit, sub-stepped): this is how the walls
       feed vorticity into the fluid; diffuse the density and the color,
    3. advect them all semi-Lagrangially through the current velocity,
    4. set the wall vorticity again (as vic2d does, from the same velocity),
    5. solve for the new velocity, zero on the walls.

    Walls are set on the grid (``Grid(..., x_boundary="wall")``); they are
    fixed and no-slip. A ``freestream`` component must be zero across walls.
    The freestream is added to the velocity induced by the vorticity, which
    has zero mean on doubly periodic grids. vic2d instead sets the mean
    velocity along each periodic axis to the freestream, with the mean taken
    over its own nodes: a duplicated first node, and wall nodes counted with
    their slip velocity. That differs by O(h) (0.4 % of the freestream in a
    256-cell channel) and depends on where the grid's origin is, so a shifted
    initial condition no longer gives a shifted flow. ``vic2d_mean_flow=True``
    reproduces it, to compare with vic2d.

    ``time_order`` sets how the velocity is treated during the advection
    backtrace. ``1`` freezes it over the step, exactly like vic2d: first order
    in time, and the kinetic energy drifts upwards at large time steps (about
    +10 % per unit time with a 1.4-cell step). ``2`` extrapolates it in time
    from the last two steps (the first step falls back to order 1): second
    order, and the energy follows the physical viscous decay at any time step.
    Order 2 is the default: it costs about 25 % more per step, but order 1
    can blow up next to walls at large time steps. Pass ``time_order=1`` to
    match vic2d.

    A ``density`` field (optional) is carried by the flow, diffuses with
    ``diffusivity`` and creates vorticity through buoyancy (Boussinesq):
    ``d(omega)/dt += buoyancy * (g_y d(rho)/dx - g_x d(rho)/dy)``. With the
    default ``gravity = (0, -1)``, positive density is heavy and sinks.
    vic2d uses the same formula with gravity ``(0, 1)`` by default, so its
    positive ``-t`` scalar rises (a temperature): pass ``gravity=(0, 1)`` to
    reproduce a vic2d run. ``diffusivity`` defaults to the viscosity (Prandtl
    number 1), where vic2d's ``-td`` defaults to 1e-3. Like vic2d's, the wall
    diffusion stencil does not conserve the density exactly.

    A ``color`` field (optional), of shape ``(channels, nx, ny)``, is a stack
    of passive scalars: carried by the flow and diffused with
    ``color_diffusivity``, without acting on it. Three channels make an RGB
    image (see ``vicflow.image`` to read and write PNGs), but any number
    works, e.g. one channel per dye. Each channel is treated exactly like the
    density, in the same advection pass. ``color_diffusivity`` defaults to
    the viscosity, like ``diffusivity``; vic2d's ``-cd`` defaults to 1e-3.

    ``limiter`` clips the M4' interpolation of the advection to the range of
    the nearest 4 nodes (see ``vicflow.advect``), which removes the over- and
    undershoots M4' creates at sharp fronts. ``"scalars"`` limits the density
    and the color (sharp interfaces stay within their initial range, without
    grid-scale ripples) and leaves the vorticity alone; ``"all"`` limits the vorticity
    too, at the price of extra numerical dissipation. ``"scalars"`` is the
    default; vic2d has no limiter (``"none"``). With walls and a nonzero diffusivity, vic2d's
    wall diffusion stencil is not monotone either and can still push the
    density slightly out of its range on the walls (by 2 % over 3000 steps
    of a 512 x 256 Rayleigh-Taylor run, against a factor 9 without limiter).

    ``backend`` chooses where the computation runs: ``"numpy"`` (reference,
    CPU, float64 by default) or ``"torch"`` (CUDA, Apple MPS or CPU, picked
    automatically unless ``device`` is given; float32 by default). The fields
    ``vorticity``, ``u``, ``v``, ``density`` and ``color`` are arrays of that
    backend; use ``to_numpy`` to get NumPy copies.

    To replay a vic2d run, pass ``gravity=(0, 1)``, ``vic2d_mean_flow=True``,
    ``time_order=1`` and ``limiter="none"``.

    ``vorticity``, ``density`` and ``color`` can be replaced between steps
    (``sim.vorticity = w``): the new field is checked, copied, and the
    velocity is recomputed from it. Changing them in place
    (``sim.vorticity[...] += ...``) does not update the velocity; assign
    the whole field instead. ``u`` and ``v`` are read-only.
    """

    def __init__(
        self,
        grid: Grid,
        vorticity: np.ndarray,
        *,
        viscosity: float,
        dt: float,
        density: np.ndarray | None = None,
        diffusivity: float | None = None,
        color: np.ndarray | None = None,
        color_diffusivity: float | None = None,
        buoyancy: float = 1.0,
        gravity: tuple[float, float] = (0.0, -1.0),
        freestream: tuple[float, float] = (0.0, 0.0),
        poisson: Scheme = "fd2",
        time_order: Literal[1, 2] = 2,
        backend: BackendName = "numpy",
        device: str | None = None,
        dtype: np.dtype | type | None = None,
        vic2d_mean_flow: bool = False,
        limiter: Limiter = "scalars",
    ) -> None:
        if np.shape(vorticity) != grid.shape:
            raise ValueError(f"vorticity has shape {np.shape(vorticity)}, grid is {grid.shape}")
        if density is not None and np.shape(density) != grid.shape:
            raise ValueError(f"density has shape {np.shape(density)}, grid is {grid.shape}")
        if density is None and (
            diffusivity is not None or buoyancy != 1.0 or tuple(gravity) != (0.0, -1.0)
        ):
            raise ValueError("diffusivity, buoyancy and gravity need a density field")
        if color is not None and (
            np.ndim(color) != 3 or np.shape(color)[1:] != grid.shape or len(color) == 0
        ):
            raise ValueError(
                f"color has shape {np.shape(color)}, expected (channels, *{grid.shape}); "
                "add a leading axis for a single channel: color[None]"
            )
        if color is None and color_diffusivity is not None:
            raise ValueError("color_diffusivity needs a color field")
        if limiter not in LIMIT_FROM:
            raise ValueError(f"limiter must be one of {tuple(LIMIT_FROM)}, got {limiter!r}")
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
        self.vic2d_mean_flow = bool(vic2d_mean_flow)
        self.limiter = limiter
        self.backend = get_backend(backend, grid, poisson, dtype, device)
        self._vorticity = self.backend.asarray(vorticity)
        self._density = None if density is None else self.backend.asarray(density)
        self.diffusivity = self.viscosity if diffusivity is None else float(diffusivity)
        self._color = None if color is None else self.backend.asarray(color)
        self.color_diffusivity = (
            self.viscosity if color_diffusivity is None else float(color_diffusivity)
        )
        self.buoyancy = float(buoyancy)
        self.gravity = (float(gravity[0]), float(gravity[1]))
        self.time = 0.0
        self.step_count = 0
        self._u_prev = None
        self._v_prev = None
        self._update_velocity()

    @property
    def vorticity(self):
        return self._vorticity

    @vorticity.setter
    def vorticity(self, value) -> None:
        if _shape(value) != self.grid.shape:
            raise ValueError(f"vorticity has shape {_shape(value)}, grid is {self.grid.shape}")
        self._vorticity = self.backend.asarray(value)
        # the velocity of the previous step no longer belongs to this flow
        self._u_prev = self._v_prev = None
        self._update_velocity()

    @property
    def density(self):
        return self._density

    @density.setter
    def density(self, value) -> None:
        if self._density is None:
            raise ValueError("this simulation has no density: pass one to Simulation()")
        if _shape(value) != self.grid.shape:
            raise ValueError(f"density has shape {_shape(value)}, grid is {self.grid.shape}")
        self._density = self.backend.asarray(value)

    @property
    def color(self):
        return self._color

    @color.setter
    def color(self, value) -> None:
        if self._color is None:
            raise ValueError("this simulation has no color: pass one to Simulation()")
        if _shape(value) != tuple(self._color.shape):
            raise ValueError(
                f"color has shape {_shape(value)}, expected {tuple(self._color.shape)}"
            )
        self._color = self.backend.asarray(value)

    @property
    def u(self):
        """x velocity at the nodes (read-only)."""
        return self._u

    @property
    def v(self):
        """y velocity at the nodes (read-only)."""
        return self._v

    def _update_velocity(self) -> None:
        u, v = self.backend.velocity(self._vorticity)
        shift = list(self.freestream)
        if self.vic2d_mean_flow:
            for axis, c in enumerate((u, v)):
                if not self.grid.walls[axis]:
                    shift[axis] -= vic2d_mean(c, self.grid, axis)
        self._u = u + shift[0]
        self._v = v + shift[1]
        apply_no_slip(self._u, self._v, self.grid)

    def step(self) -> None:
        b, g, h = self.backend, self.grid, self.grid.h
        walled = any(g.walls)
        w, rho, color = self._vorticity, self._density, self._color
        if rho is not None:
            w = w + self.dt * b.baroclinic(rho, self.buoyancy, self.gravity)
        elif walled:
            w = b.asarray(w)  # a copy: the previous state may be held by the caller
        if walled:
            set_wall_vorticity(w, self.u, self.v, g)
        w = b.diffuse(w, self.viscosity, self.dt, h)
        fields = [w]
        if rho is not None:
            fields.append(b.diffuse(rho, self.diffusivity, self.dt, h))
        if color is not None:
            first_color = len(fields)
            fields.extend(b.diffuse(color, self.color_diffusivity, self.dt, h))
        u_prev, v_prev, limit_from = self._u_prev, self._v_prev, LIMIT_FROM[self.limiter]
        fields = b.advect(b.stack(fields), self.u, self.v, self.dt, h, u_prev, v_prev, limit_from)
        w = fields[0]
        if walled:
            set_wall_vorticity(w, self.u, self.v, g)
        self._vorticity = w
        if rho is not None:
            self._density = fields[1]
        if color is not None:
            self._color = fields[first_color:]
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
