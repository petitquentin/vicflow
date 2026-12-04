"""Time stepping."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .backends import BackendName, get_backend
from .grid import Grid
from .poisson import Scheme
from .walls import apply_no_slip, set_wall_vorticity, vic2d_mean

Limiter = Literal["none", "scalars", "all"]
# index of the first advected field the limiter clips (vorticity, then scalars)
LIMIT_FROM = {"none": None, "scalars": 1, "all": 0}
# largest growth of the adaptive time step from one step to the next (vic2d's)
MAX_DT_GROWTH = 1.4
# A step shorter than this fraction of the planned one (the end of a
# run_until, an explicit step(dt)) does not become the reference of the time
# extrapolations: over a very short interval, the change of the velocity is
# mostly round-off, which extrapolating far ahead would amplify.
SHORT_STEP = 0.25
# beyond this ratio of the step to the time since the reference velocity, the
# backtrace freezes the velocity (order 1) for that step instead of extrapolating
MAX_EXTRAPOLATION = 4.0
# run_until ends without stepping when less than this fraction of a step remains
LEFTOVER = 1e-9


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

    ``dt`` is the time step. With ``courant``, it becomes the largest one:
    each step is shortened so that the fastest fluid moves at most
    ``courant`` cells, ``max|u| * dt <= courant * h``. The maximum speed is
    extrapolated linearly in time to the end of the step from its rate of
    change over the previous step, so an accelerating flow is caught one step
    early, and the step grows by at most a factor 1.4 from one step to the
    next. The advection is stable at any step; ``courant`` bounds
    its error, and order 1 needs a smaller value than order 2 next to walls.
    vic2d's ``-constcn`` uses the same units (cells per step) with a
    different rule (a running average of the speed over a few steps), so
    its time steps are not reproduced exactly. ``last_dt`` is the step the
    last ``step()`` took; ``run_until(t)`` shortens the last steps to land
    exactly on ``t``. An adaptive step reads the maximum speed back from the
    device at every step.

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
        courant: float | None = None,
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
        if not dt > 0:
            raise ValueError(f"dt must be positive, got {dt!r}")
        if courant is not None and not courant > 0:
            raise ValueError(f"courant must be positive, got {courant!r}")
        if time_order not in (1, 2):
            raise ValueError(f"time_order must be 1 or 2, got {time_order!r}")
        for axis, wall in enumerate(grid.walls):
            if wall and freestream[axis] != 0:
                raise ValueError(f"freestream {freestream} goes through the walls of axis {axis}")
        self.grid = grid
        self.viscosity = float(viscosity)
        self.dt = float(dt)
        self.courant = None if courant is None else float(courant)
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
        self.last_dt: float | None = None
        # Reference state of the time extrapolations: the velocity (with
        # time_order=2) and its maximum (with courant) at the start of the
        # last step that was not short, and the time elapsed since then.
        self._u_prev = None
        self._v_prev = None
        self._vmax_prev: float | None = None
        self._prev_span: float | None = None
        # the last step the adaptive rule chose, for its growth limit
        self._planned_dt: float | None = None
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
        self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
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

    def _plan(self) -> tuple[float, float | None]:
        """The time step the next step takes, and the maximum speed now."""
        if self.courant is None:
            return self.dt, None
        vmax = self.max_speed()
        if not math.isfinite(vmax):
            raise FloatingPointError(
                f"the velocity is not finite at step {self.step_count}: the run blew up"
            )
        limit = self.courant * self.grid.h
        dt = self.dt
        if self._planned_dt is not None:
            dt = min(dt, MAX_DT_GROWTH * self._planned_dt)
        if vmax * dt > limit:
            dt = limit / vmax
        if self._vmax_prev is not None and vmax > self._vmax_prev:
            # accelerating: the speed it will reach at the end of this step
            vmax_end = vmax + (vmax - self._vmax_prev) / self._prev_span * dt
            if vmax_end * dt > limit:
                dt = limit / vmax_end
        return dt, vmax

    def step(self, dt: float | None = None) -> None:
        """Advance by one time step: ``dt`` if given, else the usual one."""
        planned, vmax = self._plan()
        if dt is None:
            dt = planned
        elif not dt > 0:
            raise ValueError(f"dt must be positive, got {dt!r}")
        self._step(float(dt), planned, vmax)

    def _step(self, dt: float, planned: float, vmax: float | None) -> None:
        b, g, h = self.backend, self.grid, self.grid.h
        walled = any(g.walls)
        w, rho, color = self._vorticity, self._density, self._color
        if rho is not None:
            w = w + dt * b.baroclinic(rho, self.buoyancy, self.gravity)
        elif walled:
            w = b.asarray(w)  # a copy: the previous state may be held by the caller
        if walled:
            set_wall_vorticity(w, self.u, self.v, g)
        w = b.diffuse(w, self.viscosity, dt, h)
        fields = [w]
        if rho is not None:
            fields.append(b.diffuse(rho, self.diffusivity, dt, h))
        if color is not None:
            first_color = len(fields)
            fields.extend(b.diffuse(color, self.color_diffusivity, dt, h))
        u_prev = v_prev = dt_prev = None
        if self._u_prev is not None and dt <= MAX_EXTRAPOLATION * self._prev_span:
            u_prev, v_prev, dt_prev = self._u_prev, self._v_prev, self._prev_span
        limit_from = LIMIT_FROM[self.limiter]
        fields = b.advect(
            b.stack(fields), self.u, self.v, dt, h, u_prev, v_prev, limit_from, dt_prev
        )
        w = fields[0]
        if walled:
            set_wall_vorticity(w, self.u, self.v, g)
        self._vorticity = w
        if rho is not None:
            self._density = fields[1]
        if color is not None:
            self._color = fields[first_color:]
        if dt >= SHORT_STEP * planned:
            # this step's start becomes the reference
            if self.time_order == 2:
                self._u_prev, self._v_prev = self.u, self.v
            self._vmax_prev, self._prev_span = vmax, dt
        elif self._prev_span is not None:
            self._prev_span += dt  # the reference is now further back
        self._update_velocity()
        self.time += dt
        self.step_count += 1
        self.last_dt = dt
        self._planned_dt = planned

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.step()

    def run_until(self, time: float) -> int:
        """Step until ``self.time`` is ``time``; returns the number of steps.

        The last steps are shortened to land exactly on ``time``: the last
        one if the remaining time fits in a step, the last two (equal) if it
        fits in two. A remainder below a billionth of a step (rounding) is
        skipped. The adaptive step's growth limit counts from the step it
        planned, not the shortened one.
        """
        if not math.isfinite(time):
            raise ValueError(f"time must be finite, got {time!r}")
        steps = 0
        while self.time < time:
            planned, vmax = self._plan()
            remaining = time - self.time
            if remaining <= LEFTOVER * planned:
                self.time = float(time)
                break
            if remaining <= planned:
                dt = remaining
            elif remaining < 2 * planned:
                dt = remaining / 2
            else:
                dt = planned
            self._step(dt, planned, vmax)
            if dt == remaining:
                self.time = float(time)  # no rounding left over
            steps += 1
        return steps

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
