"""Time stepping."""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
import warnings
import zipfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from .backends import BackendName, get_backend
from .grid import Grid
from .obstacles import check_obstacle
from .particles import Particles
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
# the momentum an obstacle removes is summed on the device, and added to a
# float64 total on the host every this many steps (one read back each time)
IMPULSE_FOLD = 64


# save files: an npz archive whose "header" entry is a JSON string
FILE_FORMAT = "vicflow.Simulation"
# Format 2 adds the obstacle array, open boundaries and particles to format 1.
# A file is written in format 1 when it has none of them, so that older
# versions read it.
FILE_VERSION = 2
PARTICLE_ARRAYS = (
    "particle_position",
    "particle_velocity",
    "particle_tau",
    "particle_settling",
    "particle_speed",
    "particle_mass",
    "particle_marked",
    "particle_color",
)
FILE_ARRAYS = (
    "vorticity",
    "density",
    "color",
    "obstacle",
    "u_prev",
    "v_prev",
    "particle_feedback",
    *PARTICLE_ARRAYS,
)
# The parameters a format 1 file holds; the optional ones only with a density
# or a color. load() reads files through this table, not through the
# signature of Simulation: when Simulation gains a parameter, a format 1 file
# must resume with the behaviour it was saved with, so give the new
# parameter its old behaviour explicitly in _parameters_v1 rather than
# letting it take its new default.
PARAMETERS_V1 = (
    "viscosity",
    "dt",
    "buoyancy",
    "gravity",
    "freestream",
    "poisson",
    "time_order",
    "vic2d_mean_flow",
    "limiter",
    "courant",
    "check_finite_every",
)
OPTIONAL_PARAMETERS_V1 = ("diffusivity", "color_diffusivity")
# the other sections of a format 1 header and the keys load() reads in them
HEADER_KEYS_V1 = {
    "grid": ("nx", "ny", "x_boundary", "y_boundary"),
    "state": (
        "time",
        "step_count",
        "last_dt",
        "vmax_prev",
        "prev_span",
        "planned_dt",
        "last_finite_step",
    ),
    "saved_from": ("backend", "device", "dtype", "fused_kernel", "use_fused_kernel"),
}


def _parameters_v1(params: dict, path) -> dict:
    """``Simulation`` arguments from the parameters of a format 1 file."""
    unknown = set(params) - set(PARAMETERS_V1) - set(OPTIONAL_PARAMETERS_V1)
    missing = set(PARAMETERS_V1) - set(params)
    if unknown or missing:
        raise ValueError(
            f"{path}: malformed format 1 parameters "
            f"(unknown: {sorted(unknown)}, missing: {sorted(missing)})"
        )
    kwargs = dict(params)
    kwargs["gravity"] = tuple(params["gravity"])
    kwargs["freestream"] = tuple(params["freestream"])
    return kwargs


class SimulationDiverged(FloatingPointError):
    """The simulation blew up: some of its fields are no longer finite.

    ``step`` and ``time`` are where it was found, ``fields`` the names of
    the fields with NaNs or infinities, and ``last_finite_step`` the last
    step at which every field was checked finite (``None`` if none was).
    ``reason`` replaces "not finite" in the message when the fields are
    finite but the run has blown up all the same (a speed whose square
    overflows).
    """

    def __init__(
        self,
        step: int,
        time: float,
        fields: list[str],
        last_finite_step: int | None,
        reason: str | None = None,
    ) -> None:
        self.step, self.time, self.fields = step, time, fields
        self.last_finite_step = last_finite_step
        self.reason = reason
        since = "" if last_finite_step is None else f", still finite at step {last_finite_step}"
        what = reason or f"{', '.join(fields)} not finite"
        super().__init__(
            f"the simulation blew up: {what} at step {step} "
            f"(t = {time:g}{since}). A smaller dt, courant=..., time_order=2 or more "
            "viscosity usually help; resume from a file saved before it."
        )

    def __reduce__(self):  # picklable, e.g. raised in a multiprocessing worker
        args = (self.step, self.time, self.fields, self.last_finite_step, self.reason)
        return (type(self), args)


def _read_file(path) -> tuple[dict, dict]:
    """The header and the arrays of a save file, checked."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            if "header" not in npz.files:
                raise ValueError(f"{path} is not a vicflow simulation file (no header)")
            header = json.loads(npz["header"].item())
            if not isinstance(header, dict) or header.get("format") != FILE_FORMAT:
                raise ValueError(f"{path} is not a vicflow simulation file")
            version = header.get("format_version")
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise ValueError(f"{path}: bad format version {version!r}")
            if version > FILE_VERSION:
                raise ValueError(
                    f"{path} was written by vicflow {header.get('vicflow_version')} in file "
                    f"format {version}; this version reads format {FILE_VERSION} and older: "
                    "upgrade vicflow"
                )
            arrays = {n: npz[n] for n in FILE_ARRAYS if n in npz.files}
        for key in ("grid", "parameters", "state", "saved_from"):
            if not isinstance(header.get(key), dict):
                raise ValueError(f"{path}: the header has no {key!r}")
        for key, required in HEADER_KEYS_V1.items():
            missing = set(required) - set(header[key])
            if missing or (key == "grid" and set(header[key]) != set(required)):
                raise ValueError(f"{path}: malformed {key!r} in the header: {header[key]}")
        if "vorticity" not in arrays:
            raise ValueError(f"{path}: no vorticity")
        for name, a in arrays.items():
            if not np.issubdtype(a.dtype, np.floating):
                raise ValueError(f"{path}: {name} has dtype {a.dtype}, expected floats")
    except FileNotFoundError:
        raise
    except ValueError as e:
        if str(path) in str(e):
            raise
        raise ValueError(f"{path} is not a readable vicflow simulation file: {e}") from e
    except (OSError, EOFError, KeyError, TypeError, zipfile.BadZipFile) as e:
        raise ValueError(
            f"{path} is not a readable vicflow simulation file (corrupted or truncated?): {e!r}"
        ) from e
    return header, arrays


def _same_device(device, saved: str) -> bool:
    """Whether a backend's device is the one a file was saved from ("cuda" is "cuda:0")."""
    if str(device) == saved:
        return True
    try:
        import torch

        a, b = torch.device(device), torch.device(saved)
    except (ImportError, RuntimeError):
        return False
    return a.type == b.type and (a.index or 0) == (b.index or 0)


def _fsync_directory(directory: Path) -> None:
    """Flush a rename to disk (POSIX; elsewhere, and where unsupported, skipped)."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _check_every(every) -> None:
    if isinstance(every, bool) or not isinstance(every, (int, np.integer)) or every < 1:
        raise ValueError(f"every must be a positive number of steps, got {every!r}")


def _shape(a) -> tuple[int, ...]:
    return tuple(a.shape) if hasattr(a, "shape") else np.shape(a)


def _numpy(a) -> np.ndarray:
    """An array or a tensor (on any device) as a NumPy array, for checks."""
    if hasattr(a, "detach"):
        return a.detach().cpu().numpy()
    return np.asarray(a)


class Simulation:
    """2D incompressible flow in vorticity form, periodic, between walls or open.

    Each step follows vic2d's order of operations:

    0. with a density field: add the vorticity buoyancy creates over the step;
       with an obstacle, the vorticity of the velocity it removed (below),
    1. set the vorticity on the walls from the current velocity (no-slip),
    2. diffuse the vorticity (explicit, sub-stepped): this is how the walls
       feed vorticity into the fluid; diffuse the density and the color,
    3. advect them all semi-Lagrangially through the current velocity,
    4. set the wall vorticity again (as vic2d does, from the same velocity),
    5. solve for the new velocity, zero on the walls (and in obstacles).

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

    Open axes (``Grid(..., x_boundary="open")``) are a window on an
    unbounded plane: the velocity is that of the vorticity inside the window
    alone, with no condition on the edges, and fluid flows freely in and out
    (a ``freestream`` may cross them). There is no vorticity outside: what
    flows in has none, and vortices crossing an edge fade from the solution
    as they leave. The density and the color that flow in take the values
    on the edge (zero gradient), so color bands on the inflow side keep
    feeding in. vic2d's ``-open`` is open on every side, with another
    method (a treecode for the edge values); here any axis can be open, and
    the other one periodic or walled (a channel). ``vic2d_mean_flow`` and
    the ``"spectral"`` Poisson scheme need periodic or walled axes.

    ``obstacle`` (optional) is a solid fraction on the nodes, 1 in the solid
    and 0 in the fluid, with a smoothed edge (see ``vicflow.scenes.disk``):
    fixed solid bodies anywhere in the flow, by Brinkman penalization (see
    :mod:`vicflow.obstacles`). After each velocity solve, the velocity is
    multiplied by ``1 - obstacle``, so ``u`` and ``v`` vanish in the solid,
    and the vorticity this removes enters the next step: no extra Poisson
    solve. The fluid slips slightly along the surface, by about
    ``sqrt(viscosity * dt)``. :meth:`obstacle_impulse` gives the drag and
    lift. The density and color are left as they are inside the solid.
    Replacing ``sim.obstacle`` between steps moves it (the velocity is
    recomputed, and the next step does not extrapolate it in time).
    vic2d's masks (``-m``, ``-mf``) iterate the same correction with up to
    100 Poisson solves per step.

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

    ``particles`` (optional, also ``sim.particles``) is a
    :class:`vicflow.particles.Particles` set the flow carries: tracers, or
    heavy particles that lag and settle (along ``gravity``, which may be set
    without a density then). They are moved at the end of each step, with
    the velocity at its start and at its end (second order); they do not
    enter obstacles. :class:`vicflow.particles.Trails` draws their paths.
    Particles with a ``mass`` act on the flow: the fluid takes the opposite
    of their drag, spread onto the nodes around them, and its curl enters
    the next step (like the obstacles' correction: no extra Poisson solve).
    The simulation keeps a copy of the particles it is given.

    ``sources`` (also ``sim.sources``, a list that can change between
    steps) add to the fields during the run: vorticity to stir, dye or
    heat to inject, a target to relax to. Each is a callable
    ``source(sim, dt)`` returning the change it makes over the step; see
    :mod:`vicflow.sources` for the protocol and ready-made ones. Their
    changes enter the step with the buoyancy, before diffusion and
    advection: no extra Poisson solve, first order in time.

    ``run`` and ``run_until`` take a ``callback(sim)``, called every
    ``every`` steps (when ``step_count`` is a multiple of it), e.g. to save
    a checkpoint or report progress. :meth:`frames` steps to evenly spaced
    times, for the images of an animation.

    Every ``check_finite_every`` steps (100 by default; ``None`` or 0 turns
    it off), the fields are checked for NaNs and infinities, which raises
    :class:`SimulationDiverged` instead of carrying on with a broken flow.
    Each check reads one value back from the device. With ``courant``, the
    maximum speed read at every step catches a blow-up at once.

    ``save(path)`` writes the whole state to a file and
    ``Simulation.load(path)`` resumes from it: on the same backend, device
    and dtype, ``run(n)`` after a load gives the same result, bit for bit,
    as running on without saving.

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
        check_finite_every: int | None = 100,
        sources: Sequence[Callable] = (),
        obstacle: np.ndarray | None = None,
        particles: Particles | None = None,
    ) -> None:
        if np.shape(vorticity) != grid.shape:
            raise ValueError(f"vorticity has shape {np.shape(vorticity)}, grid is {grid.shape}")
        if density is not None and np.shape(density) != grid.shape:
            raise ValueError(f"density has shape {np.shape(density)}, grid is {grid.shape}")
        if density is None and (diffusivity is not None or buoyancy != 1.0):
            raise ValueError("diffusivity and buoyancy need a density field")
        if density is None and particles is None and tuple(gravity) != (0.0, -1.0):
            raise ValueError("gravity needs a density field or particles (their settling)")
        if color is not None and (
            np.ndim(color) != 3 or np.shape(color)[1:] != grid.shape or len(color) == 0
        ):
            raise ValueError(
                f"color has shape {np.shape(color)}, expected (channels, *{grid.shape}); "
                "add a leading axis for a single channel: color[None]"
            )
        if color is None and color_diffusivity is not None:
            raise ValueError("color_diffusivity needs a color field")
        if obstacle is not None:
            check_obstacle(_numpy(obstacle), grid.shape)
        if limiter not in LIMIT_FROM:
            raise ValueError(f"limiter must be one of {tuple(LIMIT_FROM)}, got {limiter!r}")
        if not dt > 0:
            raise ValueError(f"dt must be positive, got {dt!r}")
        if courant is not None and not courant > 0:
            raise ValueError(f"courant must be positive, got {courant!r}")
        if check_finite_every is not None and (
            isinstance(check_finite_every, bool)
            or not isinstance(check_finite_every, (int, np.integer))
            or check_finite_every < 0
        ):
            raise ValueError(
                f"check_finite_every must be a number of steps or None, got {check_finite_every!r}"
            )
        if time_order not in (1, 2):
            raise ValueError(f"time_order must be 1 or 2, got {time_order!r}")
        for axis, wall in enumerate(grid.walls):
            if wall and freestream[axis] != 0:
                raise ValueError(f"freestream {freestream} goes through the walls of axis {axis}")
        if vic2d_mean_flow and any(grid.open):
            raise ValueError("vic2d_mean_flow needs periodic or walled axes, not open ones")
        self.grid = grid
        self.viscosity = float(viscosity)
        self.dt = float(dt)
        self.courant = None if courant is None else float(courant)
        self.freestream = (float(freestream[0]), float(freestream[1]))
        self.time_order = time_order
        self.vic2d_mean_flow = bool(vic2d_mean_flow)
        self.limiter = limiter
        self.poisson = poisson
        self.sources = list(sources)
        self.check_finite_every = int(check_finite_every or 0) or None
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
        self._obstacle = None if obstacle is None else self.backend.asarray(obstacle)
        # the velocity the obstacle removed at the last solve (chi u, chi v)
        self._u_solid = self._v_solid = None
        self._particles = None
        # the vorticity the particles' drag made over the last step, added at
        # the start of the next one
        self._feedback = None
        if particles is not None:
            self._attach_particles(particles)
        # the sum of chi u, chi v the obstacle took out since time 0 (times h^2:
        # the impulse): a float64 total, plus a partial sum on the device
        self._impulse = [0.0, 0.0]
        self._impulse_partial = None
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
        # the last step at which every field was checked finite
        self._last_finite_step: int | None = None
        self._update_velocity()

    @property
    def vorticity(self):
        return self._vorticity

    @vorticity.setter
    def vorticity(self, value) -> None:
        if _shape(value) != self.grid.shape:
            raise ValueError(f"vorticity has shape {_shape(value)}, grid is {self.grid.shape}")
        self._vorticity = self.backend.asarray(value)
        # the velocity of the previous step no longer belongs to this flow, nor
        # the particles' drag over it
        self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
        self._feedback = None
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
    def obstacle(self):
        """The solid fraction of each node (1: solid, 0: fluid), or None."""
        return self._obstacle

    @obstacle.setter
    def obstacle(self, value) -> None:
        if self._obstacle is None:
            raise ValueError("this simulation has no obstacle: pass one to Simulation()")
        check_obstacle(_numpy(value), self.grid.shape)
        self._obstacle = self.backend.asarray(value)
        # the velocity jumps where the solid moved: no extrapolation across it
        self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
        self._update_velocity()

    @property
    def particles(self) -> Particles | None:
        """The particles the flow carries (see :mod:`vicflow.particles`), or None.

        Assigning particles (or passing them to the constructor) gives the
        simulation a copy of them.
        """
        return self._particles

    @particles.setter
    def particles(self, value: Particles | None) -> None:
        if value is None:
            self._particles = None
        else:
            self._attach_particles(value)

    def _attach_particles(self, particles: Particles) -> None:
        if not isinstance(particles, Particles):
            raise TypeError(f"particles must be a vicflow.particles.Particles, got {particles!r}")
        self._particles = particles._copy_to(self.backend, self.grid)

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
                if not self.grid.bounded[axis]:
                    shift[axis] -= vic2d_mean(c, self.grid, axis)
        self._u = u + shift[0]
        self._v = v + shift[1]
        apply_no_slip(self._u, self._v, self.grid)
        if self._obstacle is not None:
            # penalization: no velocity in the solid; the vorticity this removes
            # enters at the start of the next step
            self._u_solid = self._obstacle * self._u
            self._v_solid = self._obstacle * self._v
            self._u = self._u - self._u_solid
            self._v = self._v - self._v_solid

    def _plan(self) -> tuple[float, float | None]:
        """The time step the next step takes, and the maximum speed now."""
        if self.courant is None:
            return self.dt, None
        vmax = self.max_speed()
        if not math.isfinite(vmax):
            last = self._last_finite_step
            self.check_finite()  # names the fields that are not finite
            # finite, but so fast that its square overflows
            self._last_finite_step = last
            raise SimulationDiverged(
                self.step_count, self.time, ["u", "v"], last, reason="the speed overflows"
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

    def _add_sources(self, dt: float, w, rho, color):
        """The fields at the start of the step plus the changes of the sources.

        Also whether an impulsive source changed the vorticity: a jump the
        velocity extrapolation must not cross.
        """
        fields = {"vorticity": w, "density": rho, "color": color}
        jump = False
        changes = [source(self, dt) for source in self.sources]  # all see the same state
        for source, change in zip(self.sources, changes, strict=True):
            if change is None:
                continue
            if not isinstance(change, dict):
                raise TypeError(
                    f"source {source!r} returned {type(change).__name__}, "
                    "expected a dict of field changes or None"
                )
            for name, d in change.items():
                if name not in fields:
                    raise ValueError(
                        f"source {source!r} changes {name!r}; fields are {tuple(fields)}"
                    )
                if d is None:
                    continue
                f = fields[name]
                if f is None:
                    raise ValueError(f"source {source!r} changes the {name}, which this run lacks")
                d = self.backend.like(d)
                try:
                    fits = np.broadcast_shapes(tuple(d.shape), tuple(f.shape)) == tuple(f.shape)
                except ValueError:
                    fits = False
                if not fits:
                    raise ValueError(
                        f"source {source!r} changes {name} with shape {tuple(d.shape)}, "
                        f"which does not fit {tuple(f.shape)}"
                    )
                fields[name] = f + d  # new arrays: the previous state may be held
                if name == "vorticity" and getattr(source, "impulsive", False):
                    jump = True
        return fields["vorticity"], fields["density"], fields["color"], jump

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
        u_start, v_start = self._u, self._v  # for the particles
        jump = False
        if self.sources:
            w, rho, color, jump = self._add_sources(dt, w, rho, color)
        if self._obstacle is not None:
            # the vorticity of the velocity the obstacle removed: -curl(chi u)
            w = w - b.curl(self._u_solid, self._v_solid)
            removed = b.stack([self._u_solid.sum(), self._v_solid.sum()])
            p = self._impulse_partial
            self._impulse_partial = removed if p is None else p + removed
        if self._feedback is not None:
            w = w + self._feedback  # the particles' drag over the last step
            self._feedback = None
        if rho is not None:
            w = w + dt * b.baroclinic(rho, self.buoyancy, self.gravity)
        elif walled:
            w = b.asarray(w)  # a copy: the previous state may be held by the caller
        if walled:
            set_wall_vorticity(w, self.u, self.v, g)
        w = b.diffuse(w, self.viscosity, dt, h, zero_outside=True)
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
            b.stack(fields),
            self.u,
            self.v,
            dt,
            h,
            u_prev,
            v_prev,
            limit_from,
            dt_prev,
            zero_outside=1,  # the vorticity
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
        if jump:
            # the velocity before the jump is no reference for the one after it
            self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
        self._update_velocity()
        if self._particles is not None:
            change = self._particles._move(
                u_start, v_start, self._u, self._v, dt, self.gravity, self._obstacle
            )
            if change is not None:
                self._feedback = b.curl(change[0], change[1])
        self.time += dt
        self.step_count += 1
        self.last_dt = dt
        self._planned_dt = planned
        if self._impulse_partial is not None and self.step_count % IMPULSE_FOLD == 0:
            partial = self.backend.to_numpy(self._impulse_partial)
            self._impulse = [self._impulse[i] + float(partial[i]) for i in (0, 1)]
            self._impulse_partial = None
        every = self.check_finite_every
        if every and self.step_count % every == 0:
            self.check_finite()

    def run(self, steps: int, *, callback: Callable | None = None, every: int = 1) -> None:
        """Take ``steps`` steps.

        ``callback(sim)`` is called after each step that brings
        ``step_count`` to a multiple of ``every``: the count is the
        simulation's, so a resumed run keeps the same schedule.
        """
        _check_every(every)
        for _ in range(steps):
            self.step()
            if callback is not None and self.step_count % every == 0:
                callback(self)

    def run_until(self, time: float, *, callback: Callable | None = None, every: int = 1) -> int:
        """Step until ``self.time`` is ``time``; returns the number of steps.

        The last steps are shortened to land exactly on ``time``: the last
        one if the remaining time fits in a step, the last two (equal) if it
        fits in two. A remainder below a billionth of a step (rounding) is
        skipped. The adaptive step's growth limit counts from the step it
        planned, not the shortened one. ``callback`` and ``every`` are as
        in :meth:`run`.
        """
        if not math.isfinite(time):
            raise ValueError(f"time must be finite, got {time!r}")
        _check_every(every)
        steps = 0
        while self.time < time:
            planned, vmax = self._plan()
            remaining = time - self.time
            if remaining <= LEFTOVER * planned:
                self.time = float(time)
                break
            if remaining <= planned * (1 + LEFTOVER):
                # one step, even when rounding of the time makes it a hair
                # longer than planned (10 steps of 0.01 do not sum to 0.1)
                dt = remaining
            elif remaining < 2 * planned:
                dt = remaining / 2
            else:
                dt = planned
            self._step(dt, planned, vmax)
            if dt == remaining:
                self.time = float(time)  # no rounding left over
            steps += 1
            if callback is not None and self.step_count % every == 0:
                callback(self)
        return steps

    def frames(
        self,
        interval: float,
        until: float | None = None,
        *,
        callback: Callable | None = None,
        every: int = 1,
    ) -> Iterator[int]:
        """Step to the times ``k * interval``, yielding ``k`` at each one.

        For the images of an animation, evenly spaced in time whatever the
        steps (``courant`` included)::

            for k in sim.frames(0.05, until=3.0):
                write_image(f"frame{k:04d}.png", sim.color)

        The first frame is the first multiple of ``interval`` at or after the
        current time (frame 0 for a new run); with ``until``, the last is at
        or before it, otherwise it goes on until the loop stops. The numbers
        count from time 0, so a run resumed from a file at a frame's time
        goes on with the next numbers (yielding that frame again first).
        ``callback`` and ``every`` are as in :meth:`run` (e.g. a checkpoint
        every 1000 steps).
        """
        if not (math.isfinite(interval) and interval > 0):
            raise ValueError(f"interval must be positive, got {interval!r}")
        if until is not None and not math.isfinite(until):
            raise ValueError(f"until must be finite, got {until!r}")
        # the current time counts as frame k when within rounding of k * interval
        k = math.ceil(self.time / interval - 1e-9)
        while until is None or k * interval <= until + 1e-9 * interval:
            self.run_until(k * interval, callback=callback, every=every)
            yield k
            k += 1

    def obstacle_impulse(self) -> tuple[float, float]:
        """The momentum the obstacle has taken from the fluid since time 0, per unit density.

        Its rate of change is the force of the fluid on the obstacle (drag
        and lift): ``(p2 - p1) / (t2 - t1)`` between two times is the mean
        force over that interval, whatever the steps in between, e.g. between
        two frames. Over each step, the penalization removes ``sum(chi u)
        h^2`` from the fluid; this is the sum over the steps taken (the first
        one also stops the fluid that started inside the solid). For the
        drag coefficient of a cylinder of diameter ``D`` in a flow of speed
        ``U``: ``2 F / (U^2 D)``. Reads two values back from the device.
        """
        if self._obstacle is None:
            raise ValueError("this simulation has no obstacle")
        total = list(self._impulse)
        if self._impulse_partial is not None:
            partial = self.backend.to_numpy(self._impulse_partial)
            total = [total[i] + float(partial[i]) for i in (0, 1)]
        h2 = self.grid.h**2
        return total[0] * h2, total[1] * h2

    def _fields(self) -> dict:
        """The state arrays, by name (the velocity is derived from the vorticity)."""
        fields = {"vorticity": self._vorticity}
        if self._density is not None:
            fields["density"] = self._density
        if self._color is not None:
            fields["color"] = self._color
        if self._obstacle is not None:
            fields["obstacle"] = self._obstacle
        return fields

    def check_finite(self) -> None:
        """Raise :class:`SimulationDiverged` if a field has NaNs or infinities.

        Runs every ``check_finite_every`` steps on its own; reads the result
        back from the device once.
        """
        fields = {**self._fields(), "u": self._u, "v": self._v}
        if self._feedback is not None:
            fields["particle feedback"] = self._feedback
        if self._particles is not None and len(self._particles):
            fields["particle positions"] = self._particles.positions
            fields["particle velocities"] = self._particles.velocity
        finite = self.backend.all_finite(list(fields.values()))
        bad = [name for name, ok in zip(fields, finite, strict=True) if not ok]
        if bad:
            raise SimulationDiverged(self.step_count, self.time, bad, self._last_finite_step)
        self._last_finite_step = self.step_count

    def save(self, path: str | os.PathLike) -> None:
        """Write the whole state of the simulation to ``path`` (an ``.npz`` file).

        The file holds the grid, every parameter, the fields in the
        simulation's dtype, the time, the step count and what the next steps
        depend on (the previous velocity with ``time_order=2``, the
        adaptive step's history with ``courant``), and where it ran
        (backend, device, dtype, fused kernel, library versions).
        :meth:`load` resumes from it. The velocity is not stored: it is
        recomputed from the vorticity.

        The file is written next to ``path`` under a temporary name, flushed
        to disk, then renamed over ``path``: an interrupted save (an error,
        Ctrl-C, a crash) leaves the earlier file at ``path`` intact. A state
        with NaNs or infinities is not saved (:class:`SimulationDiverged`), so
        that it cannot overwrite a good one.
        """
        self.check_finite()
        from . import __version__

        g, b = self.grid, self.backend
        params = {
            "viscosity": float(self.viscosity),
            "dt": float(self.dt),
            "buoyancy": float(self.buoyancy),
            "gravity": [float(c) for c in self.gravity],
            "freestream": [float(c) for c in self.freestream],
            "poisson": str(self.poisson),
            "time_order": int(self.time_order),
            "vic2d_mean_flow": bool(self.vic2d_mean_flow),
            "limiter": str(self.limiter),
            "courant": None if self.courant is None else float(self.courant),
            "check_finite_every": self.check_finite_every and int(self.check_finite_every),
        }
        if self._density is not None:
            params["diffusivity"] = float(self.diffusivity)
        if self._color is not None:
            params["color_diffusivity"] = float(self.color_diffusivity)

        def number(x):
            return None if x is None else float(x)

        saved_from = {
            "backend": b.name,
            "device": str(b.device),
            "dtype": str(b.dtype).removeprefix("torch."),
            "fused_kernel": getattr(b, "fused_kernel_name", None),
            "use_fused_kernel": bool(getattr(b, "use_fused_kernel", False)),
            "numpy": np.__version__,
        }
        if b.name == "torch":
            import torch

            saved_from["torch"] = torch.__version__
        header = {
            "format": FILE_FORMAT,
            "format_version": 2
            if self._obstacle is not None
            or any(g.open)
            or self._particles is not None
            or self._feedback is not None
            else 1,
            "vicflow_version": __version__,
            "grid": {
                "nx": int(g.nx),
                "ny": int(g.ny),
                "x_boundary": g.x_boundary,
                "y_boundary": g.y_boundary,
            },
            "parameters": params,
            "state": {
                "time": float(self.time),
                "step_count": int(self.step_count),
                "last_dt": number(self.last_dt),
                "vmax_prev": number(self._vmax_prev),
                "prev_span": number(self._prev_span),
                "planned_dt": number(self._planned_dt),
                "last_finite_step": self._last_finite_step,
            },
            "saved_from": saved_from,
            # a record only: sources are code, given again to load()
            "sources": [repr(source) for source in self.sources],
        }
        if self._obstacle is not None:  # format 2 only
            partial = self._impulse_partial
            header["state"]["obstacle_impulse"] = [float(c) for c in self._impulse]
            header["state"]["obstacle_impulse_partial"] = (
                None if partial is None else [float(c) for c in b.to_numpy(partial)]
            )
        arrays = dict(self._fields())
        if self._particles is not None:
            arrays.update(self._particles._arrays())
        if self._feedback is not None:
            arrays["particle_feedback"] = self._feedback
        if self._u_prev is not None:
            arrays["u_prev"], arrays["v_prev"] = self._u_prev, self._v_prev
        path = Path(path)
        if path.is_symlink():
            path = path.resolve()  # replace the file it points to, not the link
        # a name of our own (two saves to one path must not share it), created
        # exclusively (never through an existing file or link)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with open(tmp, "xb") as out:
                # the archive np.savez writes, one field at a time: a single
                # field is copied back from the device at once, not all of them
                with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
                    with zf.open("header.npy", "w", force_zip64=True) as f:
                        np.lib.format.write_array(f, np.array(json.dumps(header)))
                    for name, a in arrays.items():
                        with zf.open(f"{name}.npy", "w", force_zip64=True) as f:
                            np.lib.format.write_array(f, b.to_numpy(a), allow_pickle=False)
                out.flush()
                os.fsync(out.fileno())  # on disk before it replaces the old file
            if path.exists():
                shutil.copymode(path, tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        _fsync_directory(path.parent)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
        *,
        backend: BackendName | None = None,
        device: str | None = None,
        dtype: np.dtype | type | None = None,
        sources: Sequence[Callable] | None = None,
    ) -> Simulation:
        """Resume a simulation from a file written by :meth:`save`.

        ``sources`` are those of the resumed run: they are not saved (the
        file only records their ``repr``), so pass them again; a warning
        says so when the saved run had some and ``sources`` is not given
        (``sources=[]`` resumes without them, on purpose).

        By default it resumes where it was saved: the same backend and, on
        that backend, the same dtype, device and choice of fused kernel.
        There the run continues bit for bit as if it had not stopped (with
        the same versions of vicflow, NumPy and PyTorch). ``backend``,
        ``device`` and ``dtype`` move it elsewhere, within the rounding of
        the dtype. If the saved device does not exist here, or the fused
        kernel's availability differs, it resumes anyway, with a warning that
        the run is no longer bit for bit.
        """
        header, arrays = _read_file(path)
        saved = header["saved_from"]
        saved_sources = header.get("sources") or []
        if saved_sources and sources is None:
            warnings.warn(
                f"{path} was saved from a run with sources ({', '.join(map(str, saved_sources))}): "
                "they are not saved; pass them again with load(..., sources=[...])",
                RuntimeWarning,
                stacklevel=2,
            )
        same_backend = backend is None or backend == saved["backend"]
        if backend is None:
            backend = saved["backend"]
        if same_backend and dtype is None:
            dtype = saved["dtype"]
        if same_backend and device is None and backend == "torch":
            from .backends.torch_backend import device_available

            if device_available(saved["device"]):
                device = saved["device"]
            else:
                warnings.warn(
                    f"{path} was saved on {saved['device']}, which this machine lacks: "
                    "resuming on another device, not bit for bit",
                    RuntimeWarning,
                    stacklevel=2,
                )
        try:
            grid = Grid(**header["grid"])
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path}: bad grid in the header: {e}") from e
        for name, a in arrays.items():
            if name in PARTICLE_ARRAYS:
                continue  # checked by Particles._from_arrays
            ok = (
                a.ndim == 3 and len(a) > 0 and a.shape[1:] == grid.shape
                if name == "color"
                else a.shape == grid.shape
            )
            if not ok:
                raise ValueError(f"{path}: {name} has shape {a.shape}, grid is {grid.shape}")
        params = _parameters_v1(header["parameters"], path)
        if "density" not in arrays:  # the constructor rejects them without a density
            del params["buoyancy"]
            if "particle_position" not in arrays:  # the particles' settling direction
                del params["gravity"]
        if "particle_position" not in arrays and any(n in arrays for n in PARTICLE_ARRAYS):
            raise ValueError(f"{path}: malformed particles: no particle_position")
        sim = cls(
            grid,
            arrays["vorticity"],
            density=arrays.get("density"),
            color=arrays.get("color"),
            obstacle=arrays.get("obstacle"),
            particles=(
                Particles._from_arrays(arrays, path) if "particle_position" in arrays else None
            ),
            backend=backend,
            device=device,
            dtype=dtype,
            sources=sources or (),
            **params,
        )
        b = sim.backend
        if same_backend and _same_device(b.device, saved["device"]):
            here = getattr(b, "fused_kernel_name", None)
            if saved["fused_kernel"] and not saved["use_fused_kernel"]:
                b.use_fused_kernel = False  # turned off by hand: keep it off
            elif here != saved["fused_kernel"]:
                warnings.warn(
                    f"{path} ran with fused kernel {saved['fused_kernel']}, this machine has "
                    f"{here}: resuming, not bit for bit",
                    RuntimeWarning,
                    stacklevel=2,
                )
        state = header["state"]
        sim.time = state["time"]
        sim.step_count = state["step_count"]
        sim.last_dt = state["last_dt"]
        sim._vmax_prev = state["vmax_prev"]
        sim._prev_span = state["prev_span"]
        sim._planned_dt = state["planned_dt"]
        sim._last_finite_step = state["last_finite_step"]
        if sim._obstacle is not None:
            try:
                impulse = [float(c) for c in state.get("obstacle_impulse", (0.0, 0.0))]
                partial = state.get("obstacle_impulse_partial")
                if len(impulse) != 2 or (partial is not None and len(partial) != 2):
                    raise ValueError
            except (TypeError, ValueError) as e:
                raise ValueError(f"{path}: malformed obstacle impulse in the header") from e
            sim._impulse = impulse
            if partial is not None:
                sim._impulse_partial = b.asarray(np.array(partial, dtype=float))
        if "particle_feedback" in arrays:
            sim._feedback = b.asarray(arrays["particle_feedback"])
        if "u_prev" in arrays:
            sim._u_prev = b.asarray(arrays["u_prev"])
            sim._v_prev = b.asarray(arrays["v_prev"])
        return sim

    def to_numpy(self, array) -> np.ndarray:
        """A NumPy copy of one of the simulation's arrays (e.g. ``sim.vorticity``)."""
        return self.backend.to_numpy(array)

    def kinetic_energy(self) -> float:
        """Kinetic energy per unit area, as in vic2d's stat.dat.

        0.5 * mean(u^2 + v^2) over the cells: the trapezoidal rule, where
        the nodes on walls and open edges count for half (they are shared
        with the outside).
        """
        e = self.u**2 + self.v**2
        wx, wy = self.grid.bounded
        e = e[1:-1].sum(0) + 0.5 * (e[0] + e[-1]) if wx else e.sum(0)
        e = e[1:-1].sum() + 0.5 * (e[0] + e[-1]) if wy else e.sum()
        return 0.5 * float(e) / (self.grid.nx * self.grid.ny)

    def max_vorticity(self) -> float:
        return float(abs(self.vorticity).max())

    def max_speed(self) -> float:
        return float((self.u**2 + self.v**2).max()) ** 0.5
