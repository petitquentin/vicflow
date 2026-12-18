"""Time stepping."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import uuid
import warnings
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from ._types import Array, ArrayLike, DTypeLike
from .backends import BackendName, get_backend
from .grid import Grid
from .obstacles import check_obstacle
from .particles import Particles
from .poisson import Scheme as PoissonScheme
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
# With a fixed dt (no courant), a flow moving more than this many cells per step
# draws a warning: such steps can make a run gain energy and blow up, NaN-free
# (a Rayleigh-Taylor run did from about 4; vic2d does the same).
LONG_STEP_CELLS = 4.0
# the momentum an obstacle removes is summed on the device, and added to a
# float64 total on the host every this many steps (one read back each time)
IMPULSE_FOLD = 64


# Save files: an npz archive whose "header" entry is a JSON string. Policy
# (public, see docs/guide/saving.md): a file is written in the oldest format
# that holds it; within a format version, "grid" and "parameters" are read
# strictly (unknown or missing keys are errors) while "state" and
# "saved_from" may gain keys that older readers ignore; anything else that a
# reader must understand needs a new FILE_VERSION. Parameter names are those
# of the version that defined the format ("diffusivity" for
# density_diffusivity), never renamed in files.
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
    if "diffusivity" in kwargs:  # renamed density_diffusivity in 1.0; files keep the old key
        kwargs["density_diffusivity"] = kwargs.pop("diffusivity")
    return kwargs


class Source(Protocol):
    """What :attr:`Simulation.sources` holds: any callable ``source(sim, dt)``.

    At the start of each step, every source is called with the simulation
    (its fields and time are those of the start of the step) and the length
    ``dt`` of the step. It returns the change it makes to the fields over
    that step: a mapping with any of the keys ``"vorticity"``, ``"density"``
    and ``"color"``, whose values are arrays of the field's shape or that
    broadcast to it (a ``(nx, ny)`` array adds the same to every color
    channel; a number adds a constant), or None for no change; or None when
    it does nothing this step. Every source sees the same state, and their
    changes add up. They enter the step with the buoyancy, before diffusion
    and advection: the velocity is solved once per step, and a source acts on
    the flow from the next step on (first order in time).

    A source with a true ``impulsive`` attribute makes its vorticity change
    at once rather than at a rate (a jump in time): the next step does not
    extrapolate the velocity across it (``time_order=2``).

    The values may be NumPy arrays or arrays of the simulation
    (:meth:`Simulation.asarray`); NumPy arrays are copied to the device at
    every step. Sources are code: :meth:`Simulation.save` does not save them
    (only their ``repr``, as a record); pass them again to
    :meth:`Simulation.load`. :mod:`vicflow.sources` has ready-made ones.
    """

    def __call__(self, sim: Simulation, dt: float, /) -> Mapping[str, Any] | None: ...


class SimulationDiverged(FloatingPointError):
    """The simulation blew up: some of its fields are no longer finite.

    ``step`` and ``time`` are where it was found, ``fields`` the names of
    the fields with NaNs or infinities (``"vorticity"``, ``"density"``,
    ``"color"``, ``"obstacle"``, ``"u"``, ``"v"``, ``"particle_position"``,
    ``"particle_velocity"``, ``"particle_feedback"``), and
    ``last_finite_step`` the last step at which every field was checked
    finite (None if none was). ``reason`` replaces "not finite" in the
    message when the fields are finite but the run has blown up all the same
    (a speed whose square overflows). ``advice`` replaces the default advice
    at the end of the message.
    """

    def __init__(
        self,
        step: int,
        time: float,
        fields: list[str],
        last_finite_step: int | None,
        reason: str | None = None,
        advice: str | None = None,
    ) -> None:
        self.step, self.time, self.fields = step, time, fields
        self.last_finite_step = last_finite_step
        self.reason = reason
        self.advice = advice
        since = "" if last_finite_step is None else f", still finite at step {last_finite_step}"
        what = reason or f"{', '.join(fields)} not finite"
        if advice is None:
            advice = (
                "A smaller dt, courant=..., time_order=2 or more viscosity usually help; "
                "resume from a file saved before it."
            )
        super().__init__(
            f"the simulation blew up: {what} at step {step} (t = {time:g}{since}). {advice}"
        )

    def __reduce__(self):  # picklable, e.g. raised in a multiprocessing worker
        args = (self.step, self.time, self.fields, self.last_finite_step, self.reason, self.advice)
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


def _caller_level() -> int:
    """The ``stacklevel`` of the first caller outside vicflow, for the caller of this."""
    package = os.path.dirname(os.path.abspath(__file__)) + os.sep
    frame, level = sys._getframe(1), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame, level = frame.f_back, level + 1
    return level


def _check_real(name: str, a) -> None:
    """Raise a TypeError unless ``a`` holds real numbers (complex would be truncated)."""
    if hasattr(a, "is_complex"):  # a torch tensor
        bad = a.is_complex()
    else:
        bad = np.asarray(a).dtype.kind not in "biuf"
    if bad:
        raise TypeError(f"{name} must hold real numbers, got dtype {getattr(a, 'dtype', None)}")


def _check_finite(fields: dict, backend) -> None:
    """Raise a ValueError if one of the backend arrays has NaNs or infinities."""
    if not fields:
        return
    finite = backend.all_finite(list(fields.values()))
    bad = [name for name, ok in zip(fields, finite, strict=True) if not ok]
    if bad:
        raise ValueError(
            f"{' and '.join(bad)} {'has' if len(bad) == 1 else 'have'} NaNs or infinities"
        )


def _finite(name: str, x) -> float:
    if isinstance(x, bool):
        raise TypeError(f"{name} must be a number, got {x!r}")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return x


def _positive(name: str, x) -> float:
    x = _finite(name, x)
    if not x > 0:
        raise ValueError(f"{name} must be positive, got {x!r}")
    return x


def _non_negative(name: str, x) -> float:
    x = _finite(name, x)
    if x < 0:
        raise ValueError(f"{name} must not be negative, got {x!r}")
    return x


def _pair(name: str, value) -> tuple[float, float]:
    try:
        x, y = value
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a pair of numbers (x, y), got {value!r}") from None
    return (_finite(name, x), _finite(name, y))


def _check_freestream(value, grid: Grid) -> tuple[float, float]:
    freestream = _pair("freestream", value)
    for axis, wall in enumerate(grid.walls):
        if wall and freestream[axis] != 0:
            raise ValueError(f"freestream {freestream} goes through the walls of axis {axis}")
    return freestream


def _read_only(a):
    """A read-only view of a NumPy array (torch tensors are returned as they are)."""
    if isinstance(a, np.ndarray):
        a = a.view()
        a.flags.writeable = False
    return a


def _dtype_name(dtype) -> str:
    return str(dtype).removeprefix("torch.")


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
    reproduces it, to compare with vic2d (experimental: may change or go away
    in a minor version).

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
    ``density_diffusivity`` and creates vorticity through buoyancy (Boussinesq):
    ``d(omega)/dt += buoyancy * (g_y d(rho)/dx - g_x d(rho)/dy)``. With the
    default ``gravity = (0, -1)``, positive density is heavy and sinks.
    vic2d uses the same formula with gravity ``(0, 1)`` by default, so its
    positive ``-t`` scalar rises (a temperature): pass ``gravity=(0, 1)`` to
    reproduce a vic2d run. ``density_diffusivity`` defaults to the viscosity (Prandtl
    number 1), where vic2d's ``-td`` defaults to 1e-3. At walls the density
    and the color diffuse with a mirror image beyond the wall: no flux, and
    no value out of range (vic2d's one-sided stencil has neither property).

    A ``color`` field (optional), of shape ``(channels, nx, ny)``, is a stack
    of passive scalars: carried by the flow and diffused with
    ``color_diffusivity``, without acting on it. Three channels make an RGB
    image (see ``vicflow.image`` to read and write PNGs), but any number
    works, e.g. one channel per dye. Each channel is treated exactly like the
    density, in the same advection pass. ``color_diffusivity`` defaults to
    the viscosity, like ``density_diffusivity``; vic2d's ``-cd`` defaults to 1e-3.

    ``limiter`` clips the M4' interpolation of the advection to the range of
    the nearest 4 nodes (see ``vicflow.advect``), which removes the over- and
    undershoots M4' creates at sharp fronts. ``"scalars"`` limits the density
    and the color (sharp interfaces stay within their initial range, without
    grid-scale ripples) and leaves the vorticity alone; ``"all"`` limits the vorticity
    too, at the price of extra numerical dissipation. ``"scalars"`` is the
    default; vic2d has no limiter (``"none"``).

    ``backend`` chooses where the computation runs: ``"numpy"`` (reference,
    CPU, float64 by default) or ``"torch"`` (CUDA, Apple MPS or CPU, picked
    automatically unless ``device`` is given; float32 by default). The fields
    ``vorticity``, ``u``, ``v``, ``density`` and ``color`` are arrays of that
    backend; use :meth:`to_numpy` to get NumPy copies, and :meth:`asarray` to
    turn an array into one of the simulation's. On a GPU the advection runs in
    a fused kernel when one is available (:attr:`fused_kernel`);
    ``fused_kernel=False`` runs it as plain PyTorch operations (the reference,
    and slower). ``backend``, ``device`` and ``dtype`` are also read-only
    attributes.

    ``dt`` is the time step. With ``courant``, it becomes the largest one:
    each step is shortened so that the fastest fluid moves at most
    ``courant`` cells, ``max|u| * dt <= courant * h``. The maximum speed is
    extrapolated linearly in time to the end of the step from its rate of
    change over the previous step, so an accelerating flow is caught one step
    early, and the step grows by at most a factor 1.4 from one step to the
    next. The advection of a given velocity is stable at any step, but the
    flow as a whole is not: when the fluid moves more than about 4 cells per
    step, a run can gain energy and blow up while its fields stay finite
    (vic2d's too). ``courant=3`` or less avoids it, for flows that speed up
    such as Rayleigh-Taylor; order 1 needs a smaller value than order 2 next
    to walls.
    vic2d's ``-constcn`` uses the same units (cells per step) with a
    different rule (a running average of the speed over a few steps), so
    its time steps are not reproduced exactly. ``last_dt`` is the step the
    last ``step()`` took; ``run_until(t)`` shortens the last steps to land
    exactly on ``t``. An adaptive step reads the maximum speed back from the
    device at every step.

    To follow vic2d's conventions, pass ``gravity=(0, 1)``,
    ``vic2d_mean_flow=True``, ``time_order=1`` and ``limiter="none"``: the
    run stays close to vic2d's, not identical to it.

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
    maximum speed read at every step catches a blow-up at once. With a fixed
    ``dt``, the checks also warn (once) when the fastest fluid moves more
    than 4 cells per step, the start of the instability above.

    ``save(path)`` writes the whole state to a file and
    ``Simulation.load(path)`` resumes from it: on the same backend, device
    and dtype, ``run(n)`` after a load gives the same result, bit for bit,
    as running on without saving.

    ``vorticity``, ``density``, ``color`` and ``obstacle`` can be replaced
    between steps (``sim.vorticity = w``): the new field is checked, copied,
    and the velocity is recomputed from it. Changing them in place
    (``sim.vorticity[...] += ...``) does not update the velocity; assign
    the whole field instead. ``u`` and ``v`` are read-only. An array read
    from the simulation is not changed by the steps that follow (each step
    makes new arrays), so it can be kept as a snapshot.

    These parameters may also change between steps, as attributes:
    ``dt``, ``courant``, ``viscosity``, ``density_diffusivity``,
    ``color_diffusivity``, ``buoyancy``, ``gravity``, ``freestream``,
    ``sources`` and ``check_finite_every``; each assignment is checked like
    the constructor's argument. The others (``grid``, ``poisson``,
    ``time_order``, ``limiter``, ``vic2d_mean_flow``, ``backend``,
    ``device``, ``dtype``, ``fused_kernel``) are read-only, as are
    ``time``, ``step_count`` and ``last_dt``.
    """

    def __init__(
        self,
        grid: Grid,
        vorticity: ArrayLike,
        *,
        viscosity: float,
        dt: float,
        density: ArrayLike | None = None,
        density_diffusivity: float | None = None,
        color: ArrayLike | None = None,
        color_diffusivity: float | None = None,
        buoyancy: float | None = None,
        gravity: tuple[float, float] | None = None,
        freestream: tuple[float, float] = (0.0, 0.0),
        poisson: PoissonScheme = "fd2",
        time_order: Literal[1, 2] = 2,
        backend: BackendName = "numpy",
        device: str | None = None,
        dtype: DTypeLike | None = None,
        fused_kernel: bool = True,
        vic2d_mean_flow: bool = False,
        limiter: Limiter = "scalars",
        courant: float | None = None,
        check_finite_every: int | None = 100,
        sources: Iterable[Source] = (),
        obstacle: ArrayLike | None = None,
        particles: Particles | None = None,
    ) -> None:
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a vicflow.Grid, got {grid!r}")
        for name, field in (
            ("vorticity", vorticity),
            ("density", density),
            ("color", color),
            ("obstacle", obstacle),
        ):
            if field is not None:
                _check_real(name, field)
        if _shape(vorticity) != grid.shape:
            raise ValueError(f"vorticity has shape {_shape(vorticity)}, grid is {grid.shape}")
        if density is not None and _shape(density) != grid.shape:
            raise ValueError(f"density has shape {_shape(density)}, grid is {grid.shape}")
        if density is None and (density_diffusivity is not None or buoyancy is not None):
            raise ValueError("density_diffusivity and buoyancy need a density field")
        if density is None and particles is None and gravity is not None:
            raise ValueError("gravity needs a density field or particles (their settling)")
        if color is not None and (
            len(_shape(color)) != 3 or _shape(color)[1:] != grid.shape or _shape(color)[0] == 0
        ):
            raise ValueError(
                f"color has shape {_shape(color)}, expected (channels, *{grid.shape}); "
                "add a leading axis for a single channel: color[None]"
            )
        if color is None and color_diffusivity is not None:
            raise ValueError("color_diffusivity needs a color field")
        if obstacle is not None:
            check_obstacle(_numpy(obstacle), grid.shape)
        if limiter not in LIMIT_FROM:
            raise ValueError(f"limiter must be one of {tuple(LIMIT_FROM)}, got {limiter!r}")
        if time_order not in (1, 2) or isinstance(time_order, bool):
            raise ValueError(f"time_order must be 1 or 2, got {time_order!r}")
        if not isinstance(fused_kernel, bool):
            raise TypeError(f"fused_kernel must be True or False, got {fused_kernel!r}")
        if vic2d_mean_flow and any(grid.open):
            raise ValueError("vic2d_mean_flow needs periodic or walled axes, not open ones")
        self._grid = grid
        self._poisson: PoissonScheme = poisson
        self._time_order = int(time_order)
        self._vic2d_mean_flow = bool(vic2d_mean_flow)
        self._limiter: Limiter = limiter
        # the parameters that may change between steps, checked by their setters
        self.viscosity = viscosity
        self.dt = dt
        self.courant = courant
        self.check_finite_every = check_finite_every
        self.sources = sources
        self._freestream = _check_freestream(freestream, grid)
        # duck-typed, internal: NumpyBackend or TorchBackend
        self._backend: Any = get_backend(backend, grid, poisson, dtype, device)
        if not fused_kernel and hasattr(self._backend, "use_fused_kernel"):
            self._backend.use_fused_kernel = False
        b = self._backend
        self._vorticity = b.asarray(vorticity)
        self._density = None if density is None else b.asarray(density)
        self._color = None if color is None else b.asarray(color)
        self._obstacle = None if obstacle is None else b.asarray(obstacle)
        initial = {"vorticity": self._vorticity, "density": self._density, "color": self._color}
        _check_finite({k: a for k, a in initial.items() if a is not None}, b)
        self._density_diffusivity = self._color_diffusivity = self.viscosity
        self._buoyancy = 1.0
        self._gravity = (0.0, -1.0)
        if density_diffusivity is not None:
            self.density_diffusivity = density_diffusivity
        if color_diffusivity is not None:
            self.color_diffusivity = color_diffusivity
        if buoyancy is not None:
            self.buoyancy = buoyancy
        # the velocity the obstacle removed at the last solve (chi u, chi v)
        self._u_solid: Any = None
        self._v_solid: Any = None
        self._particles = None
        # the vorticity the particles' drag made over the last step, added at
        # the start of the next one
        self._feedback = None
        if particles is not None:
            self._attach_particles(particles)
        if gravity is not None:
            self.gravity = gravity
        # the sum of chi u, chi v the obstacle took out since time 0 (times h^2:
        # the impulse): a float64 total, plus a partial sum on the device
        self._impulse = [0.0, 0.0]
        self._impulse_partial = None
        self._time = 0.0
        self._step_count = 0
        self._last_dt: float | None = None
        # Reference state of the time extrapolations: the velocity (with
        # time_order=2) and its maximum (with courant) at the start of the
        # last step that was not short, and the time elapsed since then.
        self._u_prev = None
        self._v_prev = None
        self._vmax_prev: float | None = None
        self._prev_span: float | None = None
        # the last step the adaptive rule chose, for its growth limit
        self._planned_dt: float | None = None
        self._warned_long_steps = False
        # the last step at which every field was checked finite
        self._last_finite_step: int | None = None
        self._update_velocity()

    def __repr__(self) -> str:
        g = self._grid
        fields = ", ".join(self._fields())
        return (
            f"<Simulation {g.nx}x{g.ny} {g.x_boundary}/{g.y_boundary}, {fields}, "
            f"t={self._time:g} after {self._step_count} steps, "
            f"{self.backend} on {self.device} in {_dtype_name(self.dtype)}>"
        )

    # --- what the simulation was built with (read-only) ---

    @property
    def grid(self) -> Grid:
        """The grid (read-only)."""
        return self._grid

    @property
    def poisson(self) -> PoissonScheme:
        """The Poisson scheme, ``"fd2"`` or ``"spectral"`` (read-only)."""
        return self._poisson

    @property
    def time_order(self) -> Literal[1, 2]:
        """The order in time of the advection backtrace, 1 or 2 (read-only)."""
        return 2 if self._time_order == 2 else 1

    @property
    def limiter(self) -> Limiter:
        """Which advected fields the limiter clips (read-only)."""
        return self._limiter

    @property
    def vic2d_mean_flow(self) -> bool:
        """Whether the mean velocity follows vic2d's rule (read-only)."""
        return self._vic2d_mean_flow

    @property
    def backend(self) -> BackendName:
        """``"numpy"`` or ``"torch"``: where the computation runs (read-only)."""
        return self._backend.name

    @property
    def device(self) -> str:
        """The device the arrays live on: ``"cpu"``, ``"cuda:0"``, ``"mps"``... (read-only)."""
        return str(self._backend.device)

    @property
    def dtype(self) -> Any:
        """The dtype of the arrays: a NumPy dtype, or a torch dtype (read-only)."""
        return self._backend.dtype

    @property
    def fused_kernel(self) -> str | None:
        """The fused GPU kernel the advection runs in, ``"triton"`` or ``"metal"``, or None.

        None on the NumPy backend, on the CPU, when no kernel could be built
        (a warning says why), or with ``Simulation(fused_kernel=False)``: the
        advection then runs as plain PyTorch operations (read-only).
        """
        if not getattr(self._backend, "use_fused_kernel", False):
            return None
        return getattr(self._backend, "fused_kernel_name", None)

    # --- where the run is (read-only) ---

    @property
    def time(self) -> float:
        """The simulated time (read-only)."""
        return self._time

    @property
    def step_count(self) -> int:
        """The number of steps taken since time 0, across saves and loads (read-only)."""
        return self._step_count

    @property
    def last_dt(self) -> float | None:
        """The length of the last step, or None before the first one (read-only)."""
        return self._last_dt

    # --- parameters that may change between steps ---

    @property
    def dt(self) -> float:
        """The time step; with ``courant``, the largest one. May change between steps."""
        return self._dt

    @dt.setter
    def dt(self, value: float) -> None:
        self._dt = _positive("dt", value)

    @property
    def courant(self) -> float | None:
        """The largest number of cells the fluid moves per step, or None for a fixed step.

        May change between steps.
        """
        return self._courant

    @courant.setter
    def courant(self, value: float | None) -> None:
        self._courant = None if value is None else _positive("courant", value)

    @property
    def viscosity(self) -> float:
        """The kinematic viscosity. May change between steps."""
        return self._viscosity

    @viscosity.setter
    def viscosity(self, value: float) -> None:
        self._viscosity = _non_negative("viscosity", value)

    @property
    def density_diffusivity(self) -> float:
        """The diffusivity of the density (the viscosity by default). May change between steps."""
        return self._density_diffusivity

    @density_diffusivity.setter
    def density_diffusivity(self, value: float) -> None:
        if self._density is None:
            raise ValueError("this simulation has no density: pass one to Simulation()")
        self._density_diffusivity = _non_negative("density_diffusivity", value)

    @property
    def color_diffusivity(self) -> float:
        """The diffusivity of the color (by default, the viscosity). May change between steps."""
        return self._color_diffusivity

    @color_diffusivity.setter
    def color_diffusivity(self, value: float) -> None:
        if self._color is None:
            raise ValueError("this simulation has no color: pass one to Simulation()")
        self._color_diffusivity = _non_negative("color_diffusivity", value)

    @property
    def buoyancy(self) -> float:
        """How much vorticity the density creates (1 by default). May change between steps."""
        return self._buoyancy

    @buoyancy.setter
    def buoyancy(self, value: float) -> None:
        if self._density is None:
            raise ValueError("this simulation has no density: pass one to Simulation()")
        self._buoyancy = _finite("buoyancy", value)

    @property
    def gravity(self) -> tuple[float, float]:
        """The gravity vector, ``(0, -1)`` by default. May change between steps.

        The density's buoyancy scales with its length; the particles settle
        along its direction only.
        """
        return self._gravity

    @gravity.setter
    def gravity(self, value: tuple[float, float]) -> None:
        if self._density is None and self._particles is None:
            raise ValueError("gravity needs a density field or particles (their settling)")
        self._gravity = _pair("gravity", value)

    @property
    def freestream(self) -> tuple[float, float]:
        """The uniform velocity added to the flow, ``(0, 0)`` by default.

        May change between steps: the velocity is recomputed at once, and the
        next step does not extrapolate it in time across the change. Its
        component across walls must be zero.
        """
        return self._freestream

    @freestream.setter
    def freestream(self, value: tuple[float, float]) -> None:
        self._freestream = _check_freestream(value, self._grid)
        self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
        self._update_velocity()

    @property
    def sources(self) -> list[Source]:
        """The sources, a list that can change between steps (see :class:`Source`)."""
        return self._sources

    @sources.setter
    def sources(self, value: Iterable[Source]) -> None:
        sources = list(value)
        for source in sources:
            if not callable(source):
                raise TypeError(f"a source must be callable as source(sim, dt), got {source!r}")
        self._sources = sources

    @property
    def check_finite_every(self) -> int | None:
        """How often, in steps, the fields are checked for NaNs, or None. May change."""
        return self._check_finite_every

    @check_finite_every.setter
    def check_finite_every(self, value: int | None) -> None:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
        ):
            raise ValueError(f"check_finite_every must be a number of steps or None, got {value!r}")
        self._check_finite_every = int(value or 0) or None

    # --- the fields ---

    @property
    def vorticity(self) -> Array:
        """The vorticity at the nodes, ``grid.shape``.

        Assigning a new field (``sim.vorticity = w``) checks and copies it, and
        recomputes the velocity; changing it in place does not update the
        velocity. The array is not changed by later steps.
        """
        return self._vorticity

    @vorticity.setter
    def vorticity(self, value: ArrayLike) -> None:
        _check_real("vorticity", value)
        if _shape(value) != self._grid.shape:
            raise ValueError(f"vorticity has shape {_shape(value)}, grid is {self._grid.shape}")
        w = self._backend.asarray(value)
        _check_finite({"vorticity": w}, self._backend)
        self._vorticity = w
        # the velocity of the previous step no longer belongs to this flow, nor
        # the particles' drag over it
        self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
        self._feedback = None
        self._update_velocity()

    @property
    def density(self) -> Array | None:
        """The density at the nodes, ``grid.shape``, or None.

        Can be replaced between steps (``sim.density = rho``), not added or
        removed: pass a density to the constructor to have one.
        """
        return self._density

    @density.setter
    def density(self, value: ArrayLike) -> None:
        if self._density is None:
            raise ValueError("this simulation has no density: pass one to Simulation()")
        _check_real("density", value)
        if _shape(value) != self._grid.shape:
            raise ValueError(f"density has shape {_shape(value)}, grid is {self._grid.shape}")
        rho = self._backend.asarray(value)
        _check_finite({"density": rho}, self._backend)
        self._density = rho

    @property
    def color(self) -> Array | None:
        """The color, ``(channels, *grid.shape)``, or None.

        Can be replaced between steps with the same number of channels, not
        added or removed: pass a color to the constructor to have one.
        """
        return self._color

    @color.setter
    def color(self, value: ArrayLike) -> None:
        if self._color is None:
            raise ValueError("this simulation has no color: pass one to Simulation()")
        _check_real("color", value)
        if _shape(value) != tuple(self._color.shape):
            raise ValueError(
                f"color has shape {_shape(value)}, expected {tuple(self._color.shape)}"
            )
        color = self._backend.asarray(value)
        _check_finite({"color": color}, self._backend)
        self._color = color

    @property
    def obstacle(self) -> Array | None:
        """The solid fraction of each node (1: solid, 0: fluid), or None.

        Can be replaced between steps to move the solid (the velocity is
        recomputed, and the next step does not extrapolate it in time), not
        added or removed: pass an obstacle to the constructor to have one.
        """
        return self._obstacle

    @obstacle.setter
    def obstacle(self, value: ArrayLike) -> None:
        if self._obstacle is None:
            raise ValueError("this simulation has no obstacle: pass one to Simulation()")
        _check_real("obstacle", value)
        check_obstacle(_numpy(value), self._grid.shape)
        self._obstacle = self._backend.asarray(value)
        # the velocity jumps where the solid moved: no extrapolation across it
        self._u_prev = self._v_prev = self._vmax_prev = self._prev_span = None
        self._update_velocity()

    @property
    def particles(self) -> Particles | None:
        """The particles the flow carries (see :mod:`vicflow.particles`), or None.

        Assigning particles (or passing them to the constructor) gives the
        simulation a copy of them. The name of this property is stable; the
        :class:`~vicflow.particles.Particles` class itself is experimental.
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
        self._particles = particles._copy_to(self._backend, self._grid)

    @property
    def u(self) -> Array:
        """The x velocity at the nodes, ``grid.shape`` (read-only).

        Derived from the vorticity, plus the freestream. NumPy arrays are
        returned read-only; torch tensors are not protected: do not change
        them in place. The array is not changed by later steps.
        """
        return _read_only(self._u)

    @property
    def v(self) -> Array:
        """The y velocity at the nodes, ``grid.shape`` (read-only); see :attr:`u`."""
        return _read_only(self._v)

    def asarray(self, array: ArrayLike) -> Array:
        """``array`` as an array of this simulation: its backend, device and dtype.

        Not copied when it already is one. For sources that build their
        changes once and reuse them at every step (a NumPy array would be
        copied to the device at every step).
        """
        return self._backend.like(array)

    def _update_velocity(self) -> None:
        u, v = self._backend.velocity(self._vorticity)
        shift = list(self.freestream)
        if self._vic2d_mean_flow:
            for axis, c in enumerate((u, v)):
                if not self._grid.bounded[axis]:
                    shift[axis] -= vic2d_mean(c, self._grid, axis)
        self._u = u + shift[0]
        self._v = v + shift[1]
        apply_no_slip(self._u, self._v, self._grid)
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
                self._step_count,
                self._time,
                ["u", "v"],
                last,
                reason="the speed overflows",
                advice=self._advice(),
            )
        limit = self.courant * self._grid.h
        dt = self.dt
        if self._planned_dt is not None:
            dt = min(dt, MAX_DT_GROWTH * self._planned_dt)
        if vmax * dt > limit:
            dt = limit / vmax
        if self._vmax_prev is not None and self._prev_span and vmax > self._vmax_prev:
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
                d = self._backend.like(d)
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
        """Advance by one time step.

        Without ``dt``, the step is :attr:`dt`, shortened by ``courant`` if
        set. A ``dt`` given here is taken as it is, whatever ``courant``.
        """
        planned, vmax = self._plan()
        dt = planned if dt is None else _positive("dt", dt)
        self._step(dt, planned, vmax)

    def _step(self, dt: float, planned: float, vmax: float | None) -> None:
        b, g, h = self._backend, self._grid, self._grid.h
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
            set_wall_vorticity(w, self._u, self._v, g)
        w = b.diffuse(w, self.viscosity, dt, h, zero_outside=True)
        fields = [w]
        if rho is not None:
            fields.append(b.diffuse(rho, self._density_diffusivity, dt, h))
        first_color = len(fields)
        if color is not None:
            fields.extend(b.diffuse(color, self.color_diffusivity, dt, h))
        u_prev = v_prev = dt_prev = None
        span = self._prev_span
        if self._u_prev is not None and span is not None and dt <= MAX_EXTRAPOLATION * span:
            u_prev, v_prev, dt_prev = self._u_prev, self._v_prev, self._prev_span
        limit_from = LIMIT_FROM[self._limiter]
        fields = b.advect(
            b.stack(fields),
            self._u,
            self._v,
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
            set_wall_vorticity(w, self._u, self._v, g)
        self._vorticity = w
        if rho is not None:
            self._density = fields[1]
        if color is not None:
            self._color = fields[first_color:]
        if dt >= SHORT_STEP * planned:
            # this step's start becomes the reference
            if self._time_order == 2:
                self._u_prev, self._v_prev = self._u, self._v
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
        self._time += dt
        self._step_count += 1
        self._last_dt = dt
        self._planned_dt = planned
        if self._impulse_partial is not None and self._step_count % IMPULSE_FOLD == 0:
            partial = self._backend.to_numpy(self._impulse_partial)
            self._impulse = [self._impulse[i] + float(partial[i]) for i in (0, 1)]
            self._impulse_partial = None
        every = self.check_finite_every
        if every and self._step_count % every == 0:
            self.check_finite()
            if self.courant is None and not self._warned_long_steps:
                self._check_step_length(dt)

    def _check_step_length(self, dt: float) -> None:
        """Warn once if a fixed step lets the flow move more than LONG_STEP_CELLS cells."""
        cells = self.max_speed() * dt / self._grid.h
        if cells > LONG_STEP_CELLS:
            self._warned_long_steps = True
            warnings.warn(
                f"at t = {self._time:g} the fastest fluid moves {cells:.1f} cells per step "
                f"(dt = {dt:g}): with a fixed dt, steps of more than about "
                f"{LONG_STEP_CELLS:g} cells can make a run gain energy and blow up, without "
                "NaNs. Pass courant=3 to shorten the steps as the flow speeds up (dt then "
                "becomes the largest step).",
                RuntimeWarning,
                stacklevel=_caller_level(),
            )

    def run(
        self, steps: int, *, callback: Callable[[Simulation], object] | None = None, every: int = 1
    ) -> int:
        """Take ``steps`` steps; returns ``steps``, like :meth:`run_until` returns its count.

        ``callback(sim)`` is called after each step that brings
        ``step_count`` to a multiple of ``every``: the count is the
        simulation's, so a resumed run keeps the same schedule.
        """
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError(f"steps must be a number of steps, got {steps!r}")
        _check_every(every)
        for _ in range(steps):
            self.step()
            if callback is not None and self._step_count % every == 0:
                callback(self)
        return int(steps)

    def run_until(
        self, time: float, *, callback: Callable[[Simulation], object] | None = None, every: int = 1
    ) -> int:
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
        while self._time < time:
            planned, vmax = self._plan()
            remaining = time - self._time
            if remaining <= LEFTOVER * planned:
                self._time = float(time)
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
                self._time = float(time)  # no rounding left over
            steps += 1
            if callback is not None and self._step_count % every == 0:
                callback(self)
        return steps

    def frames(
        self,
        interval: float,
        until: float | None = None,
        *,
        callback: Callable[[Simulation], object] | None = None,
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
        k = math.ceil(self._time / interval - 1e-9)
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
            partial = self._backend.to_numpy(self._impulse_partial)
            total = [total[i] + float(partial[i]) for i in (0, 1)]
        h2 = self._grid.h**2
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
            fields["particle_feedback"] = self._feedback
        if self._particles is not None and len(self._particles):
            fields["particle_position"] = self._particles.positions
            fields["particle_velocity"] = self._particles.velocity
        finite = self._backend.all_finite(list(fields.values()))
        bad = [name for name, ok in zip(fields, finite, strict=True) if not ok]
        if bad:
            raise SimulationDiverged(
                self._step_count, self._time, bad, self._last_finite_step, advice=self._advice()
            )
        self._last_finite_step = self._step_count

    def _advice(self) -> str:
        """What usually prevents a blow-up, given this simulation's settings."""
        smaller = (
            "a smaller courant" if self._courant is not None else "a smaller dt or courant=..."
        )
        fixes = [smaller]
        if self._time_order == 1:
            fixes.append("time_order=2")
        fixes.append("more viscosity")
        advice = f"{', '.join(fixes[:-1])} or {fixes[-1]} usually help"
        return f"{advice[0].upper()}{advice[1:]}; resume from a file saved before it."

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

        g, b = self._grid, self._backend
        params = {
            "viscosity": float(self.viscosity),
            "dt": float(self.dt),
            "buoyancy": float(self.buoyancy),
            "gravity": [float(c) for c in self.gravity],
            "freestream": [float(c) for c in self.freestream],
            "poisson": str(self._poisson),
            "time_order": int(self._time_order),
            "vic2d_mean_flow": bool(self._vic2d_mean_flow),
            "limiter": str(self._limiter),
            "courant": None if self.courant is None else float(self.courant),
            "check_finite_every": self.check_finite_every and int(self.check_finite_every),
        }
        if self._density is not None:
            # the file's name for density_diffusivity (its name before 1.0)
            params["diffusivity"] = float(self._density_diffusivity)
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
                "time": float(self._time),
                "step_count": int(self._step_count),
                "last_dt": number(self._last_dt),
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
        dtype: DTypeLike | None = None,
        sources: Iterable[Source] | None = None,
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
        backend_name: BackendName = saved["backend"] if backend is None else backend
        if same_backend and dtype is None:
            dtype = saved["dtype"]
        if same_backend and device is None and backend_name == "torch":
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
            backend=backend_name,
            device=device,
            dtype=dtype,
            sources=sources or (),
            **params,
        )
        b = sim._backend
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
        sim._time = state["time"]
        sim._step_count = state["step_count"]
        sim._last_dt = state["last_dt"]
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

    def to_numpy(self, array: ArrayLike) -> np.ndarray:
        """A NumPy copy of one of the simulation's arrays (e.g. ``sim.vorticity``)."""
        return self._backend.to_numpy(array)

    def kinetic_energy(self) -> float:
        """Kinetic energy per unit area, as in vic2d's stat.dat.

        0.5 * mean(u^2 + v^2) over the cells: the trapezoidal rule, where
        the nodes on walls and open edges count for half (they are shared
        with the outside).
        """
        e = self._u**2 + self._v**2
        wx, wy = self._grid.bounded
        e = e[1:-1].sum(0) + 0.5 * (e[0] + e[-1]) if wx else e.sum(0)
        e = e[1:-1].sum() + 0.5 * (e[0] + e[-1]) if wy else e.sum()
        return 0.5 * float(e) / (self._grid.nx * self._grid.ny)

    def max_vorticity(self) -> float:
        """The largest absolute vorticity on the grid (reads one value back from the device)."""
        return float(abs(self._vorticity).max())

    def max_speed(self) -> float:
        """The largest speed on the grid, freestream included (reads one value back)."""
        return float((self._u**2 + self._v**2).max()) ** 0.5
