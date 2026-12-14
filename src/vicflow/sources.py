"""Sources: what is added to the flow during a run.

A source is any callable ``source(sim, dt)`` in ``Simulation.sources``. At the
start of each step, it is called with the simulation, whose fields and time
are those of the start of the step, and the length ``dt`` of the step. It
returns the change it makes to the fields over that step, as a dict with any
of the keys ``"vorticity"``, ``"density"`` and ``"color"`` (arrays of the
field's shape, or that broadcast to it: a ``(nx, ny)`` array adds the same to
every color channel), or ``None`` when it does nothing this step. Every
source sees the same state; their changes add up. They enter the step where
buoyancy does: before diffusion and advection, so that the velocity is solved
once per step, from the vorticity they changed (assigning ``sim.vorticity``
between steps costs an extra Poisson solve). Like buoyancy, this splitting is
first order in time: a source acts on the flow from the next step on.

A change made at once rather than at a rate (an :class:`Impulse`) is a jump
in time, which the velocity extrapolation of ``time_order=2`` must not cross:
a source with a true ``impulsive`` attribute that changes the vorticity makes
the next step take the velocity as it is, like assigning ``sim.vorticity``
does, without its extra solve.

The changes may be NumPy arrays or arrays of the simulation's backend (torch
tensors on its device); NumPy arrays are copied to the device at every step,
which costs time on large GPU grids: the sources below keep a copy on the
device.

The classes below cover the forcings of vic2d and a few more. They act over
a window of time ``[start, end)``; a step that overlaps it in part gets the
matching part of the change, so the result does not depend on how the steps
fall. Sources are not saved by :meth:`Simulation.save` (their ``repr`` is,
as a record): pass them again to :meth:`Simulation.load`. The random ones draw
from their seed, their field and the step number, so a run resumed on the
same backend, device and dtype gets the same noise.

This module is experimental: its classes may change between minor versions.
"""

from __future__ import annotations

import math

import numpy as np

FIELDS = ("vorticity", "density", "color")


def _check_field(field: str) -> str:
    if field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}, got {field!r}")
    return field


def _window(start: float, end: float) -> tuple[float, float]:
    start, end = float(start), float(end)
    if not start <= end:
        raise ValueError(f"start must not be after end, got start={start}, end={end}")
    return start, end


def _field_of(sim, field: str, source):
    f = getattr(sim, field)
    if f is None:
        raise ValueError(f"source {source!r} changes the {field}, which this run lacks")
    return f


def overlap(sim, dt: float, start: float, end: float) -> float:
    """Length of the part of the step ``[sim.time, sim.time + dt)`` in ``[start, end)``."""
    return max(0.0, min(sim.time + dt, end) - max(sim.time, start))


class _OnDevice:
    """An array kept on the device of the last simulation that used it."""

    def __init__(self, array) -> None:
        self.array = array
        self._backend = None
        self._copy = None

    def get(self, sim):
        if self._backend is not sim._backend:
            self._backend, self._copy = sim._backend, sim._backend.like(self.array)
        return self._copy


class Rate:
    """Adds ``rate`` per unit time to a field, from ``start`` to ``end``.

    ``rate`` is an array of the field's shape (or broadcasting to it) or a
    number. vic2d's heat source ``-qf heat.png -qc q`` is
    ``Rate("density", q * heat)``, with the sign of the density flipped if
    gravity is too (vicflow's default gravity points down, vic2d's up).
    """

    def __init__(self, field: str, rate, start: float = 0.0, end: float = math.inf) -> None:
        self.field = _check_field(field)
        self.rate = _OnDevice(rate)
        self.start, self.end = _window(start, end)

    def __call__(self, sim, dt: float):
        span = overlap(sim, dt, self.start, self.end)
        if span == 0.0:
            return None
        return {self.field: span * self.rate.get(sim)}

    def __repr__(self) -> str:
        return f"Rate({self.field!r}, start={self.start}, end={self.end})"


class Impulse:
    """Adds ``amount`` to a field at once, in the step that contains time ``at``.

    A splat: ``Impulse("vorticity", scenes.vortex(grid, (0.3, 0.5), 0.02, 5.0), at=1.0)``,
    or a drop of dye in a color channel. Times are compared to within a
    billionth of ``sim.dt``, so that rounding of the time (10 steps of 0.01 do not
    sum to 0.1) neither fires it a step early nor twice: at ``at = 0.1`` it
    goes in the step that starts at 0.1. An ``at`` already past when the run
    reaches it is never applied. It is ``impulsive`` (see the module).
    """

    impulsive = True

    def __init__(self, field: str, amount, at: float) -> None:
        self.field = _check_field(field)
        self.amount = _OnDevice(amount)
        self.at = float(at)

    def __call__(self, sim, dt: float):
        # the rounding of the time; one tolerance for every step (from the
        # simulation's dt, not this step's), so that the windows of a short step
        # and a long one still meet end to end, without a gap or an overlap
        eps = 1e-9 * sim.dt
        if not sim.time - eps <= self.at < sim.time + dt - eps:
            return None
        return {self.field: self.amount.get(sim)}

    def __repr__(self) -> str:
        return f"Impulse({self.field!r}, at={self.at})"


class Noise:
    """Random values added at every node and every step: grid-scale stirring.

    Each step adds ``amplitude * sqrt(dt) * r`` with ``r`` uniform in
    ``[-1, 1)``, independent from node to node and from step to step: a
    white noise in time, whose effect over a given time does not depend on
    the size of the steps. vic2d's ``-va a`` adds ``a * dt * r`` instead,
    which does: with its fixed step ``dt``, that is ``amplitude = a * sqrt(dt)``.

    The values depend on ``seed``, the field and the step number only, so a
    run resumed from a file on the same backend, device and dtype gets the
    same noise (another device draws other values), and the same seed on two
    fields gives two unrelated noises. ``seed=None`` draws one (kept in
    ``self.seed``). vic2d's ramp ``-vas`` is not reproduced: use ``start`` and
    ``end``, or a source of your own.
    """

    def __init__(
        self,
        amplitude: float,
        field: str = "vorticity",
        seed: int | None = None,
        start: float = 0.0,
        end: float = math.inf,
    ) -> None:
        self.field = _check_field(field)
        self.amplitude = float(amplitude)
        self.seed = int(np.random.SeedSequence().entropy) if seed is None else int(seed)
        if self.seed < 0:
            raise ValueError(f"seed must not be negative, got {seed}")
        self.start, self.end = _window(start, end)

    def __call__(self, sim, dt: float):
        span = overlap(sim, dt, self.start, self.end)
        if span == 0.0:
            return None
        shape = _field_of(sim, self.field, self).shape
        key = [self.seed, FIELDS.index(self.field), sim.step_count]
        state = np.random.SeedSequence(key).generate_state(2)
        seed = int(state[0]) << 32 | int(state[1])
        return {self.field: (self.amplitude * math.sqrt(span)) * sim._backend.uniform(shape, seed)}

    def __repr__(self) -> str:
        return (
            f"Noise({self.amplitude}, {self.field!r}, seed={self.seed}, "
            f"start={self.start}, end={self.end})"
        )


class Suppress:
    """Damps strong vorticity: ``w <- w * exp(-coefficient * dt * w^2)`` each step.

    vic2d's ``-vr coefficient``: weak vortices are left alone, the strongest
    are worn down, which tames a run that is getting too violent.
    """

    def __init__(self, coefficient: float, start: float = 0.0, end: float = math.inf) -> None:
        self.coefficient = float(coefficient)
        self.start, self.end = _window(start, end)

    def __call__(self, sim, dt: float):
        span = overlap(sim, dt, self.start, self.end)
        if span == 0.0:
            return None
        w = sim.vorticity
        decay = -self.coefficient * span * (w * w)
        factor = decay.exp() if hasattr(decay, "exp") else np.exp(decay)  # torch or NumPy
        return {"vorticity": w * (factor - 1)}

    def __repr__(self) -> str:
        return f"Suppress({self.coefficient}, start={self.start}, end={self.end})"


class Relax:
    """Pulls a field towards ``target`` at ``rate`` per unit time.

    Over a step, the field moves a fraction ``1 - exp(-rate * dt)`` of the
    way to the target: the gap decays as ``exp(-rate * t)`` whatever the
    steps. ``where`` (values in [0, 1], e.g. a band along an edge) limits
    and weights where it acts. Uses: keep feeding the colors of an image
    into the flow (vic2d's ``-cr f``, which mixes a fraction ``f / (1 + f)``
    of the image in at each step: ``rate = log(1 + f) / dt``, without its
    darken-only mode), keep the colors along an edge (``where`` a band
    there), or hold the density of a layer.
    """

    def __init__(
        self,
        field: str,
        target,
        rate: float,
        where=None,
        start: float = 0.0,
        end: float = math.inf,
    ) -> None:
        self.field = _check_field(field)
        self.target = _OnDevice(target)
        self.where = None if where is None else _OnDevice(where)
        self.rate = float(rate)
        self.start, self.end = _window(start, end)

    def __call__(self, sim, dt: float):
        span = overlap(sim, dt, self.start, self.end)
        if span == 0.0:
            return None
        current = _field_of(sim, self.field, self)
        change = (self.target.get(sim) - current) * -math.expm1(-self.rate * span)
        if self.where is not None:
            change = change * self.where.get(sim)
        return {self.field: change}

    def __repr__(self) -> str:
        return (
            f"Relax({self.field!r}, rate={self.rate}, where={self.where is not None}, "
            f"start={self.start}, end={self.end})"
        )
