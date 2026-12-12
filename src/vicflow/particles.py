"""Particles carried by the flow, and the trails they draw.

A :class:`Particles` set given to ``Simulation(particles=...)`` moves with the
flow at every step. Particles are passive unless they have a ``mass``: then
the fluid takes the opposite of their drag (two-way coupling), and a cloud
of heavy particles stirs the fluid around it. Each has a position (domain
units, like ``Grid.coords``), a velocity, a response time ``tau``, a
settling speed, a speed factor, a mass and, optionally, a color.

- With ``tau = 0`` (the default), a particle is a tracer: it moves at the
  fluid's velocity. The step is Heun's method with the velocity at the start
  and at the end of the fluid step, second order in time.
- With ``tau > 0``, it is a small heavy particle: its velocity relaxes
  towards the fluid's over the time ``tau`` (Stokes drag), so it lags behind
  sharp turns and is flung out of vortices. Over a step, the fluid velocity
  along the path is taken constant (the same Heun average), and the drag is
  integrated exactly, which is stable for any ``tau`` and time step.
- ``settling`` is the speed at which a particle falls through still fluid,
  along ``Simulation``'s gravity (sand, rain, snow); a simulation with
  particles accepts a ``gravity`` without a density field.

Heun's predictor moves the particle the way the corrector does (drag and
settling included), so tracers, heavy and settling particles are all
second order in time.

vic2d's particles (``particles.c``) relax their velocity by a fixed fraction
per step, ``(f u_p + u) / (1 + f)`` with ``f`` the ballistic coefficient
(``-pb``) times a mass derived from the color: that is ``tau = f dt`` with
an implicit Euler step, so the same run at another time step behaves
differently. Here ``tau`` is a time.

Beyond a periodic edge a particle wraps around, on a wall it bounces (its
velocity reflected), and through an open edge it leaves: it is removed. A
particle that would end a step inside an obstacle (solid fraction above
one half) stays where it was, at rest: settling particles pile up on
obstacles.

:class:`Trails` draws them: at each :meth:`Trails.draw`, the image fades
towards its background, then every particle lays its color along the
segment it travelled since the last draw, as vic2d's ``draw_particles``
does (``-pf`` fade, ``-pd`` weights). vic2d blends the particles one after
the other, ``(image + f c) / (1 + f)``; here all the segments of a draw are
blended at once, ``(image + sum f c) / (1 + sum f)``, which is the same for
a single particle on a pixel and does not depend on the order of the
particles (so it runs in parallel on a GPU, where the sums are atomic and
the last bits may vary). A path longer than half the image since the last
draw is a jump (particles not drawn for a long while): it is not drawn.


With a ``mass``, the drag impulse a particle receives over a step (its
change of velocity minus what gravity gave it) is taken from the fluid:
spread onto the 16 nodes around the middle of its path with the M4'
weights (the transpose of the velocity's interpolation, so momentum is
kept exactly), divided by the cell area, and its curl added to the
vorticity at the start of the next step. Wall nodes take the mirrored
shares; beyond an open edge they are lost. On GPUs the shares are summed in
64-bit fixed point, so a run repeats exactly. vic2d's particles do not act
on the flow.

This module is experimental: it may still change between minor versions.
"""

from __future__ import annotations

import math

import numpy as np

from .grid import Grid


def _xp(a):
    """The array module of ``a``: numpy, or torch for tensors."""
    if type(a).__module__.startswith("torch"):
        import torch

        return torch
    return np


def _where(cond, a, b):
    return _xp(cond).where(cond, a, b)


def _cat(arrays):
    xp = _xp(arrays[0])
    return xp.cat(arrays) if xp is not np else np.concatenate(arrays)


def _floor(a):
    return _xp(a).floor(a)


def _per_particle(value, n: int, name: str) -> np.ndarray:
    """A scalar or n values, as a float64 array of n."""
    a = np.asarray(_numpy(value), dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"{name} has shape {a.shape}, expected a number or ({n},)")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has NaNs or infinities")
    return a


def _numpy(a):
    if hasattr(a, "detach"):
        return a.detach().cpu().numpy()
    return a


def uniform(grid: Grid, count: int, seed=None) -> np.ndarray:
    """``count`` positions drawn uniformly over the domain, ``(count, 2)``."""
    rng = np.random.default_rng(seed)
    size = np.array([grid.nx * grid.h, grid.ny * grid.h])
    return rng.random((count, 2)) * size


def inside(grid: Grid, mask, count: int, seed=None) -> np.ndarray:
    """``count`` positions drawn uniformly where ``mask`` (on the nodes) is true.

    Each position is a node where the mask holds, moved by up to half a cell
    each way, so the particles fill the region evenly rather than sitting on
    the nodes. ``mask`` may also be weights (e.g. a density): nodes are drawn
    in proportion to them. On a periodic axis the half cells beyond the
    ends wrap around; on a walled or open one they fold back into the
    domain, and the end nodes (which only have half a cell inside) weigh
    half.
    """
    rng = np.random.default_rng(seed)
    w = np.array(_numpy(mask), dtype=float)
    if w.shape != grid.shape:
        raise ValueError(f"mask has shape {w.shape}, grid is {grid.shape}")
    if w.min() < 0 or not w.sum() > 0:
        raise ValueError("mask must be non-negative and not all zero")
    for axis, bounded in enumerate(grid.bounded):
        if bounded:
            ends = [slice(None), slice(None)]
            ends[axis] = [0, -1]
            w[tuple(ends)] *= 0.5
    nodes = rng.choice(w.size, size=count, p=(w / w.sum()).ravel())
    ix, iy = np.unravel_index(nodes, w.shape)
    jitter = rng.random((count, 2)) - 0.5
    pos = (np.stack([ix, iy], axis=1) + jitter) * grid.h
    for axis, bounded in enumerate(grid.bounded):
        length = (grid.nx, grid.ny)[axis] * grid.h
        c = pos[:, axis]
        if bounded:
            pos[:, axis] = np.where(c < 0, -c, np.where(c > length, 2 * length - c, c))
        else:
            pos[:, axis] = c % length
    return pos


def colors_from(image, count: int, seed=None) -> np.ndarray:
    """``count`` colors picked from random pixels of ``image``, ``(count, channels)``.

    ``image`` is ``(channels, sx, sy)`` (e.g. :func:`vicflow.image.read_color`
    of a photo or a palette swatch, at any size), so colors come in the
    proportions of the image's areas: vic2d's ``-cl`` and ``-ca``, which give
    each new particle the color of a random pixel. vic2d also gives it a mass
    ``exp(1.5 * luminance) - 0.8`` (``vicflow.scenes.luminance``), which
    scales its ballistic coefficient (``tau = -pb * mass * dt`` here) and its
    weight in the drawing (``strength = mass ** p`` for ``-pd``'s mass power).
    """
    img = np.asarray(_numpy(image), dtype=float)
    if img.ndim != 3 or 0 in img.shape:
        raise ValueError(f"expected an image (channels, sx, sy), got shape {img.shape}")
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, img.shape[1] * img.shape[2], size=count)
    return img.reshape(img.shape[0], -1)[:, pixels].T.copy()


class Release:
    """A ``callback(sim)`` that keeps the number of particles on a schedule.

    The count is ``counts`` at ``times``, linear in between, and the first
    or last count outside: ``Release([0, 1, 3, 4], [0, 50_000, 50_000,
    5_000])`` releases particles over a time unit, keeps them, then lets most
    of them go. This is vic2d's ``-pa`` (add from step to step up to a
    count) and ``-pr`` (remove down to a count), in time units. Use it as
    the callback of :meth:`~vicflow.Simulation.run_until`,
    :meth:`~vicflow.Simulation.run` or :meth:`~vicflow.Simulation.frames`.

    New particles come from ``make(sim, count, rng)``, a dict of
    :meth:`Particles.add` arguments; by default, positions drawn uniformly
    over the domain and nothing else (give colors here if the particles have
    some, e.g. with :func:`colors_from`). The newest particles leave first,
    as in vic2d. The random draws depend on ``seed`` and the step count
    only, so a run resumed from a file releases the same particles. A
    simulation without particles gets an empty set first.
    """

    def __init__(self, times, counts, make=None, seed=0) -> None:
        self.times = np.asarray(times, dtype=float)
        self.counts = np.asarray(counts, dtype=float)
        if self.times.ndim != 1 or self.times.shape != self.counts.shape or not len(self.times):
            raise ValueError("times and counts must be two lists of the same length")
        if np.any(np.diff(self.times) < 0) or np.any(self.counts < 0):
            raise ValueError("times must increase and counts be at least 0")
        self.make = make
        self.seed = int(seed)

    def count(self, time: float) -> int:
        """The number of particles the schedule wants at ``time``."""
        return int(round(float(np.interp(time, self.times, self.counts))))

    def __call__(self, sim) -> None:
        if sim.particles is None:
            sim.particles = Particles(np.zeros((0, 2)))
        parts = sim.particles
        n, target = len(parts), self.count(sim.time)
        if target > n:
            rng = np.random.default_rng([self.seed, sim.step_count])
            if self.make is None:
                new = {"positions": uniform(sim.grid, target - n, rng)}
            else:
                new = self.make(sim, target - n, rng)
            parts.add(**new)
        elif target < n:
            parts.remove(np.arange(n) >= target)  # the newest

    def __repr__(self) -> str:
        return (
            f"Release(times={self.times.tolist()}, counts={self.counts.tolist()}, seed={self.seed})"
        )


# the arrays of one value per particle, with their defaults
PER_PARTICLE = {"tau": 0.0, "settling": 0.0, "speed": 1.0, "mass": 0.0}
# every array of a particle set
ARRAYS = ("positions", "velocity", *PER_PARTICLE, "color", "marked")


class Particles:
    """A set of particles: positions, velocities, response times, settling speeds, colors.

    ``positions`` is ``(n, 2)`` in domain units. ``velocity`` (``(n, 2)``,
    default zero) only matters for particles with inertia; tracers take the
    fluid's. ``tau`` (response time) and ``settling`` (falling speed in
    still fluid) are numbers or one value per particle, and so is ``speed``,
    which makes a particle's time run that many times faster than the
    fluid's (vic2d's ``-ps``: 2 moves twice as far along the flow per step).
    ``color`` (optional) is ``(n, channels)``, for :class:`Trails`; without
    it, particles draw white.

    ``mass`` (0 by default) makes the particles act on the flow: it is a
    particle's mass beyond that of the fluid it displaces, divided by the
    fluid's density (an area, in domain units squared). The fluid takes the
    opposite of the drag the particles feel, so heavy particles drag the
    fluid along, and a cloud of settling particles sinks like a dense blob.
    Massive particles need ``tau > 0``: the drag of a tracer is undefined.
    Settling particles whose masses add up to ``M`` per unit area weigh on
    the fluid like a density ``M * speed * settling / (tau * |gravity|)``
    would with ``buoyancy = 1``, for a light loading (``M`` well below 1):
    the drag also drags the fluid along, so a heavy loading moves with the
    particles as one mixture. The exchange is exact over a step whatever the
    loading (stable for any ``tau`` and time step).

    A :class:`~vicflow.Simulation` takes a copy of the particles it is
    given, on its backend (device and dtype), and moves that copy; read it
    as ``sim.particles.positions`` etc. Add particles with :meth:`add` and
    remove them with :meth:`remove`, between steps.
    """

    def __init__(
        self,
        positions,
        velocity=None,
        *,
        tau=0.0,
        settling=0.0,
        speed=1.0,
        mass=0.0,
        color=None,
    ) -> None:
        arrays = self._check(
            positions, velocity, color, None, tau=tau, settling=settling, speed=speed, mass=mass
        )
        self.positions, self.velocity, self.color = arrays[:3]
        for name, a in arrays[3].items():
            setattr(self, name, a)
        self._has_mass = bool(np.any(arrays[3]["mass"] != 0))
        self.marked = self.positions.copy()  # where the last trail ended
        self._backend = None
        self._grid = None

    @staticmethod
    def _check(positions, velocity, color, channels, **values):
        pos = np.array(_numpy(positions), dtype=float)
        if pos.size == 0:
            pos = pos.reshape(0, 2)
        if pos.ndim != 2 or pos.shape[1] != 2:
            raise ValueError(f"positions have shape {pos.shape}, expected (n, 2)")
        n = len(pos)
        if not np.isfinite(pos).all():
            raise ValueError("positions have NaNs or infinities")
        vel = np.zeros((n, 2)) if velocity is None else np.array(_numpy(velocity), dtype=float)
        if vel.shape != (n, 2):
            raise ValueError(f"velocity has shape {vel.shape}, expected ({n}, 2)")
        per = {}
        for name, default in PER_PARTICLE.items():
            per[name] = _per_particle(values.get(name, default), n, name)
        for name in ("tau", "speed", "mass"):
            if (per[name] < 0).any():
                raise ValueError(f"{name} must be at least 0")
        if ((per["mass"] != 0) & (per["tau"] == 0)).any():
            raise ValueError("particles with a mass need tau > 0 (a tracer's drag is undefined)")
        if color is None:
            if channels:
                raise ValueError(f"these particles have colors: give {channels} channels")
            col = None
        else:
            col = np.array(_numpy(color), dtype=float)
            if col.ndim == 1:
                col = col[:, None]
            if col.ndim != 2 or len(col) != n:
                raise ValueError(f"color has shape {col.shape}, expected ({n}, channels)")
            if channels is not None and col.shape[1] != channels:
                raise ValueError(f"color has {col.shape[1]} channels, these particles {channels}")
            if not np.isfinite(col).all():
                raise ValueError("color has NaNs or infinities")
        return pos, vel, col, per

    def __len__(self) -> int:
        return int(self.positions.shape[0])

    def _copy_to(self, backend, grid: Grid) -> Particles:
        """A copy on a simulation's backend, moved by it.

        Positions beyond a periodic edge are wrapped into the domain; beyond a
        wall or an open edge they are an error.
        """
        pos = np.array(_numpy(self.positions), dtype=float)
        marked = np.array(_numpy(self.marked), dtype=float)
        for axis, bounded in enumerate(grid.bounded):
            length = (grid.nx, grid.ny)[axis] * grid.h
            c = pos[:, axis]
            if bounded:
                if len(c) and (c.min() < 0 or c.max() > length):
                    raise ValueError(
                        f"particles outside the domain along {'xy'[axis]}: "
                        f"[{c.min():g}, {c.max():g}] not in [0, {length:g}]"
                    )
            else:
                shift = np.floor(c / length) * length
                pos[:, axis] -= shift
                marked[:, axis] -= shift
        p = object.__new__(Particles)
        p._backend, p._grid = backend, grid
        p._has_mass = self._has_mass
        for name in ("velocity", *PER_PARTICLE, "color"):
            a = getattr(self, name)
            setattr(p, name, None if a is None else backend.asarray(_numpy(a)))
        p.positions, p.marked = backend.asarray(pos), backend.asarray(marked)
        return p

    def _channels(self):
        return None if self.color is None else int(self.color.shape[1])

    def add(self, positions, velocity=None, *, color=None, **values) -> None:
        """Add particles, with the same arguments as the constructor.

        Particles with colors only take more with as many channels.
        """
        unknown = set(values) - set(PER_PARTICLE)
        if unknown:
            raise TypeError(f"unknown particle values {sorted(unknown)}")
        channels = self._channels()
        if channels is None and color is not None and len(self) > 0:
            raise ValueError("these particles have no colors")
        pos, vel, col, per = self._check(positions, velocity, color, channels, **values)
        self._has_mass = self._has_mass or bool(np.any(per["mass"] != 0))
        if channels is None and col is not None:  # none so far: take the new colors
            self.color = self._like(np.zeros((0, col.shape[1])))
        conv = self._like
        self.positions = _cat([self.positions, conv(pos)])
        self.velocity = _cat([self.velocity, conv(vel)])
        for name, a in per.items():
            setattr(self, name, _cat([getattr(self, name), conv(a)]))
        self.marked = _cat([self.marked, conv(pos)])
        if self.color is not None:
            self.color = _cat([self.color, conv(col)])

    def _like(self, a):
        if self._backend is None:
            return np.asarray(a, dtype=float)
        return self._backend.asarray(a)

    def remove(self, which) -> None:
        """Remove the particles where ``which`` (a boolean array of n) is true."""
        drop = which
        if len(drop) != len(self):
            raise ValueError(f"expected {len(self)} values, got {len(drop)}")
        self._keep(~self._like_bool(drop))

    def _like_bool(self, a):
        if self._backend is None or _xp(self.positions) is np:
            return np.asarray(_numpy(a), dtype=bool)
        import torch

        return torch.as_tensor(_numpy(a), dtype=torch.bool, device=self.positions.device)

    def _keep(self, keep) -> None:
        for name in ARRAYS:
            a = getattr(self, name)
            if a is not None:
                setattr(self, name, a[keep])

    def _move(self, u0, v0, u1, v1, dt: float, gravity, obstacle=None):
        """Move the particles over a fluid step of ``dt``.

        ``u0, v0`` is the velocity at the start of the step, ``u1, v1`` at its
        end; ``gravity`` the direction the settling speed points to;
        ``obstacle`` the solid fraction, which particles do not enter.

        Returns the change of the fluid velocity the particles' drag makes,
        ``(2, nx, ny)``, or None when no particle has a mass.
        """
        if len(self) == 0:
            return None
        b, g = self._backend, self._grid
        h = g.h
        p = self.positions
        gx, gy = gravity
        norm = math.hypot(gx, gy)
        gx, gy = (gx / norm, gy / norm) if norm > 0 else (0.0, 0.0)
        tau = self.tau
        dtp = dt * self.speed  # each particle's own time step
        inertial = tau > 0
        rate = 1 / _where(inertial, tau, tau + 1)  # 1 / tau, unused for tracers
        if self._has_mass:
            # the particles' mass per unit area around each massive particle (the
            # fluid's being 1): with it, the drag also moves the fluid, so the
            # velocities relax towards each other faster, and towards the
            # mixture's velocity rather than the fluid's
            loading = b.deposit(self.mass[None], p[:, 0] / h, p[:, 1] / h) / h**2
            phi = b.sample(loading, p[:, 0] / h, p[:, 1] / h)[0]
            phi = _where((self.mass > 0) & (phi > 0), phi, phi * 0)
        else:
            phi = tau * 0
        k = 1 + phi
        e = _where(inertial, _xp(tau).exp(-k * dtp * rate), tau * 0)
        sx, sy = self.settling * gx, self.settling * gy

        def step(ux, uy):
            """Position and velocity after dtp in a uniform fluid velocity (ux, uy).

            The drag (and settling) integrated exactly, with the fluid around
            the particle a free parcel of unit mass per area sharing the drag
            with the local mass loading phi: the relative velocity r = v - u
            decays at the rate (1 + phi) / tau towards s g / (1 + phi), and the
            mixture's momentum u + phi v only changes by gravity. With phi = 0
            (no feedback), the fluid's velocity stays (ux, uy).
            """
            out = []
            for vel, u, s in ((self.velocity[:, 0], ux, sx), (self.velocity[:, 1], uy, sy)):
                r0, r_inf = vel - u, s / k
                drift = (r0 - r_inf) * tau * (1 - e) / k  # the integral of r, beyond r_inf dt
                mix = u + phi * vel  # the mixture's momentum per area
                gain = phi * s * rate  # gravity's push on the mixture
                position = (mix * dtp + gain * dtp**2 / 2 + r_inf * dtp + drift) / k
                velocity = (mix + gain * dtp + r_inf + (r0 - r_inf) * e) / k
                out.append((position, velocity))
            (px_, vx_), (py_, vy_) = out
            return p[:, 0] + px_, p[:, 1] + py_, vx_, vy_

        # Heun: predict with the velocity at the start, correct with the mean of
        # the start and the end of the step at the predicted point
        a = b.sample(b.stack([u0, v0]), p[:, 0] / h, p[:, 1] / h)  # (2, n)
        q0, q1, _, _ = step(a[0], a[1])
        c = b.sample(b.stack([u1, v1]), q0 / h, q1 / h)
        x, y, vx, vy = step(0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1]))
        solid = None
        if obstacle is not None:
            # a particle that would end the step in a solid stays where it was,
            # at rest: it settles on the obstacle's surface
            solid = b.sample(obstacle[None], x / h, y / h)[0] > 0.5
            x, y = _where(solid, p[:, 0], x), _where(solid, p[:, 1], y)
            vx, vy = _where(solid, vx * 0, vx), _where(solid, vy * 0, vy)
        feedback = None
        if self._has_mass:
            # the drag impulse over the step: the change of velocity minus what
            # gravity gave (settling / tau along it), times the mass; the fluid
            # takes the opposite, where the particle was halfway (before any
            # wrapping), spread like the velocity was read
            ix = self.mass * ((vx - self.velocity[:, 0]) - sx * rate * dtp)
            iy = self.mass * ((vy - self.velocity[:, 1]) - sy * rate * dtp)
            if solid is not None:  # stopped by the obstacle, which takes the impulse
                ix, iy = _where(solid, ix * 0, ix), _where(solid, iy * 0, iy)
            mx, my = 0.5 * (p[:, 0] + x) / h, 0.5 * (p[:, 1] + y) / h
            feedback = -b.deposit(b.stack([ix, iy]), mx, my) / h**2
        coords, vels = [x, y], [vx, vy]
        marked = [self.marked[:, 0], self.marked[:, 1]]
        keep = None
        for axis, kind in enumerate(g.boundaries):
            length = (g.nx, g.ny)[axis] * h
            c_ = coords[axis]
            if kind == "periodic":
                shift = _floor(c_ / length) * length
                coords[axis] = c_ - shift
                marked[axis] = marked[axis] - shift
            elif kind == "wall":
                below, above = c_ < 0, c_ > length
                c_ = _where(below, -c_, _where(above, 2 * length - c_, c_))
                vels[axis] = _where(below | above, -vels[axis], vels[axis])
                coords[axis] = _clip(c_, 0.0, length)  # a jump of more than the box
            else:
                ok = (c_ >= 0) & (c_ <= length)
                keep = ok if keep is None else keep & ok
        xp = _xp(x)
        self.positions = xp.stack(coords, 1) if xp is not np else np.stack(coords, 1)
        self.velocity = xp.stack(vels, 1) if xp is not np else np.stack(vels, 1)
        self.marked = xp.stack(marked, 1) if xp is not np else np.stack(marked, 1)
        if keep is not None:
            self._keep(keep)
        return feedback

    def _arrays(self) -> dict:
        """The arrays a save file holds, by name."""
        out = {
            "particle_position": self.positions,
            "particle_velocity": self.velocity,
            "particle_marked": self.marked,
        }
        for name in PER_PARTICLE:
            out[f"particle_{name}"] = getattr(self, name)
        if self.color is not None:
            out["particle_color"] = self.color
        return out

    @classmethod
    def _from_arrays(cls, arrays: dict, path) -> Particles:
        try:
            n = len(arrays["particle_position"])
            per = {
                # files of the unreleased format 2 may predate a value: its default
                name: arrays.get(f"particle_{name}", np.full(n, default))
                for name, default in PER_PARTICLE.items()
            }
            p = cls(
                arrays["particle_position"],
                arrays["particle_velocity"],
                color=arrays.get("particle_color"),
                **per,
            )
            marked = np.asarray(arrays["particle_marked"], dtype=float)
            if marked.shape != p.positions.shape:
                raise ValueError("marked positions do not match")
            if not np.isfinite(marked).all():
                raise ValueError("marked positions have NaNs or infinities")
        except (KeyError, ValueError) as e:
            raise ValueError(f"{path}: malformed particles: {e}") from e
        p.marked = marked
        return p


def _clip(a, lo, hi):
    if _xp(a) is np:
        return np.clip(a, lo, hi)
    return a.clamp(lo, hi)


class Trails:
    """An image the particles of a simulation draw their paths on.

    ``shape`` is the image size in pixels, ``(px, py)`` (default: one pixel
    per node); like :func:`vicflow.image.resample`, pixels cover a periodic
    axis evenly and have their first and last ones on the ends of a bounded
    axis. ``channels`` (default 3, RGB). ``fade`` is the number of draws over
    which the image fades by 1/e towards ``background`` (vic2d's ``-pf``,
    100 by default). ``image`` is ``(channels, px, py)`` on the simulation's
    backend, to write with :func:`vicflow.image.write_image`.

    Each :meth:`draw` first blurs the image by ``blur`` (vic2d's ``-pid``:
    1 is one explicit diffusion step of diffusion number 0.124 on the image's
    pixels, edges without flux; 0 by default), then fades it, draws the
    paths, and with an obstacle multiplies the image by ``(1 + shade * (1 -
    obstacle)) / (1 + shade)``: the solid darkens a little more at each draw
    (vic2d's ``-mcm``, ``obstacle_shade``, 1 by default as there).
    """

    def __init__(
        self,
        sim,
        shape=None,
        *,
        channels: int = 3,
        fade: float = 100.0,
        background=0.0,
        blur: float = 0.0,
        obstacle_shade: float = 1.0,
    ):
        if sim.particles is None:
            raise ValueError("this simulation has no particles")
        if not fade > 0:
            raise ValueError(f"fade must be positive, got {fade!r}")
        if not blur >= 0 or not obstacle_shade >= 0:
            raise ValueError("blur and obstacle_shade must be at least 0")
        self.blur = float(blur)
        self.obstacle_shade = float(obstacle_shade)
        self._obstacle = (None, None, None)  # obstacle and shade last seen, the factor
        self.sim = sim
        self.shape = tuple(sim.grid.shape if shape is None else shape)
        if len(self.shape) != 2 or min(self.shape) < 2:
            raise ValueError(f"shape must be (px, py) with at least 2 pixels, got {shape!r}")
        self.channels = int(channels)
        self.fade = float(fade)
        bg = np.broadcast_to(np.asarray(background, dtype=float), (self.channels,))
        self._background = sim._backend.asarray(np.array(bg)[:, None, None])
        self.image = sim._backend.asarray(
            np.broadcast_to(bg[:, None, None], (self.channels, *self.shape))
        )
        self.reset()

    def reset(self) -> None:
        """Start the trails from where the particles are now.

        Called when the trails are created: a particle's next segment starts
        at its position then, not where it was released. The start of the
        segments is kept with the particles (``marked``), so draw one
        ``Trails`` per simulation at a time.
        """
        p = self.sim.particles
        p.marked = p.positions.clone() if _xp(p.positions) is not np else p.positions.copy()

    def _pixels(self, positions):
        """Positions in domain units -> pixel coordinates, (n,) each."""
        g = self.sim.grid
        out = []
        for axis in (0, 1):
            length = (g.nx, g.ny)[axis] * g.h
            n = self.shape[axis]
            scale = n if not g.bounded[axis] else n - 1
            out.append(positions[:, axis] * (scale / length))
        return out

    def _blurred(self, image):
        """One draw's blur: explicit diffusion, sub-stepped like the flow's."""
        number = 0.124 * self.blur
        steps = 1 + int(number / 0.125)
        number /= steps
        xp = _xp(image)
        for _ in range(steps):
            change = image * 0
            for axis, bounded in enumerate(self.sim.grid.bounded):
                dim = axis + 1
                if not bounded:
                    if xp is np:
                        change += np.roll(image, 1, dim) + np.roll(image, -1, dim) - 2 * image
                    else:
                        change += image.roll(1, dim) + image.roll(-1, dim) - 2 * image
                else:  # no flux through the ends
                    d = image.diff(dim=dim) if xp is not np else np.diff(image, axis=dim)
                    pad = [(0, 0)] * 3
                    lo, hi = list(pad), list(pad)
                    lo[dim], hi[dim] = (1, 0), (0, 1)
                    if xp is np:
                        change += np.pad(d, hi) - np.pad(d, lo)
                    else:
                        import torch.nn.functional as F

                        widths = [0, 0, 0, 0]  # last dim first
                        widths[2 * (2 - dim) + 1] = 1
                        after = F.pad(d, widths)
                        widths = [0, 0, 0, 0]
                        widths[2 * (2 - dim)] = 1
                        change += after - F.pad(d, widths)
            image = image + number * change
        return image

    def _shading(self):
        """The obstacle's darkening factor on the image's pixels, or None."""
        chi = self.sim.obstacle
        if chi is None or self.obstacle_shade == 0:
            return None
        if self._obstacle[0] is not chi or self._obstacle[1] != self.obstacle_shade:
            g = self.sim.grid
            if self.shape == g.shape:
                pixels = chi
            else:
                from .image import resample

                bx, by = g.bounded
                target = Grid(self.shape[0] - bx, self.shape[1] - by, *g.boundaries)
                pixels = self.sim._backend.asarray(resample(_numpy(chi), target))
            m = self.obstacle_shade
            self._obstacle = (chi, m, (1 + m * (1 - pixels)) / (1 + m))
        return self._obstacle[2]

    def draw(self, strength=1.0, speed_power: float = 1.0) -> None:
        """Fade the image, then draw each particle's path since the last draw.

        A particle's weight is ``strength * speed ** speed_power``, spread
        along its segment (vic2d's ``-pd`` with its mass power left out:
        pass a per-particle ``strength`` for that); ``speed_power=0`` makes
        slow and fast particles draw alike.
        """
        parts = self.sim.particles
        if self.blur > 0:
            self.image = self._blurred(self.image)
        factor = math.exp(-1.0 / self.fade)
        self.image = self._background + (self.image - self._background) * factor
        n = len(parts)
        if n > 0:
            self._draw_paths(parts, strength, speed_power)
        shade = self._shading()
        if shade is not None:
            self.image = self.image * shade

    def _draw_paths(self, parts, strength, speed_power) -> None:
        sim = self.sim
        b = sim._backend
        n = len(parts)
        xp = _xp(parts.positions)
        x1, y1 = self._pixels(parts.positions)
        x0, y0 = self._pixels(parts.marked)
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        # a path longer than half the image since the last draw is a jump (the
        # particles were not drawn for a long time): it is not drawn
        jump = length > 0.5 * max(self.shape)
        length = _where(jump, length * 0, length)
        nseg = _floor(1.0 + 1.2 * length)
        nseg = nseg.astype(np.int64) if xp is np else nseg.to(xp.int64)
        speed = (parts.velocity[:, 0] ** 2 + parts.velocity[:, 1] ** 2 + 1e-6) ** 0.5
        w = b.like(np.asarray(_numpy(strength), dtype=float)) * speed**speed_power
        w = _where(jump, w * 0, w / nseg)
        if xp is np:
            idx = np.repeat(np.arange(n), nseg)
            start = np.repeat(np.cumsum(nseg) - nseg, nseg)
            j = np.arange(len(idx)) - start
        else:
            idx = xp.repeat_interleave(xp.arange(n, device=nseg.device), nseg)
            start = xp.repeat_interleave(xp.cumsum(nseg, 0) - nseg, nseg)
            j = xp.arange(len(idx), device=nseg.device) - start
        t = (j + 0.5) / nseg[idx]
        px = x0[idx] + t * (x1 - x0)[idx]
        py = y0[idx] + t * (y1 - y0)[idx]
        weight = w[idx]
        if parts.color is None:
            color = None
        else:
            color = parts.color[idx]
            if color.shape[1] != self.channels:
                raise ValueError(
                    f"the particles have {color.shape[1]} color channels, the image {self.channels}"
                )
        fx, fy = _floor(px), _floor(py)
        ax, ay = px - fx, py - fy
        fx = fx.astype(np.int64) if xp is np else fx.to(xp.int64)
        fy = fy.astype(np.int64) if xp is np else fy.to(xp.int64)
        nx_, ny_ = self.shape
        bounded = sim.grid.bounded
        size = nx_ * ny_
        total = (
            xp.zeros(size, dtype=self.image.dtype)
            if xp is np
            else xp.zeros(size, dtype=self.image.dtype, device=self.image.device)
        )
        sums = [total.clone() if xp is not np else total.copy() for _ in range(self.channels)]
        for dx, wx in ((0, 1 - ax), (1, ax)):
            for dy, wy in ((0, 1 - ay), (1, ay)):
                i, j_ = fx + dx, fy + dy
                f = weight * wx * wy
                if bounded[0]:
                    f = _where((i >= 0) & (i < nx_), f, f * 0)
                    i = _clip(i, 0, nx_ - 1)
                else:
                    i = i % nx_
                if bounded[1]:
                    f = _where((j_ >= 0) & (j_ < ny_), f, f * 0)
                    j_ = _clip(j_, 0, ny_ - 1)
                else:
                    j_ = j_ % ny_
                k = i * ny_ + j_
                _scatter_add(total, k, f)
                for ch in range(self.channels):
                    c = f if color is None else f * color[:, ch]
                    _scatter_add(sums[ch], k, c)
        added = xp.stack(sums) if xp is not np else np.stack(sums)
        added = added.reshape(self.channels, nx_, ny_)
        total = total.reshape(1, nx_, ny_)
        self.image = (self.image + added) / (1 + total)
        parts.marked = parts.positions.clone() if xp is not np else parts.positions.copy()


def _scatter_add(out, index, values) -> None:
    if _xp(out) is np:
        out += np.bincount(index, weights=values, minlength=out.size)
    else:
        out.index_add_(0, index, values.to(out.dtype))
