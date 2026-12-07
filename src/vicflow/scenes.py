"""Building blocks for initial fields: color bands and stripes, vortices, noise.

Every function takes a :class:`~vicflow.Grid` and returns NumPy arrays on its
nodes: ``(nx, ny)`` for a vorticity or a density, ``(3, nx, ny)`` for an RGB
color field. Combine them with ordinary array arithmetic, then pass them to
:class:`~vicflow.Simulation`::

    grid = Grid(1024, 512, "periodic", "wall")
    color = scenes.bands(grid, "dusk", wavy=0.003, seed=1)
    density = scenes.density_from_luminance(color) + 1e-3 * scenes.noise(grid, 0.004, seed=2)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=2e-6, dt=0.002,
                     density=density, color=color)

Lengths are in domain units (the longer side of the domain is 1), not in
cells, and random patterns depend on ``seed`` only, not on the resolution:
the same call on a 512 and a 4096 grid gives the same pattern, sampled more
finely. A ``seed`` is an int, a NumPy ``SeedSequence`` or ``None``, which
draws a new pattern each time.

Colors go from the bottom (or left) of the domain, palette position 0, to the
top (or right), position 1. Densities follow ``Simulation``'s default gravity,
which points down: positive is heavy.

This module is experimental: its functions may still change between minor
versions, and with them the images they make.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .grid import Grid
from .palettes import Color, Palette, get

PaletteLike = str | Palette | Sequence[Color]
# largest FFT block (complex values) when synthesizing noise
_BLOCK = 1 << 22


def _seed_sequence(seed) -> np.random.SeedSequence:
    if isinstance(seed, np.random.SeedSequence):
        return seed
    try:
        return np.random.SeedSequence(seed)
    except TypeError:
        raise TypeError(
            f"seed must be an int, None or a numpy SeedSequence, got {type(seed).__name__}"
        ) from None


def _rng(seed) -> np.random.Generator:
    return np.random.default_rng(_seed_sequence(seed))


# what a seed derived from another one is for: two uses of one seed never share a stream
_ROWS, _LAYERS, _RECIPES = 1, 2, 3


def _child(seed, *key: int) -> np.random.SeedSequence:
    """A seed derived from ``seed`` and ``key``, without changing a SeedSequence passed in."""
    ss = _seed_sequence(seed)
    return np.random.SeedSequence(
        ss.entropy, spawn_key=(*ss.spawn_key, *key), pool_size=ss.pool_size
    )


def _lengths(grid: Grid) -> tuple[float, float]:
    """Domain size along x and y."""
    return grid.nx * grid.h, grid.ny * grid.h


def _axis(axis: int) -> int:
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (x) or 1 (y), got {axis!r}")
    return axis


def _periods(grid: Grid) -> list[tuple[float, int]]:
    """Per axis, the period of the Fourier modes and its number of samples: the
    domain on a periodic axis, the domain and its mirror image (twice the
    length) on a walled or open one, so that a pattern does not have to wrap
    across its ends."""
    return [
        (n * grid.h * (2 if wall else 1), n * (2 if wall else 1))
        for n, wall in zip((grid.nx, grid.ny), grid.bounded, strict=True)
    ]


def _lattice_sum(grid: Grid, f: Callable[[np.ndarray, np.ndarray], np.ndarray], kmax: float):
    """The sum of ``f(k_x, k_y)`` over all the modes with ``|k_x|, |k_y| <= kmax``."""
    (px, _), (py, _) = _periods(grid)
    mx, my = (int(np.ceil(kmax * p / (2 * np.pi))) for p in (px, py))
    ky = 2 * np.pi * np.arange(-my, my + 1) / py
    kx = 2 * np.pi * np.arange(-mx, mx + 1) / px
    rows = max(1, _BLOCK // len(ky))
    return sum(np.sum(f(kx[i : i + rows, None], ky[None, :])) for i in range(0, len(kx), rows))


def _signed(count: int) -> np.ndarray:
    """``0, 1, -1, 2, -2, ...``: the first ``count`` integers by increasing size."""
    j = np.arange(count)
    return np.where(j % 2 == 1, (j + 1) // 2, -(j // 2))


def _random_field(
    grid: Grid,
    amplitude: Callable[[np.ndarray, np.ndarray], np.ndarray],
    kmax: float,
    seed,
) -> np.ndarray:
    """A random sum of Fourier modes, the same at every resolution.

    The modes are those of the box of :func:`_periods`. Each mode ``k`` (an
    angular wavenumber) with ``|k_x|, |k_y| <= kmax`` gets the coefficient
    ``amplitude(k_x, k_y) * (a + i b)``, ``a`` and ``b`` standard normal. A
    row of modes (one ``k_x``) draws them from its own generator, seeded by
    ``seed`` and ``k_x``, in the order ``k_y = 0, 1, -1, 2, -2, ...``: a grid
    that holds more modes extends the rows of a coarser one, and the
    coefficients do not depend on the grid. The modes a grid cannot hold
    (beyond its Nyquist wavenumber) are dropped, and never drawn.

    Returns the real part of the sum on the grid's nodes, not normalized.
    """
    (px, sx), (py, sy) = _periods(grid)
    keep_x, keep_y = (
        min(int(np.ceil(kmax * p / (2 * np.pi))), (s - 1) // 2) for p, s in ((px, sx), (py, sy))
    )
    my = _signed(2 * keep_y + 1)
    ky = 2 * np.pi * my / py
    mx = np.arange(-keep_x, keep_x + 1)
    nodes_x, nodes_y = grid.shape

    # sum along y, row of modes by row of modes, then along x, by blocks
    along_y = np.empty((len(mx), nodes_y), dtype=np.complex128)
    rows = max(1, _BLOCK // sy)
    for i in range(0, len(mx), rows):
        block = np.zeros((len(mx[i : i + rows]), sy), dtype=np.complex128)
        for r, m in enumerate(mx[i : i + rows]):
            key = 2 * m if m >= 0 else -2 * m - 1
            z = _rng(_child(seed, _ROWS, key)).standard_normal(2 * len(my))
            block[r, my % sy] = amplitude(2 * np.pi * m / px, ky) * (z[0::2] + 1j * z[1::2])
        along_y[i : i + rows] = np.fft.ifft(block, axis=1)[:, :nodes_y] * sy
    field = np.empty(grid.shape)
    cols = max(1, _BLOCK // sx)
    for j in range(0, nodes_y, cols):
        block = np.zeros((sx, len(along_y[0, j : j + cols])), dtype=np.complex128)
        block[mx % sx] = along_y[:, j : j + cols]
        field[:, j : j + cols] = (np.fft.ifft(block, axis=0)[:nodes_x] * sx).real
    return field


def noise(grid: Grid, scale: float, seed=None) -> np.ndarray:
    """Smooth random noise with features about ``scale`` across, ``(nx, ny)``.

    Gaussian, zero mean, standard deviation about 1 (exactly 1 on average
    over seeds, when the grid resolves ``scale``). Multiply a color by
    ``1 + 0.1 * noise(...)`` to give it a grain the flow stretches into
    filaments, or add a small amount to a density to seed its instabilities.

    Only the modes the grid can hold are computed: the time and memory grow
    with the grid, up to ``(1 / scale)**2``. A scale of a few cells on an
    8192² grid needs a few gigabytes.
    """
    if not scale > 0:
        raise ValueError(f"scale must be positive, got {scale!r}")
    c = scale / (2 * np.pi)

    def amplitude(kx, ky):
        nonzero = (kx != 0) | (ky != 0)  # no constant mode
        return np.exp(-((np.hypot(kx, ky) * c) ** 2)) * nonzero

    kmax = 3.04 / c  # the amplitude is below 1e-4 beyond

    def axis_sum(period):  # sum of exp(-2 (k c)^2) over the modes of one axis
        m = int(np.ceil(kmax * period / (2 * np.pi)))
        k = 2 * np.pi * np.arange(-m, m + 1) / period
        return np.sum(np.exp(-2 * (k * c) ** 2))

    # amplitude^2 summed over all the modes but the constant one: a product of 1D sums
    (px, _), (py, _) = _periods(grid)
    total = axis_sum(px) * axis_sum(py) - 1
    return _random_field(grid, amplitude, kmax, seed) / np.sqrt(total)


def turbulence(grid: Grid, wavenumber: float = 6.0, speed: float = 0.3, seed=None) -> np.ndarray:
    """Random vorticity whose eddies are about ``1 / wavenumber`` across.

    The vorticity spectrum peaks at ``wavenumber`` waves per unit length
    (the longer side of the domain), with amplitude ``(k/k0)^2 exp(-(k/k0)^2)``
    per mode, the initial condition of ``validation/turbulence_vs_legacy.py``.
    It is scaled so that the root-mean-square speed is ``speed`` on average
    over seeds, on a doubly periodic grid; walls change the velocity it
    induces.
    """
    if not wavenumber > 0:
        raise ValueError(f"wavenumber must be positive, got {wavenumber!r}")
    k0 = 2 * np.pi * wavenumber

    def amplitude(kx, ky):
        q = np.hypot(kx, ky) / k0
        return q**2 * np.exp(-(q**2))

    def speed2(kx, ky):  # squared speed of each mode: amplitude^2 / k^2
        k2 = kx**2 + ky**2
        return np.divide(amplitude(kx, ky) ** 2, k2, out=np.zeros_like(k2), where=k2 > 0)

    kmax = 4.5 * k0
    rms_speed = np.sqrt(_lattice_sum(grid, speed2, kmax))
    return _random_field(grid, amplitude, kmax, seed) * (speed / rms_speed)


def interface(
    grid: Grid,
    position: float,
    amplitude: float = 0.0,
    *,
    modes: tuple[int, int] = (3, 24),
    axis: int = 1,
    seed=None,
) -> np.ndarray:
    """The position of a wavy line across the domain, one value per node.

    With the default ``axis=1``, a horizontal line at height ``position``,
    perturbed by a sum of cosines of ``modes[0]`` to ``modes[1]`` waves
    across the domain, each with a random amplitude (falling off as
    ``1 / k``) and phase. ``amplitude`` is its root-mean-square deviation on
    average over seeds. Returns the heights, an array over the nodes along x.
    ``axis=0`` gives a vertical line instead: x positions over the nodes
    along y.
    """
    axis = _axis(axis)
    lo, hi = modes
    if not 1 <= lo <= hi:
        raise ValueError(f"modes must be (first, last) with 1 <= first <= last, got {modes!r}")
    along = 1 - axis  # the line runs along this axis
    length = _lengths(grid)[along]
    s = np.arange(grid.shape[along]) * grid.h
    k = np.arange(lo, hi + 1)
    rng = _rng(seed)
    weight = rng.standard_normal(len(k)) / k
    phase = rng.uniform(0, 2 * np.pi, len(k))
    bump = np.cos(2 * np.pi * np.outer(s, k) / length + phase) @ weight
    return position + amplitude * bump / np.sqrt(np.sum(1.0 / k**2) / 2)


def layers(
    grid: Grid,
    count: int,
    *,
    edges: Sequence[float] | None = None,
    axis: int = 1,
    wavy: float = 0.0,
    modes: tuple[int, int] = (3, 24),
    seed=None,
) -> np.ndarray:
    """The index of the layer each node is in, ``(nx, ny)`` integers.

    ``count`` layers stacked along ``axis`` (default: horizontal layers,
    index 0 at the bottom). ``edges`` are the ``count - 1`` positions of the
    boundaries between them (default: evenly spaced). With ``wavy > 0``,
    each boundary is a random :func:`interface` of that root-mean-square
    amplitude, each with its own seed derived from ``seed``.

    Map the index to anything: ``np.linspace(-1, 1, count)[index]`` is a
    density that grows upwards, ``palette.sample(count)[index]`` a color.
    """
    axis = _axis(axis)
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    length = _lengths(grid)[axis]
    if edges is None:
        edges = np.linspace(0.0, length, count + 1)[1:-1]
    edges = np.asarray(edges, dtype=np.float64)
    if edges.shape != (count - 1,):
        raise ValueError(f"{count} layers need {count - 1} edges, got {len(edges)}")
    coord = grid.coords()[axis]
    seeds = [_child(seed, _LAYERS, i) for i in range(count - 1)]
    index = np.zeros(grid.shape, dtype=np.int64)
    for e, s in zip(edges, seeds, strict=True):
        line = interface(grid, e, wavy, modes=modes, axis=axis, seed=s)
        index += coord >= (line[:, None] if axis == 1 else line[None, :])
    return index


def bands(
    grid: Grid,
    palette: PaletteLike,
    *,
    count: int | None = None,
    edges: Sequence[float] | None = None,
    axis: int = 1,
    wavy: float = 0.0,
    modes: tuple[int, int] = (3, 24),
    seed=None,
) -> np.ndarray:
    """Bands of flat color, ``(3, nx, ny)``.

    One band per palette color, or ``count`` colors sampled along the
    palette. The other arguments are those of :func:`layers`.
    """
    palette = get(palette)
    colors = palette.colors if count is None else palette.sample(count)
    index = layers(grid, len(colors), edges=edges, axis=axis, wavy=wavy, modes=modes, seed=seed)
    return np.ascontiguousarray(np.moveaxis(colors[index], -1, 0))


def stripes(
    grid: Grid,
    palette: PaletteLike,
    *,
    width: tuple[float, float] = (0.001, 0.012),
    jitter: float = 0.15,
    axis: int = 1,
    seed=None,
) -> np.ndarray:
    """Many thin stripes whose colors drift along the palette, ``(3, nx, ny)``.

    Stripe widths are drawn uniformly in ``width`` (domain units); each
    stripe takes the palette color at its position, with its brightness
    scaled by ``1 + jitter * N(0, 1)``. The recipe of Mark J. Stock's run19
    and run27 vic2d images, from bottom to top with the default ``axis=1``.
    Stripes thinner than a cell are sampled at the nodes, so a coarse grid
    shows fewer of them.
    """
    axis = _axis(axis)
    lo, hi = width
    if not 0 < lo <= hi:
        raise ValueError(f"width must be (min, max) with 0 < min <= max, got {width!r}")
    palette = get(palette)
    length = _lengths(grid)[axis]
    rng = _rng(seed)
    starts, gains = [0.0], []
    while starts[-1] < length:
        starts.append(starts[-1] + rng.uniform(lo, hi))
        gains.append(1 + jitter * rng.standard_normal())
    starts = np.array(starts)
    centers = np.minimum(0.5 * (starts[:-1] + starts[1:]), length) / length
    colors = np.clip(palette(centers).T * np.array(gains)[:, None], 0.0, 1.0)
    s = np.arange(grid.shape[axis]) * grid.h
    which = np.minimum(np.searchsorted(starts, s, side="right") - 1, len(colors) - 1)
    line = colors[which]  # (nodes, 3)
    shape = (3, -1, 1) if axis == 0 else (3, 1, -1)
    return np.ascontiguousarray(np.broadcast_to(line.T.reshape(shape), (3, *grid.shape)))


def luminance(color) -> np.ndarray:
    """Brightness of an RGB color field, ``0.3 R + 0.6 G + 0.1 B`` (vic2d's weights)."""
    color = np.asarray(color, dtype=np.float64)
    if color.ndim < 1 or color.shape[0] != 3:
        raise ValueError(f"expected an RGB field (3, ...), got shape {color.shape}")
    return 0.3 * color[0] + 0.6 * color[1] + 0.1 * color[2]


def density_from_luminance(color, contrast: float = 4.0) -> np.ndarray:
    """A density that makes bright colors light and dark colors heavy.

    ``-contrast * (luminance - its mean)``, clipped to ``[-1, 1]``: with the
    default gravity, bright fluid rises. A negative ``contrast`` makes bright
    colors heavy instead. Where layers of different brightness alternate,
    some are stable and some overturn: the dynamics of :func:`stripes`.
    """
    lum = luminance(color)
    return np.clip(-contrast * (lum - lum.mean()), -1.0, 1.0)


def _offsets(grid: Grid, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Node positions relative to ``center``, the nearest image on periodic axes."""
    x, y = grid.coords()
    d = [x - center[0], y - center[1]]
    for i, (length, wall) in enumerate(zip(_lengths(grid), grid.bounded, strict=True)):
        if not wall:
            d[i] -= length * np.round(d[i] / length)
    return d[0], d[1]


def vortex(
    grid: Grid,
    center: tuple[float, float],
    radius: float,
    strength: float,
    *,
    core: float = 0.8,
) -> np.ndarray:
    """A round patch of vorticity, ``(nx, ny)``.

    ``strength`` inside ``core * radius``, falling to 0 at ``radius`` along a
    half cosine (vic2d's ``add_smooth_circular_blob``). Positive turns
    counterclockwise. Periodic axes wrap.
    """
    if not radius > 0 or not 0 <= core < 1:
        raise ValueError(f"need radius > 0 and 0 <= core < 1, got {radius!r}, {core!r}")
    dx, dy = _offsets(grid, center)
    r = np.hypot(dx, dy)
    inner = core * radius
    taper = 0.5 + 0.5 * np.cos(np.pi * np.clip((r - inner) / (radius - inner), 0.0, 1.0))
    return strength * taper


def disk(
    grid: Grid,
    center: tuple[float, float],
    radius: float,
    *,
    edge: float | None = None,
) -> np.ndarray:
    """1 inside a disk, 0 outside, with a linear ramp ``edge`` wide across its rim.

    An obstacle for ``Simulation(obstacle=...)`` (a cylinder), or a mask.
    The ramp is two cells wide by default (``edge=None``), which keeps a
    round obstacle from turning into a staircase; ``edge=0`` gives a sharp
    disk. Periodic axes wrap.
    """
    if not radius > 0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    edge = 2 * grid.h if edge is None else float(edge)
    if edge < 0:
        raise ValueError(f"edge must be at least 0, got {edge!r}")
    r = np.hypot(*_offsets(grid, center))
    if edge == 0:
        return (r <= radius).astype(float)
    return np.clip(0.5 - (r - radius) / edge, 0.0, 1.0)


def dipole(
    grid: Grid,
    center: tuple[float, float],
    radius: float,
    strength: float,
    *,
    angle: float = 0.0,
    separation: float | None = None,
) -> np.ndarray:
    """Two opposite vortices that travel together in the direction ``angle``.

    ``angle`` in radians, 0 to the right (+x), pi/2 upwards. The vortices
    are ``separation`` apart (default ``2 * radius``, touching) on either side
    of ``center``; ``strength`` is the peak vorticity of each.
    """
    d = 2 * radius if separation is None else separation
    nx_, ny_ = -np.sin(angle) * d / 2, np.cos(angle) * d / 2  # to the left of the motion
    left = (center[0] + nx_, center[1] + ny_)
    right = (center[0] - nx_, center[1] - ny_)
    return vortex(grid, left, radius, strength) - vortex(grid, right, radius, strength)


def shear_layer(
    grid: Grid,
    height: float,
    *,
    speed: float = 1.0,
    thickness: float = 0.01,
    wavy: float = 0.0,
    modes: tuple[int, int] = (3, 24),
    seed=None,
) -> np.ndarray:
    """A horizontal shear layer, ``-speed / thickness * sech^2((y - h(x)) / thickness)``.

    The vorticity of ``u = speed * tanh((y - h) / thickness)`` for a flat
    layer: the fluid moves at ``-speed`` below and ``+speed`` above it;
    ``h(x)`` is an :func:`interface` at ``height`` with ``wavy`` amplitude,
    whose perturbation rolls up into Kelvin-Helmholtz billows. A single
    layer has a net circulation: on a doubly periodic grid, add a second
    one of opposite ``speed`` (the Poisson solve drops the mean vorticity).
    """
    if not thickness > 0:
        raise ValueError(f"thickness must be positive, got {thickness!r}")
    h = interface(grid, height, wavy, modes=modes, seed=seed)
    _, y = grid.coords()
    e = np.exp(-2 * np.abs(y - h[:, None]) / thickness)
    return -speed / thickness * 4 * e / (1 + e) ** 2  # sech^2, without overflow
