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
finely. Explore at low resolution, then render the same scene at a higher
one. (A turbulent flow is chaotic, so the two runs keep the same large-scale
composition, not the same details.) ``seed=None`` draws a new pattern each
time.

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


def _rng(seed) -> np.random.Generator:
    return np.random.default_rng(seed)


def _children(seed, count: int) -> list[np.random.SeedSequence]:
    """``count`` independent seeds derived from ``seed`` (an int, None or a
    SeedSequence), without changing a SeedSequence passed in."""
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    return [
        np.random.SeedSequence(ss.entropy, spawn_key=(*ss.spawn_key, i), pool_size=ss.pool_size)
        for i in range(count)
    ]


def _lengths(grid: Grid) -> tuple[float, float]:
    """Domain size along x and y."""
    return grid.nx * grid.h, grid.ny * grid.h


def _axis(axis: int) -> int:
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (x) or 1 (y), got {axis!r}")
    return axis


def _random_field(
    grid: Grid,
    amplitude: Callable[[np.ndarray, np.ndarray], np.ndarray],
    kmax: float,
    seed,
    weight: Callable[[np.ndarray, np.ndarray], np.ndarray] = lambda kx, ky: 1.0,
) -> np.ndarray:
    """A random sum of Fourier modes, the same at every resolution.

    The modes are those of a periodic box: the domain on a periodic axis, the
    domain and its mirror image (twice the length) on a walled one, so that
    the pattern does not have to wrap across the walls. Each mode ``k`` (an
    angular wavenumber) with ``|k_x|, |k_y| <= kmax`` gets the coefficient
    ``amplitude(k_x, k_y) * (a + i b)``, ``a`` and ``b`` standard normal, drawn
    from a generator of its own row of modes (fixed ``k_x``), so that they do
    not depend on the grid. The modes a grid cannot hold (beyond its Nyquist
    wavenumber) are dropped, and their coefficients never drawn.

    Returns the real part of the sum on the grid's nodes, divided by the
    square root of the sum of ``weight * amplitude**2`` over all the modes,
    dropped ones included.
    """
    periods = [
        n * grid.h * (2 if wall else 1)
        for n, wall in zip((grid.nx, grid.ny), grid.walls, strict=True)
    ]
    samples = [
        n * (2 if wall else 1) for n, wall in zip((grid.nx, grid.ny), grid.walls, strict=True)
    ]
    m_max = [int(np.ceil(kmax * p / (2 * np.pi))) for p in periods]
    mx = np.arange(-m_max[0], m_max[0] + 1)
    my = np.arange(-m_max[1], m_max[1] + 1)
    kx = 2 * np.pi * mx / periods[0]
    ky = 2 * np.pi * my / periods[1]

    total = 0.0
    rows = max(1, _BLOCK // len(my))
    for i in range(0, len(mx), rows):
        a = amplitude(kx[i : i + rows, None], ky[None, :])
        total += np.sum(weight(kx[i : i + rows, None], ky[None, :]) * a**2)

    # coefficients of the modes the grid can hold
    keep_x = np.flatnonzero(np.abs(mx) <= (samples[0] - 1) // 2)
    keep_y = np.abs(my) <= (samples[1] - 1) // 2
    row_seeds = _children(seed, len(mx))
    coef = np.empty((len(keep_x), np.count_nonzero(keep_y)), dtype=np.complex128)
    for r, i in enumerate(keep_x):
        re, im = np.random.default_rng(row_seeds[i]).standard_normal((2, len(my)))
        coef[r] = (amplitude(kx[i], ky) * (re + 1j * im))[keep_y]

    # sum along y, then along x, by blocks
    mx = mx[keep_x]
    nodes_x, nodes_y = grid.shape
    along_y = np.empty((len(coef), nodes_y), dtype=np.complex128)
    rows = max(1, _BLOCK // samples[1])
    for i in range(0, len(coef), rows):
        block = np.zeros((len(coef[i : i + rows]), samples[1]), dtype=np.complex128)
        block[:, my[keep_y] % samples[1]] = coef[i : i + rows]
        along_y[i : i + rows] = np.fft.ifft(block, axis=1)[:, :nodes_y] * samples[1]
    field = np.empty(grid.shape)
    cols = max(1, _BLOCK // samples[0])
    for j in range(0, nodes_y, cols):
        block = np.zeros((samples[0], len(along_y[0, j : j + cols])), dtype=np.complex128)
        block[mx % samples[0]] = along_y[:, j : j + cols]
        field[:, j : j + cols] = (np.fft.ifft(block, axis=0)[:nodes_x] * samples[0]).real
    return field / np.sqrt(total)


def noise(grid: Grid, scale: float, seed=None) -> np.ndarray:
    """Smooth random noise with features about ``scale`` across, ``(nx, ny)``.

    Gaussian, zero mean, standard deviation about 1 (exactly 1 on average
    over seeds, when the grid resolves ``scale``). Multiply a color by
    ``1 + 0.1 * noise(...)`` to give it a grain the flow stretches into
    filaments, or add a small amount to a density to seed its instabilities.

    The time grows like ``(1 / scale)**2``: about a second for a scale of
    1/1000, on any grid.
    """
    if not scale > 0:
        raise ValueError(f"scale must be positive, got {scale!r}")

    def amplitude(kx, ky):
        nonzero = (kx != 0) | (ky != 0)  # no constant mode
        return np.exp(-((np.hypot(kx, ky) * scale / (2 * np.pi)) ** 2)) * nonzero

    # negligible (< 1e-4) beyond k scale / 2 pi = 3.04
    return _random_field(grid, amplitude, 3.04 * 2 * np.pi / scale, seed)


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

    def inverse_k2(kx, ky):  # the squared speed of a mode, per squared vorticity
        k2 = kx**2 + ky**2
        return np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 > 0)

    # normalized so that the mean squared speed, the sum of amplitude^2 / k^2, is 1
    return speed * _random_field(grid, amplitude, 4.5 * k0, seed, inverse_k2)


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
    seeds = _children(seed, count - 1)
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
    for i, (length, wall) in enumerate(zip(_lengths(grid), grid.walls, strict=True)):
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
    """A horizontal shear layer: the vorticity of ``u = speed * tanh((y - h(x)) / thickness)``.

    The fluid moves at ``-speed`` below and ``+speed`` above the layer;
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
