"""Painters for scene files: ``kind = "python"`` blocks such as

    [obstacle]
    kind = "python"
    function = "painters.py:pebbles"   # the path is relative to the scene file
    count = 14

``pebbles`` scatters round stones, ``band`` draws a strip (a mask for a
``relax`` source) and ``stone_rgba`` shades a stone for ``galets.py``, which
paints the stones of ``pebbles`` on the images after the run.

Each function is ``f(grid, *, seed, **arguments)`` and returns a field on the
grid's nodes: ``(nx, ny)`` for a scalar, ``(3, nx, ny)`` for a color. Lengths
are in domain units (the longer side is 1) and the random draws depend on the
seed only, so a scene starts the same at 512 and at 8192 cells.
"""

from __future__ import annotations

import math

import numpy as np


def _rng(seed) -> np.random.Generator:
    return np.random.default_rng(seed)


def _window(grid, axis: int, lo: float, hi: float):
    """Node indices covering [lo, hi] along an axis and their coordinates (wrapped if periodic)."""
    n = grid.shape[axis]
    i = np.arange(math.floor(lo / grid.h), math.ceil(hi / grid.h) + 1)
    if grid.bounded[axis]:
        i = i[(i >= 0) & (i < n)]
        return i, i * grid.h
    if len(i) >= n:  # wider than the domain: every node, unwrapped around the center
        i = np.arange(n)
        center = 0.5 * (lo + hi)
        x = i * grid.h
        length = n * grid.h
        return i, x + length * np.round((center - x) / length)
    return i % n, i * grid.h


def _stamp(grid, center, reach, profile):
    """The node indices within ``reach`` of ``center`` and ``profile(dx, dy)`` there."""
    ix, x = _window(grid, 0, center[0] - reach, center[0] + reach)
    iy, y = _window(grid, 1, center[1] - reach, center[1] + reach)
    if len(ix) == 0 or len(iy) == 0:
        return
    dx = (x - center[0])[:, None]
    dy = (y - center[1])[None, :]
    return np.ix_(ix, iy), profile(dx, dy)


def _pebble_layout(grid, seed, count, radius, box, gap, tries):
    """Centers and radii of the stones of ``pebbles`` (drawn from ``seed`` only)."""
    rng = _rng(seed)
    x0, y0, x1, y1 = box
    lo, hi = radius
    placed: list[tuple[float, float, float]] = []
    ly = grid.ny * grid.h
    for _ in range(tries):
        if len(placed) == count:
            break
        r = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        c = (rng.uniform(x0 + r, x1 - r), rng.uniform(y0, y1))
        ok = True
        for px, py, pr in placed:
            dy = c[1] - py
            if not grid.bounded[1]:
                dy -= ly * round(dy / ly)
            if math.hypot(c[0] - px, dy) < r + pr + gap:
                ok = False
                break
        if ok:
            placed.append((c[0], c[1], r))
    return placed


def pebbles(
    grid,
    *,
    seed,
    count: int = 24,
    radius=(0.006, 0.03),
    box=(0.15, 0.0, 0.7, 1.0),
    gap: float = 0.012,
    edge: float | None = None,
    tries: int = 4000,
    grow: float = 0.0,
):
    """Round stones scattered in ``box`` (x0, y0, x1, y1), ``(nx, ny)``: an obstacle field.

    ``count`` disks, radii log-uniform in ``radius``, at least ``gap`` apart
    (rim to rim, fewer stones if they do not fit in ``tries`` draws). Soft rims
    ``edge`` wide (default two cells, as ``scenes.disk``). Periodic axes wrap.
    The stones depend on ``seed`` and these arguments only. ``grow`` (cells,
    negative to shrink) moves the rims without moving the stones.
    """
    edge = 2 * grid.h if edge is None else float(edge)
    out = np.zeros(grid.shape)
    for px, py, r in _pebble_layout(grid, seed, count, radius, box, gap, tries):
        r = max(r + grow * grid.h, 0.5 * grid.h)
        hit = _stamp(
            grid,
            (px, py),
            r + edge,
            lambda dx, dy, r=r: np.clip(0.5 - (np.hypot(dx, dy) - r) / edge, 0, 1),
        )
        if hit is None:
            continue
        idx, w = hit
        out[idx] = np.maximum(out[idx], w)
    return out


def stone_rgba(
    dx, dy, r, base, *, light=(-0.55, 0.65), grain=0.12, edge, tilt=0.0, phase=(0, 0, 0)
):
    """A stone of radius ``r`` and color ``base`` at offsets ``dx, dy``: ``(rgb, alpha)``.

    Shaded as a low dome lit from ``light`` (x, y), with a darker wet rim and
    a granite ``grain`` along the direction ``tilt``; ``alpha`` is the soft
    coverage (rim ``edge`` wide). Used by ``galets.py`` to paint the stones of
    ``pebbles`` over the images: they never change, so they are painted after
    the run rather than into the colors, where the flow would carry the paint
    off into the wakes.
    """
    lx, ly = light
    lz = 0.6
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / norm, ly / norm, lz / norm
    rho = np.clip(np.hypot(dx, dy) / r, 0, 1)
    nz = np.sqrt(1 - 0.85 * rho**2)  # a low dome
    diffuse = np.clip(0.92 * (dx * lx + dy * ly) / r + nz * lz, 0, 1)
    shade = 0.35 + 0.75 * diffuse + 0.25 * diffuse**24  # ambient, diffuse, a soft highlight
    shade = shade * (1 - 0.35 * np.clip((rho - 0.82) / 0.18, 0, 1) ** 2)  # darker wet rim
    u = (dx * np.cos(tilt) + dy * np.sin(tilt)) / r  # granite: incommensurate waves, stone units
    v = (-dx * np.sin(tilt) + dy * np.cos(tilt)) / r
    g = (
        np.sin(7 * u + 2 * v + phase[0])  # a few waves per stone: no moire on small stones
        * np.sin(9 * v - 2 * u + phase[1])
        * np.sin(5 * (u + v) + phase[2])
    )
    shade = shade * (1 + grain * g)
    alpha = np.clip(0.5 - (np.hypot(dx, dy) - r) / edge, 0, 1)
    rgb = np.clip(np.asarray(base, dtype=float)[:, None, None] * shade[None], 0, 1)
    return rgb, alpha


def band(
    grid, *, seed=None, low: float = 0.0, high: float = 0.05, edge: float = 0.01, axis: int = 1
):
    """1 between ``low`` and ``high`` along ``axis`` (soft edges ``edge`` wide), 0 elsewhere.

    A mask for a ``relax`` source: a strip along a wall that is heated or cooled.
    """
    coord = grid.coords()[axis]
    return np.clip((coord - low) / edge + 0.5, 0, 1) * np.clip((high - coord) / edge + 0.5, 0, 1)
