"""Read the legacy vic2d reference data in tests/reference/data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import png

from vicflow.image import read_color

DATA = Path(__file__).parent / "reference" / "data"

# vic2d writes vorticity with "-vscale 100": omega = -100 + 200 * p / 65534
VORT_RANGE = (-100.0, 200.0)
TEMP_RANGE = (-1.0, 2.0)


def read_field(path: Path, vmin: float, vrange: float, periodic: bool = True) -> np.ndarray:
    """Decode a vic2d grayscale PNG into an array indexed ``[ix, iy]``.

    vic2d maps ``[vmin, vmin + vrange]`` to ``0 .. 65534`` in 16-bit images
    (``-16``) and to ``0 .. 254`` in 8-bit ones (the density, ``-tprint``).
    vic2d grids have ``n + 1`` nodes per side; on a periodic axis the last node
    duplicates the first, so it is dropped when ``periodic`` is true.
    """
    width, height, rows, info = png.Reader(filename=str(path)).read()
    if info["bitdepth"] not in (8, 16) or not info["greyscale"]:
        raise ValueError(f"{path}: expected an 8- or 16-bit grayscale PNG")
    top = 65534 if info["bitdepth"] == 16 else 254
    img = np.vstack([np.asarray(r, dtype=np.float64) for r in rows]).reshape(height, width)
    field = vmin + vrange * np.flipud(img).T / top
    return field[:-1, :-1] if periodic else field


def read_color_field(path: Path, periodic: bool = True) -> np.ndarray:
    """Decode a vic2d 16-bit RGB PNG (``-cf`` input, ``out_*.png``): ``(3, nx, ny)``, p / 65535."""
    f = read_color(path)
    return f[:, :-1, :-1] if periodic else f


def read_stats(case: str) -> np.ndarray:
    """``stat.dat`` columns: step, time, KE, max |w|, max |u|, CN, step time, total time.

    vic2d writes line ``k`` after taking step ``k``, so it describes the state
    after ``k + 1`` steps while the time column still shows ``k * dt``.
    """
    return np.loadtxt(DATA / case / "stat.dat")


def vic2d_energy(u: np.ndarray, v: np.ndarray, walls: tuple[bool, bool]) -> float:
    """Kinetic energy the way vic2d's stat.dat computes it, for comparisons.

    vic2d sums 0.5 (u^2 + v^2) over its own nodes (periodic axes carry a
    duplicate of the first node) with trapezoidal weights, sequentially in a
    float32 accumulator, x outer and y inner: on smooth fields that alone
    differs from an exact sum by up to ~1e-3.
    """
    u, v = np.asarray(u, np.float32), np.asarray(v, np.float32)
    if not walls[0]:
        u, v = np.vstack([u, u[:1]]), np.vstack([v, v[:1]])
    if not walls[1]:
        u, v = np.hstack([u, u[:, :1]]), np.hstack([v, v[:, :1]])
    nx, ny = u.shape
    wx = np.full(nx, 1 / ((nx - 1) * (ny - 1)), np.float32)
    wx[[0, -1]] *= np.float32(0.5)
    wy = np.ones(ny, np.float32)
    wy[[0, -1]] = np.float32(0.5)
    terms = (wx[:, None] * wy[None, :]) * (u * u + v * v)
    return float(np.cumsum(terms.ravel(), dtype=np.float32)[-1]) / 2
