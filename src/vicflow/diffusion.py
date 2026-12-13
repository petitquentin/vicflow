"""Explicit diffusion, periodic, with walls or open."""

from __future__ import annotations

import numpy as np

from .grid import boundary_kind

# largest diffusion number dt * nu / h**2 per explicit sub-step, as in vic2d
# (the 2D stability limit of the 5-point scheme is 0.25)
MAX_DIFFUSION_NUMBER = 0.125


def second_difference(f: np.ndarray, axis: int, boundary, zero_outside: bool = False) -> np.ndarray:
    """``f[i+1] - 2 f[i] + f[i-1]`` along ``axis`` (times h^2).

    ``zero_outside`` marks the vorticity. On a wall axis, the wall nodes of
    the scalars see their mirror image beyond the wall (zero flux):
    ``2 (f[1] - f[0])``, which keeps every value within the range of its
    neighbours (vic2d's one-sided ``-f[2] + 6 f[1] - 5 f[0]`` does not: a
    density drifted 1 % out of its range at a wall over a few thousand
    steps). The vorticity keeps vic2d's stencil (``diffuse_scalar_2d``); the
    no-slip condition sets its wall values anyway. On an open axis the edge
    nodes see a copy of themselves beyond the edge (zero gradient, no flux
    out): ``f[1] - f[0]``; or zero for the vorticity, of which there is none
    outside: ``f[1] - 2 f[0]``.
    ``boundary`` is a boundary type, or a bool (True: walls, False:
    periodic).
    """
    kind = boundary_kind(boundary)
    if kind == "periodic":
        return np.roll(f, 1, axis) + np.roll(f, -1, axis) - 2 * f
    g = np.moveaxis(f, axis, 0)
    d = np.empty_like(g)
    d[1:-1] = g[2:] + g[:-2] - 2 * g[1:-1]
    if kind == "wall" and zero_outside:
        d[0] = -g[2] + 6 * g[1] - 5 * g[0]
        d[-1] = -g[-3] + 6 * g[-2] - 5 * g[-1]
    elif kind == "wall":
        d[0] = 2 * (g[1] - g[0])
        d[-1] = 2 * (g[-2] - g[-1])
    else:
        c = 2 if zero_outside else 1
        d[0] = g[1] - c * g[0]
        d[-1] = g[-2] - c * g[-1]
    return np.moveaxis(d, 0, axis)


def diffuse(
    field: np.ndarray,
    nu: float,
    dt: float,
    h: float,
    boundaries: tuple = ("periodic", "periodic"),
    zero_outside: bool = False,
) -> np.ndarray:
    """Explicit 5-point diffusion over one time step.

    ``field`` has shape ``(nx, ny)``, or ``(k, nx, ny)`` for a stack of fields
    diffused together (e.g. color channels). The step is split into as many
    equal sub-steps as needed to keep the diffusion number below
    ``MAX_DIFFUSION_NUMBER`` (vic2d's ``diffuse_scalar_2d``). ``boundaries``
    are the boundary types of the x and y axes, and ``zero_outside`` whether
    the field is zero beyond open ones (see ``second_difference``). Returns a
    new array.
    """
    if nu <= 0:
        return field.copy()
    mult = dt * nu / h**2
    nsub = 1 + int(mult / MAX_DIFFUSION_NUMBER)
    m = mult / nsub
    f = field.copy()
    ax = f.ndim - 2  # the x axis
    for _ in range(nsub):
        f += m * (
            second_difference(f, ax, boundaries[0], zero_outside)
            + second_difference(f, ax + 1, boundaries[1], zero_outside)
        )
    return f
