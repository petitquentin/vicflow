"""Explicit diffusion, periodic or with walls."""

from __future__ import annotations

import numpy as np

# largest diffusion number dt * nu / h**2 per explicit sub-step, as in vic2d
# (the 2D stability limit of the 5-point scheme is 0.25)
MAX_DIFFUSION_NUMBER = 0.125


def second_difference(f: np.ndarray, axis: int, wall: bool) -> np.ndarray:
    """``f[i+1] - 2 f[i] + f[i-1]`` along ``axis`` (times h^2).

    On a wall axis the wall nodes use vic2d's one-sided stencil
    ``-f[2] + 6 f[1] - 5 f[0]`` (``diffuse_scalar_2d``).
    """
    if not wall:
        return np.roll(f, 1, axis) + np.roll(f, -1, axis) - 2 * f
    g = np.moveaxis(f, axis, 0)
    d = np.empty_like(g)
    d[1:-1] = g[2:] + g[:-2] - 2 * g[1:-1]
    d[0] = -g[2] + 6 * g[1] - 5 * g[0]
    d[-1] = -g[-3] + 6 * g[-2] - 5 * g[-1]
    return np.moveaxis(d, 0, axis)


def diffuse(
    field: np.ndarray, nu: float, dt: float, h: float, walls: tuple[bool, bool] = (False, False)
) -> np.ndarray:
    """Explicit 5-point diffusion over one time step.

    ``field`` has shape ``(nx, ny)``, or ``(k, nx, ny)`` for a stack of fields
    diffused together (e.g. color channels). The step is split into as many
    equal sub-steps as needed to keep the diffusion number below
    ``MAX_DIFFUSION_NUMBER`` (vic2d's ``diffuse_scalar_2d``). ``walls`` tells
    which axes are walled (see ``second_difference``). Returns a new array.
    """
    if nu <= 0:
        return field.copy()
    mult = dt * nu / h**2
    nsub = 1 + int(mult / MAX_DIFFUSION_NUMBER)
    m = mult / nsub
    f = field.copy()
    ax = f.ndim - 2  # the x axis
    for _ in range(nsub):
        f += m * (second_difference(f, ax, walls[0]) + second_difference(f, ax + 1, walls[1]))
    return f
