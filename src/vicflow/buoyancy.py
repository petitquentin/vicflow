"""Density and buoyancy (Boussinesq): vorticity created where density varies across gravity.

In the Boussinesq approximation the density only matters through gravity:
the vorticity grows at a rate ``buoyancy * (g_y d(rho)/dx - g_x d(rho)/dy)``
(vic2d's ``create_baroclinic_vorticity_2d``, with ``buoyancy`` its ``-b``).
With gravity pointing down, ``(0, -1)``, fluid with positive ``rho`` is heavy
and sinks.
"""

from __future__ import annotations

import numpy as np

from .grid import boundary_kind


def first_difference(f: np.ndarray, axis: int, boundary) -> np.ndarray:
    """``(f[i+1] - f[i-1]) / 2`` along ``axis`` (a derivative times h).

    On a wall or open axis, the end nodes use one-sided 2nd-order
    differences, as vic2d's ``find_gradient_of_scalar_2nd_2d`` on walls.
    ``boundary`` is a boundary type, or a bool (True: walls, False: periodic).
    """
    if boundary_kind(boundary) == "periodic":
        return 0.5 * (np.roll(f, -1, axis) - np.roll(f, 1, axis))
    g = np.moveaxis(f, axis, 0)
    d = np.empty_like(g)
    d[1:-1] = 0.5 * (g[2:] - g[:-2])
    d[0] = 0.5 * (-g[2] + 4 * g[1] - 3 * g[0])
    d[-1] = 0.5 * (g[-3] - 4 * g[-2] + 3 * g[-1])
    return np.moveaxis(d, 0, axis)


def baroclinic_source(
    rho: np.ndarray,
    h: float,
    buoyancy: float,
    gravity: tuple[float, float],
    boundaries: tuple = ("periodic", "periodic"),
) -> np.ndarray:
    """Rate of vorticity creation by buoyancy, ``buoyancy * (g x grad(rho))``."""
    gx, gy = gravity
    out = np.zeros_like(rho)
    if gy:
        out += gy * first_difference(rho, 0, boundaries[0])
    if gx:
        out -= gx * first_difference(rho, 1, boundaries[1])
    return out * (buoyancy / h)
