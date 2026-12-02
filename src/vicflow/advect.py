"""Semi-Lagrangian advection with M4' interpolation on periodic grids.

Each node looks back along the flow: an RK4 backtrace through the current
(frozen) velocity field finds where its fluid came from, and the advected
fields are interpolated there with the 4th-order M4' kernel. This is the
scheme of vic2d (``moc_advect_2d`` with order 4 and M4' interpolation).

Positions are expressed in grid-index units: node ``(i, j)`` is at ``(i, j)``.
"""

from __future__ import annotations

import numpy as np


def m4p_weights(t: np.ndarray) -> np.ndarray:
    """M4' weights of the nodes at offsets -1, 0, 1, 2 from ``floor(x)``.

    ``t = x - floor(x)`` is in ``[0, 1)``. Returns an array of shape
    ``(4, *t.shape)``. M4' is the Catmull-Rom spline (Keys, a = -0.5), the
    cubic convolution kernel that is 3rd-order accurate; the weights always
    sum to 1.
    """
    t2 = t * t
    t3 = t2 * t
    return np.stack(
        [
            0.5 * (-t3 + 2 * t2 - t),
            1.5 * t3 - 2.5 * t2 + 1,
            -1.5 * t3 + 2 * t2 + 0.5 * t,
            0.5 * (t3 - t2),
        ]
    )


def interpolate(fields: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Interpolate periodic fields at arbitrary positions.

    ``fields`` has shape ``(k, nx, ny)``; ``px`` and ``py`` are positions in
    grid-index units, of any common shape. Returns shape ``(k, *px.shape)``.
    """
    _, nx, ny = fields.shape
    fx = np.floor(px)
    fy = np.floor(py)
    wx = m4p_weights(px - fx)
    wy = m4p_weights(py - fy)
    ix = fx.astype(np.intp) - 1
    iy = fy.astype(np.intp) - 1

    out = np.zeros((fields.shape[0], *px.shape), dtype=fields.dtype)
    for a in range(4):
        xa = (ix + a) % nx
        for b in range(4):
            yb = (iy + b) % ny
            out += (wx[a] * wy[b]) * fields[:, xa, yb]
    return out


def backtrace_rk4(
    u: np.ndarray, v: np.ndarray, dt: float, h: float
) -> tuple[np.ndarray, np.ndarray]:
    """Departure points of every node after one RK4 step backwards in time.

    ``u, v`` are node velocities in domain units, ``h`` the cell size.
    Returns the departure positions in grid-index units.
    """
    nx, ny = u.shape
    x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij")
    s = dt / h
    vel = np.stack([u, v])

    k2 = interpolate(vel, x - 0.5 * s * u, y - 0.5 * s * v)
    k3 = interpolate(vel, x - 0.5 * s * k2[0], y - 0.5 * s * k2[1])
    k4 = interpolate(vel, x - s * k3[0], y - s * k3[1])
    ubar = (u + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
    vbar = (v + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
    return x - s * ubar, y - s * vbar


def advect(fields: np.ndarray, u: np.ndarray, v: np.ndarray, dt: float, h: float) -> np.ndarray:
    """Advect fields of shape ``(k, nx, ny)`` by one time step."""
    px, py = backtrace_rk4(u, v, dt, h)
    return interpolate(fields, px, py)
