"""Semi-Lagrangian advection with M4' interpolation on periodic grids.

Each node looks back along the flow: an RK4 backtrace finds where its fluid
was one step earlier, and the advected fields are interpolated there with
the 4th-order M4' kernel. This is the scheme of vic2d (``moc_advect_2d``
with order 4 and M4' interpolation).

vic2d keeps the velocity frozen at its current value during the backtrace,
which is only first-order accurate in time and makes the kinetic energy
drift upwards at large time steps. Given the velocity of the previous step,
the backtrace can instead extrapolate the velocity in time, which is
second-order accurate.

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
    u: np.ndarray,
    v: np.ndarray,
    dt: float,
    h: float,
    u_prev: np.ndarray | None = None,
    v_prev: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Departure points of every node after one RK4 step backwards in time.

    The step goes from time ``t + dt`` (the nodes) back to ``t``. ``u, v`` are
    the node velocities at ``t``, in domain units, and ``h`` is the cell size.

    Without ``u_prev, v_prev`` the velocity is frozen at ``(u, v)`` over the
    step, as in vic2d (first order in time). With the velocities of the
    previous step, at ``t - dt``, it is extrapolated linearly in time to
    ``t + dt/2`` and ``t + dt`` (second order).

    Returns the departure positions in grid-index units.
    """
    nx, ny = u.shape
    x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij")
    s = dt / h
    vel_now = np.stack([u, v])
    if u_prev is None or v_prev is None:
        vel_end = vel_mid = vel_now
    else:
        vel_prev = np.stack([u_prev, v_prev])
        vel_end = 2 * vel_now - vel_prev  # at t + dt
        vel_mid = 1.5 * vel_now - 0.5 * vel_prev  # at t + dt/2

    k1 = vel_end  # the nodes themselves: no interpolation needed
    k2 = interpolate(vel_mid, x - 0.5 * s * k1[0], y - 0.5 * s * k1[1])
    k3 = interpolate(vel_mid, x - 0.5 * s * k2[0], y - 0.5 * s * k2[1])
    k4 = interpolate(vel_now, x - s * k3[0], y - s * k3[1])
    ubar = (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
    vbar = (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
    return x - s * ubar, y - s * vbar


def advect(
    fields: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dt: float,
    h: float,
    u_prev: np.ndarray | None = None,
    v_prev: np.ndarray | None = None,
) -> np.ndarray:
    """Advect fields of shape ``(k, nx, ny)`` by one time step.

    See ``backtrace_rk4`` for the meaning of ``u_prev, v_prev``.
    """
    px, py = backtrace_rk4(u, v, dt, h, u_prev, v_prev)
    return interpolate(fields, px, py)
