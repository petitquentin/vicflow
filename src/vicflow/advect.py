"""Semi-Lagrangian advection with M4' interpolation.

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

Near a wall, the interpolation stencil reaches past the wall: like vic2d,
it reads the mirror nodes instead (``-i`` for ``i < 0``), which interpolates
the field's even extension across the wall. Departure points outside the
domain are handled the same way. Beyond an open boundary, the scalars are
extended by their edge values (zero gradient), so what flows in through an
open boundary is what sits on its edge, while the vorticity reads zero there:
there is none outside the domain (the Poisson solve assumes so), and an edge
value carried in would feed new vorticity into the flow for as long as it
lasts.

M4' is not monotone: at a sharp front (a density interface, a dye edge) it
overshoots, creating values outside the field's range that grow into grid-
scale ripples. The optional limiter clips each interpolated value to the
range of the 4 nodes of the cell it falls in (Bermejo & Staniforth 1992,
"quasi-monotone" semi-Lagrangian): no new extrema, at the price of some
extra numerical diffusion at fronts and the exact conservation of the
field's integral. Smooth regions are almost untouched. vic2d has no limiter
(a comment marks where it was meant to go), so it is off by default.
"""

from __future__ import annotations

import numpy as np

from .grid import boundary_kind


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


def node_index(i: np.ndarray, n_nodes: int, boundary) -> np.ndarray:
    """Map any integer node index onto the stored nodes ``0 .. n_nodes - 1``.

    Periodic: wrap around. Walls: reflect about both walls (``-i`` for
    ``i < 0``, ``2 n - i`` beyond node ``n = n_nodes - 1``), i.e. wrap with
    period ``2 n`` and fold back the second half. Open: the nearest end node.
    ``boundary`` is a boundary type, or a bool (True: walls, False: periodic).
    """
    kind = boundary_kind(boundary)
    if kind == "periodic":
        return i % n_nodes
    if kind == "open":
        return np.clip(i, 0, n_nodes - 1)
    period = 2 * (n_nodes - 1)
    r = i % period
    return np.where(r >= n_nodes, period - r, r)


def interpolate(
    fields: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    boundaries: tuple = ("periodic", "periodic"),
    limit_from: int | None = None,
    zero_outside: int = 0,
) -> np.ndarray:
    """Interpolate fields at arbitrary positions.

    ``fields`` has shape ``(k, nx, ny)``; ``px`` and ``py`` are positions in
    grid-index units, of any common shape. ``boundaries`` are the boundary
    types of the x and y axes (see :func:`node_index`). Fields ``limit_from``
    onwards are clipped to the range of the 4 nodes around each position
    (none by default). The first ``zero_outside`` fields read zero beyond
    open boundaries instead of their edge values. Returns shape
    ``(k, *px.shape)``.
    """
    if limit_from is not None and limit_from < 0:
        raise ValueError(f"limit_from must be >= 0, got {limit_from}")
    _, nx, ny = fields.shape
    fx = np.floor(px)
    fy = np.floor(py)
    wx = m4p_weights(px - fx)
    wy = m4p_weights(py - fy)
    ix = fx.astype(np.intp) - 1
    iy = fy.astype(np.intp) - 1
    kinds = [boundary_kind(b) for b in boundaries]
    zeroed = zero_outside > 0 and "open" in kinds

    def node(a, b):
        """The fields at the stencil node (ix + a, iy + b)."""
        i, j = ix + a, iy + b
        f = fields[:, node_index(i, nx, kinds[0]), node_index(j, ny, kinds[1])]
        if zeroed:
            inside = np.ones(np.shape(i), dtype=bool)
            if kinds[0] == "open":
                inside &= (i >= 0) & (i < nx)
            if kinds[1] == "open":
                inside &= (j >= 0) & (j < ny)
            f[:zero_outside] *= inside  # f is a copy (fancy indexing)
        return f

    out = np.zeros((fields.shape[0], *px.shape), dtype=fields.dtype)
    for a in range(4):
        for b in range(4):
            out += (wx[a] * wy[b]) * node(a, b)

    if limit_from is not None and limit_from < fields.shape[0]:
        lim = slice(limit_from, None)
        corners = [node(a, b)[lim] for a in (1, 2) for b in (1, 2)]
        lo = np.minimum.reduce(corners)
        hi = np.maximum.reduce(corners)
        out[lim] = np.clip(out[lim], lo, hi)
    return out


def deposit(
    values: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    shape: tuple[int, int],
    boundaries: tuple = ("periodic", "periodic"),
) -> np.ndarray:
    """Spread values carried by points onto the nodes: the transpose of :func:`interpolate`.

    ``values`` is ``(k, m)``, at the positions ``px, py`` (grid-index units,
    ``(m,)``); returns ``(k, *shape)``. Each point gives its value to the
    16 nodes around it with the M4' weights, which sum to 1, so the total is
    kept. Beyond a periodic edge the nodes wrap, beyond a wall they are
    mirrored back (the adjoint of reading mirror nodes), and beyond an open
    edge the share is dropped (the adjoint of reading zero there, as the
    vorticity does: nothing outside is tracked).
    """
    k = values.shape[0]
    nx, ny = shape
    fx = np.floor(px)
    fy = np.floor(py)
    wx = m4p_weights(px - fx)
    wy = m4p_weights(py - fy)
    ix = fx.astype(np.intp) - 1
    iy = fy.astype(np.intp) - 1
    kinds = [boundary_kind(b) for b in boundaries]
    out = np.zeros((k, nx * ny), dtype=values.dtype)
    for a in range(4):
        for b in range(4):
            i, j = ix + a, iy + b
            w = wx[a] * wy[b]
            if kinds[0] == "open":
                w = np.where((i >= 0) & (i < nx), w, 0)
            if kinds[1] == "open":
                w = np.where((j >= 0) & (j < ny), w, 0)
            flat = node_index(i, nx, kinds[0]) * ny + node_index(j, ny, kinds[1])
            for f in range(k):
                out[f] += np.bincount(flat, weights=w * values[f], minlength=nx * ny)
    return out.reshape(k, nx, ny)


def extrapolate(now, prev, dt: float, dt_prev: float | None = None):
    """Velocity extrapolated linearly in time to ``t + dt/2`` and ``t + dt``.

    ``now`` is the velocity at ``t``, ``prev`` the one at ``t - dt_prev``
    (``dt_prev`` defaults to ``dt``). Works on NumPy arrays and torch tensors.
    """
    if dt_prev is None or dt_prev == dt:
        return 1.5 * now - 0.5 * prev, 2 * now - prev  # the same, rounded as before
    r = dt / dt_prev
    slope = now - prev
    return now + (0.5 * r) * slope, now + r * slope


def backtrace_rk4(
    u: np.ndarray,
    v: np.ndarray,
    dt: float,
    h: float,
    u_prev: np.ndarray | None = None,
    v_prev: np.ndarray | None = None,
    boundaries: tuple = ("periodic", "periodic"),
    dt_prev: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Departure points of every node after one RK4 step backwards in time.

    The step goes from time ``t + dt`` (the nodes) back to ``t``. ``u, v`` are
    the node velocities at ``t``, in domain units, and ``h`` is the cell size.

    Without ``u_prev, v_prev`` the velocity is frozen at ``(u, v)`` over the
    step, as in vic2d (first order in time). With the velocities of the
    previous step, at ``t - dt_prev`` (``dt_prev`` defaults to ``dt``), it is
    extrapolated linearly in time to ``t + dt/2`` and ``t + dt`` (second order).

    Returns the departure positions in grid-index units.
    """
    nx, ny = u.shape
    x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij")
    s = dt / h
    vel_now = np.stack([u, v])
    if u_prev is None or v_prev is None:
        vel_end = vel_mid = vel_now
    else:
        vel_mid, vel_end = extrapolate(vel_now, np.stack([u_prev, v_prev]), dt, dt_prev)

    k1 = vel_end  # the nodes themselves: no interpolation needed
    k2 = interpolate(vel_mid, x - 0.5 * s * k1[0], y - 0.5 * s * k1[1], boundaries)
    k3 = interpolate(vel_mid, x - 0.5 * s * k2[0], y - 0.5 * s * k2[1], boundaries)
    k4 = interpolate(vel_now, x - s * k3[0], y - s * k3[1], boundaries)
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
    boundaries: tuple = ("periodic", "periodic"),
    limit_from: int | None = None,
    dt_prev: float | None = None,
    zero_outside: int = 0,
) -> np.ndarray:
    """Advect fields of shape ``(k, nx, ny)`` by one time step.

    See ``backtrace_rk4`` for the meaning of ``u_prev, v_prev, dt_prev``, and
    ``interpolate`` for ``limit_from`` and ``zero_outside`` (the vorticity:
    1). The velocity is never limited, and extended by its edge values
    beyond open boundaries.
    """
    px, py = backtrace_rk4(u, v, dt, h, u_prev, v_prev, boundaries, dt_prev)
    return interpolate(fields, px, py, boundaries, limit_from, zero_outside)
