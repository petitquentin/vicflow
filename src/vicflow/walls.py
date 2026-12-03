"""No-slip walls: wall velocity and wall vorticity.

These functions only slice and do arithmetic, so they work in place on
NumPy arrays and on torch tensors alike.
"""

from __future__ import annotations

from .grid import Grid


def apply_no_slip(u, v, grid: Grid) -> None:
    """Set the velocity on wall nodes to zero (fixed walls), in place.

    The normal component is already zero there (``psi = 0`` along the
    walls); this removes the slip of the tangential component, as vic2d's
    ``find_vels_2d`` does with its wall velocities.
    """
    wx, wy = grid.walls
    for f in (u, v):
        if wx:
            f[0] = 0
            f[-1] = 0
        if wy:
            f[:, 0] = 0
            f[:, -1] = 0


def set_wall_vorticity(omega, u, v, grid: Grid) -> None:
    """Set the vorticity on wall nodes from the velocity next to them, in place.

    ``omega = dv/dx - du/dy`` with one-sided 2nd-order differences into the
    fluid (vic2d's ``create_boundary_vorticity_2d``). With no-slip walls this
    is the vorticity that cancels the slip: diffusing it into the fluid is how
    the walls create vorticity. Corners take the value of the y walls.
    """
    wx, wy = grid.walls
    c = 0.5 / grid.h
    if wx:
        omega[0] = (-v[2] + 4 * v[1] - 3 * v[0]) * c
        omega[-1] = (v[-3] - 4 * v[-2] + 3 * v[-1]) * c
    if wy:
        omega[:, 0] = -(-u[:, 2] + 4 * u[:, 1] - 3 * u[:, 0]) * c
        omega[:, -1] = -(u[:, -3] - 4 * u[:, -2] + 3 * u[:, -1]) * c


def vic2d_mean(c, grid: Grid, axis: int):
    """Mean of the velocity component along a periodic ``axis``, the way vic2d takes it.

    vic2d's ``find_vels_2d`` sets the mean of ``u`` (periodic x) or ``v``
    (periodic y) to the freestream. Its mean runs over its own nodes, which
    include a duplicate of the first node on periodic axes, and wall nodes
    whose velocity is the slip from a one-sided derivative of psi. In terms
    of the central-difference value ``c_wall`` our Poisson solver returns on
    a wall node, that slip is ``2 c_wall - c_next``. ``c`` is the component
    before no-slip is applied; works on NumPy arrays and torch tensors, and
    returns a scalar of the same kind (no GPU synchronization).

    The slip formula assumes the "fd2" Poisson scheme; with "spectral" this
    is still an O(h) shift, but no longer exactly vic2d's.
    """
    g = c if axis == 0 else c.T  # the periodic axis first
    if grid.walls[1 - axis]:
        # columns 0 and -1 are walls: replace them by the one-sided slip
        def total(f):
            return f.sum() + (f[..., 0] - f[..., 1]).sum() + (f[..., -1] - f[..., -2]).sum()

        s = total(g) + total(g[0])  # plus the duplicate of the first row
        count = (g.shape[0] + 1) * g.shape[1]
    else:
        # doubly periodic: duplicate first row, first column, and corner
        s = g.sum() + g[0].sum() + g[:, 0].sum() + g[0, 0]
        count = (g.shape[0] + 1) * (g.shape[1] + 1)
    return s / count
