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
