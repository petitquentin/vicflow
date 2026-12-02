"""Diffusion on periodic grids."""

from __future__ import annotations

import numpy as np

# largest diffusion number dt * nu / h**2 per explicit sub-step, as in vic2d
# (the 2D stability limit of the 5-point scheme is 0.25)
MAX_DIFFUSION_NUMBER = 0.125


def diffuse(field: np.ndarray, nu: float, dt: float, h: float) -> np.ndarray:
    """Explicit 5-point diffusion over one time step.

    The step is split into as many equal sub-steps as needed to keep the
    diffusion number below ``MAX_DIFFUSION_NUMBER`` (vic2d's
    ``diffuse_scalar_2d``). Returns a new array.
    """
    if nu <= 0:
        return field.copy()
    mult = dt * nu / h**2
    nsub = 1 + int(mult / MAX_DIFFUSION_NUMBER)
    m = mult / nsub
    f = field.copy()
    for _ in range(nsub):
        lap = (
            np.roll(f, 1, axis=0)
            + np.roll(f, -1, axis=0)
            + np.roll(f, 1, axis=1)
            + np.roll(f, -1, axis=1)
            - 4 * f
        )
        f += m * lap
    return f
