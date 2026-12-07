"""Obstacles: solid regions in the flow, by Brinkman penalization.

An obstacle is a field ``chi`` on the nodes, 1 in the solid, 0 in the
fluid, with values in between on a smoothed edge (a partly solid node, or a
porous material). After each velocity solve, the velocity is multiplied by
``1 - chi`` (zero in the solid), and the vorticity this removes,
``-curl(chi u)``, is added to the flow at the start of the next step. That
vorticity sits on the obstacle's surface: diffused into the fluid, it is
the boundary layer, and shed downstream, the wake.

This is the penalization of Angot, Bruneau & Fabrie (1999) in the limit of
an infinite permeability coefficient, as vortex methods use it (Coquerelle
& Cottet 2008, Gazzola et al. 2011; Rossinelli et al. 2010 for flow past a
cylinder on GPUs): one correction per step, first order in time, no extra
Poisson solve. vic2d's masks (``-m``, ``-mf``) apply the same correction,
``-curl(chi u)`` restricted to the fluid, but iterate it with up to 100
Poisson solves per step until the velocity in the solid vanishes.

During a step, the velocity diffuses into the solid before the next
correction removes it, so the fluid slips a little along the surface, which
acts as if it stood inside the obstacle by up to ``sqrt(nu dt)`` (as with a
finite permeability): for accurate forces, keep ``sqrt(nu dt)`` below a
cell. Smoothing the edge of
``chi`` over a cell or two avoids a staircase surface.

The force the fluid exerts on the obstacle (per unit density) is the rate
at which the corrections remove momentum, ``sum(chi u) h^2`` per step. One
correction does not leave ``u = 0`` in the solid after the next solve (the
Poisson solve gives back only the part of ``-chi u`` that has a curl), so
part of what a step removes is left over from earlier steps: the removed
momentum divided by the length of one step is wrong after a short step, and
only its sum over many steps, divided by their total time, is a force.
"""

from __future__ import annotations

import numpy as np

from .buoyancy import first_difference


def curl(u: np.ndarray, v: np.ndarray, h: float, boundaries=("periodic", "periodic")):
    """``dv/dx - du/dy`` with central differences (one-sided on walls and open edges)."""
    return (first_difference(v, 0, boundaries[0]) - first_difference(u, 1, boundaries[1])) / h


def check_obstacle(chi, shape: tuple[int, int]) -> None:
    """Raise a ValueError unless ``chi`` is a finite field of ``shape`` in [0, 1]."""
    if tuple(np.shape(chi)) != tuple(shape):
        raise ValueError(f"obstacle has shape {tuple(np.shape(chi))}, grid is {tuple(shape)}")
    a = np.asarray(chi, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("the obstacle has NaNs or infinities")
    if a.min() < 0 or a.max() > 1:
        raise ValueError(
            f"obstacle values must be in [0, 1] (1: solid), got [{a.min():g}, {a.max():g}]"
        )
