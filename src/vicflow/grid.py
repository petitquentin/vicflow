"""Uniform grids."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Literal

import numpy as np

Boundary = Literal["periodic", "wall", "open"]
BOUNDARIES = ("periodic", "wall", "open")


def boundary_kind(b) -> Boundary:
    """A boundary type, given as a name or as a bool (True: walls, False: periodic)."""
    if b is True or b is False:
        return "wall" if b else "periodic"
    if b not in BOUNDARIES:
        raise ValueError(f"unknown boundary {b!r}, expected one of {BOUNDARIES}")
    return b


@dataclass(frozen=True)
class Grid:
    """Grid of ``nx`` by ``ny`` square cells, with a boundary type per axis.

    The longer side of the domain has length 1, as in vic2d: node ``(i, j)``
    sits at ``(i * h, j * h)`` with ``h = 1 / max(nx, ny)``.

    - On a ``"periodic"`` axis there are ``n`` nodes: node ``n`` would wrap
      back onto node 0.
    - On a ``"wall"`` axis there are ``n + 1`` nodes, and the first and last
      ones lie on the walls (no-slip, impermeable).
    - On an ``"open"`` axis there are ``n + 1`` nodes too, and the domain is a
      window on an unbounded plane: the fluid flows freely in and out, and
      there is no vorticity outside (see :class:`~vicflow.Simulation`).

    Fields on this grid are arrays of shape ``shape`` indexed ``[ix, iy]``
    (x first, y increasing upwards), like the C arrays of vic2d. vic2d's
    ``-x 256 -y 256`` (walls by default) is ``Grid(256, 256, "wall", "wall")``,
    257 x 257 nodes; with ``-px -py`` it is ``Grid(256, 256)``, 256 x 256
    nodes (vic2d also stores a duplicate of the first node at the end).
    """

    nx: int
    ny: int
    x_boundary: Boundary = "periodic"
    y_boundary: Boundary = "periodic"

    def __post_init__(self) -> None:
        for name in ("nx", "ny"):
            n = getattr(self, name)
            if isinstance(n, bool):
                raise TypeError(f"{name} must be an integer number of cells, got {n!r}")
            try:
                object.__setattr__(self, name, operator.index(n))  # a NumPy integer: an int
            except TypeError:
                raise TypeError(f"{name} must be an integer number of cells, got {n!r}") from None
        if self.nx < 4 or self.ny < 4:
            raise ValueError(f"grid must have at least 4 cells per side, got {self.nx}x{self.ny}")
        for b in (self.x_boundary, self.y_boundary):
            if b not in BOUNDARIES:
                raise ValueError(f"unknown boundary {b!r}, expected one of {BOUNDARIES}")

    @classmethod
    def square(cls, n: int, boundary: Boundary = "periodic") -> Grid:
        """A grid of ``n`` by ``n`` cells with the same boundary type on both axes."""
        return cls(n, n, boundary, boundary)

    @property
    def walls(self) -> tuple[bool, bool]:
        """Whether the x and y axes are bounded by walls (fixed, no-slip)."""
        return (self.x_boundary == "wall", self.y_boundary == "wall")

    @property
    def open(self) -> tuple[bool, bool]:
        """Whether the x and y axes are open (unbounded)."""
        return (self.x_boundary == "open", self.y_boundary == "open")

    @property
    def bounded(self) -> tuple[bool, bool]:
        """Whether the x and y axes have ends (walls or open): ``n + 1`` nodes."""
        return (self.x_boundary != "periodic", self.y_boundary != "periodic")

    @property
    def boundaries(self) -> tuple[Boundary, Boundary]:
        """The boundary types of the x and y axes."""
        return (self.x_boundary, self.y_boundary)

    @property
    def shape(self) -> tuple[int, int]:
        """Number of nodes along x and y."""
        bx, by = self.bounded
        return (self.nx + bx, self.ny + by)

    @property
    def h(self) -> float:
        """Cell size."""
        return 1.0 / max(self.nx, self.ny)

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Node coordinates ``x, y`` as two arrays of shape ``shape``."""
        x = np.arange(self.shape[0]) * self.h
        y = np.arange(self.shape[1]) * self.h
        return np.meshgrid(x, y, indexing="ij")
