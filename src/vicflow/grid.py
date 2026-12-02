"""Uniform grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """Doubly periodic grid of ``nx`` by ``ny`` nodes with square cells.

    The longer side of the domain has length 1, as in vic2d: node ``(i, j)``
    sits at ``(i * h, j * h)`` with ``h = 1 / max(nx, ny)``. Node ``nx``
    wraps back onto node 0, so the domain is ``[0, nx * h) x [0, ny * h)``.

    Fields on this grid are arrays of shape ``(nx, ny)`` indexed ``[ix, iy]``
    (x first, y increasing upwards), like the C arrays of vic2d.
    """

    nx: int
    ny: int

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 4:
            raise ValueError(f"grid must have at least 4 nodes per side, got {self.nx}x{self.ny}")

    @classmethod
    def square(cls, n: int) -> Grid:
        return cls(n, n)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nx, self.ny)

    @property
    def h(self) -> float:
        """Cell size."""
        return 1.0 / max(self.nx, self.ny)

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Node coordinates ``x, y`` as two ``(nx, ny)`` arrays."""
        x = np.arange(self.nx) * self.h
        y = np.arange(self.ny) * self.h
        return np.meshgrid(x, y, indexing="ij")
