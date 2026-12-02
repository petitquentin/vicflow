"""Velocity from vorticity, with FFTs.

Solves  laplacian(psi) = -omega,  then  u = d(psi)/dy,  v = -d(psi)/dx.

Two discretizations are available:

``"fd2"``
    The 5-point Laplacian and 2nd-order central differences, solved exactly
    in Fourier space. This is the discrete system vic2d solves with MUDPACK,
    so results match the legacy code up to MUDPACK's iteration tolerance.
``"spectral"``
    Exact derivatives of the trigonometric interpolant. More accurate for
    smooth fields.

Walls carry ``psi = 0`` (Dirichlet), as in vic2d: no flow through them. On
a wall axis of ``n`` cells, the fields are extended to a periodic axis of
``2 n`` cells, odd about each wall (``f(-x) = -f(x)``); the periodic solve
of the extended problem is then the discrete sine transform (DST-I)
solution of the Dirichlet problem, with ``psi = 0`` on the walls by
symmetry. The vorticity on the wall nodes does not enter the solve.

The velocity returned on wall nodes is whatever the derivatives give
(the slip velocity); the solver then imposes the wall velocity there.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .grid import Grid

Scheme = Literal["fd2", "spectral"]


def extended_shape(grid: Grid) -> tuple[int, int]:
    """Shape of the periodic grid the solve runs on: walled axes doubled."""
    return tuple(
        2 * n if wall else n for n, wall in zip((grid.nx, grid.ny), grid.walls, strict=True)
    )


def odd_extension(f: np.ndarray, axis: int) -> np.ndarray:
    """``n + 1`` nodes ``f[0..n]`` with walls at both ends -> ``2 n`` periodic nodes.

    The wall values are replaced by 0, then the interior is mirrored with a
    minus sign: ``[0, f1 .. f(n-1), 0, -f(n-1) .. -f1]``.
    """
    f = np.moveaxis(f, axis, 0)
    inner = f[1:-1]
    zero = np.zeros_like(f[:1])
    return np.moveaxis(np.concatenate([zero, inner, zero, -inner[::-1]]), 0, axis)


class Poisson:
    def __init__(self, grid: Grid, scheme: Scheme = "fd2") -> None:
        h = grid.h
        ext = extended_shape(grid)
        kx = 2 * np.pi * np.fft.fftfreq(ext[0], d=h)
        ky = 2 * np.pi * np.fft.rfftfreq(ext[1], d=h)
        kx, ky = np.meshgrid(kx, ky, indexing="ij")

        if scheme == "fd2":
            # minus the symbol of the 5-point Laplacian, and of central differences
            neg_lap = (4 / h**2) * (np.sin(kx * h / 2) ** 2 + np.sin(ky * h / 2) ** 2)
            dx = np.sin(kx * h) / h
            dy = np.sin(ky * h) / h
        elif scheme == "spectral":
            neg_lap = kx**2 + ky**2
            dx = kx.copy()
            dy = ky.copy()
            # odd derivatives of the Nyquist mode are not representable
            if ext[0] % 2 == 0:
                dx[ext[0] // 2, :] = 0
            if ext[1] % 2 == 0:
                dy[:, -1] = 0
        else:
            raise ValueError(f"unknown scheme {scheme!r}, expected 'fd2' or 'spectral'")

        # the mean of psi is arbitrary on a periodic domain: drop the zero mode
        # (with walls, the odd extension has no mean anyway)
        inv = np.divide(1.0, neg_lap, out=np.zeros_like(neg_lap), where=neg_lap > 0)
        self.grid = grid
        self.scheme = scheme
        self.extended_shape = ext
        self._psi = inv
        self._u = 1j * dy * inv
        self._v = -1j * dx * inv

    def _extend(self, omega: np.ndarray) -> np.ndarray:
        for axis, wall in enumerate(self.grid.walls):
            if wall:
                omega = odd_extension(omega, axis)
        return omega

    def _solve(self, omega: np.ndarray, symbol: np.ndarray) -> np.ndarray:
        w = np.fft.rfft2(self._extend(omega))
        f = np.fft.irfft2(w * symbol, s=self.extended_shape)
        nx, ny = self.grid.shape
        return f[:nx, :ny].astype(omega.dtype, copy=False)

    def streamfunction(self, omega: np.ndarray) -> np.ndarray:
        return self._solve(omega, self._psi)

    def velocity(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(u, v)``; the mean flow is zero (add a freestream separately)."""
        return self._solve(omega, self._u), self._solve(omega, self._v)
