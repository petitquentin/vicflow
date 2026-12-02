"""Velocity from vorticity on periodic grids, with FFTs.

Solves  laplacian(psi) = -omega,  then  u = d(psi)/dy,  v = -d(psi)/dx.

Two discretizations are available:

``"fd2"``
    The 5-point Laplacian and 2nd-order central differences, solved exactly
    in Fourier space. This is the discrete system vic2d solves with MUDPACK,
    so results match the legacy code up to MUDPACK's iteration tolerance.
``"spectral"``
    Exact derivatives of the trigonometric interpolant. More accurate for
    smooth fields.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .grid import Grid

Scheme = Literal["fd2", "spectral"]


class PeriodicPoisson:
    def __init__(self, grid: Grid, scheme: Scheme = "fd2") -> None:
        h = grid.h
        kx = 2 * np.pi * np.fft.fftfreq(grid.nx, d=h)
        ky = 2 * np.pi * np.fft.rfftfreq(grid.ny, d=h)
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
            if grid.nx % 2 == 0:
                dx[grid.nx // 2, :] = 0
            if grid.ny % 2 == 0:
                dy[:, -1] = 0
        else:
            raise ValueError(f"unknown scheme {scheme!r}, expected 'fd2' or 'spectral'")

        # the mean of psi is arbitrary: drop the zero mode
        inv = np.divide(1.0, neg_lap, out=np.zeros_like(neg_lap), where=neg_lap > 0)
        self.grid = grid
        self.scheme = scheme
        self._psi = inv
        self._u = 1j * dy * inv
        self._v = -1j * dx * inv

    def streamfunction(self, omega: np.ndarray) -> np.ndarray:
        w = np.fft.rfft2(omega)
        return np.fft.irfft2(w * self._psi, s=omega.shape).astype(omega.dtype, copy=False)

    def velocity(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(u, v)``; the mean flow is zero (add a freestream separately)."""
        w = np.fft.rfft2(omega)
        u = np.fft.irfft2(w * self._u, s=omega.shape).astype(omega.dtype, copy=False)
        v = np.fft.irfft2(w * self._v, s=omega.shape).astype(omega.dtype, copy=False)
        return u, v
