"""Velocity from vorticity, with FFTs.

Solves  laplacian(psi) = -omega,  then  u = d(psi)/dy,  v = -d(psi)/dx.

Two discretizations are available:

``"fd2"``
    The 5-point Laplacian and 2nd-order central differences, solved exactly
    in Fourier space. This is the discrete system vic2d solves with MUDPACK,
    so results match the legacy code up to MUDPACK's iteration tolerance.
``"spectral"``
    Exact derivatives of the trigonometric interpolant. More accurate for
    smooth fields. Not available with open boundaries.

Walls carry ``psi = 0`` (Dirichlet), as in vic2d: no flow through them. On
a wall axis of ``n`` cells, the fields are extended to a periodic axis of
``2 n`` cells, odd about each wall (``f(-x) = -f(x)``); the periodic solve
of the extended problem is then the discrete sine transform (DST-I)
solution of the Dirichlet problem, with ``psi = 0`` on the walls by
symmetry. The vorticity on the wall nodes does not enter the solve.

Open axes are unbounded: the vorticity is zero outside the domain, and the
solution is the one of the infinite plane (or strip, or half-periodic
plane), with no condition on the domain's edges. ``psi`` is then a
convolution of the vorticity with the Green's function of the 5-point
Laplacian on the infinite lattice (the *lattice Green's function*), which
an FFT of twice the size computes exactly (Hockney & Eastwood's method):
the vorticity is padded with zeros, and the Green's function sampled on
the same padded grid. So the discrete system is exactly the one solved on
periodic and walled axes, ``laplacian_h(psi) = -omega`` at every node, and
the velocity is the central difference of ``psi``, including on the edge
nodes (``psi`` is known beyond them). With one open axis, the other one is
transformed (FFT, or DST with walls) and each of its modes has a Green's
function along the open axis in closed form. With two, the lattice Green's
function is computed by quadrature near the origin and from its asymptotic
expansion further away (Martinsson & Rodin 2002), to about 1e-11.

The velocity returned on wall nodes is whatever the derivatives give
(the slip velocity); the solver then imposes the wall velocity there.
"""

from __future__ import annotations

import functools
from typing import Literal

import numpy as np

from .grid import Grid

Scheme = Literal["fd2", "spectral"]

# below this distance (in nodes, along each axis) the lattice Green's function is
# computed by quadrature, beyond it from its asymptotic expansion; both agree to
# about 1.5e-11 there
EXACT_RADIUS = 48


def fast_length(n: int) -> int:
    """The smallest product of 2, 3 and 5 that is at least ``n`` (a fast FFT size)."""
    best = 2 * n
    p2 = 1
    while p2 < best:
        p3 = p2
        while p3 < best:
            p5 = p3
            while p5 < n:
                p5 *= 5
            best = min(best, p5)
            p3 *= 3
        p2 *= 2
    return best


def extended_shape(grid: Grid) -> tuple[int, int]:
    """Shape of the periodic grid the solve runs on.

    Periodic axes keep their ``n`` nodes, walled axes are doubled (odd
    extension), and open axes are padded with zeros to at least twice their
    ``n + 1`` nodes, so that the circular convolution of the FFT is the
    linear one.
    """
    shape = []
    for n, kind in zip((grid.nx, grid.ny), grid.boundaries, strict=True):
        if kind == "periodic":
            shape.append(n)
        elif kind == "wall":
            shape.append(2 * n)
        else:
            shape.append(fast_length(2 * (n + 1) - 1))
    return tuple(shape)


def odd_extension(f: np.ndarray, axis: int) -> np.ndarray:
    """``n + 1`` nodes ``f[0..n]`` with walls at both ends -> ``2 n`` periodic nodes.

    The wall values are replaced by 0, then the interior is mirrored with a
    minus sign: ``[0, f1 .. f(n-1), 0, -f(n-1) .. -f1]``.
    """
    f = np.moveaxis(f, axis, 0)
    inner = f[1:-1]
    zero = np.zeros_like(f[:1])
    return np.moveaxis(np.concatenate([zero, inner, zero, -inner[::-1]]), 0, axis)


def zero_padding(f: np.ndarray, axis: int, length: int) -> np.ndarray:
    """``f`` followed by zeros along ``axis``, up to ``length``."""
    pad = [(0, 0)] * f.ndim
    pad[axis] = (0, length - f.shape[axis])
    return np.pad(f, pad)


def line_green(mu: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Green's function of ``psi[m+1] + psi[m-1] - (2 + mu) psi[m] = -delta[m]``.

    On the infinite line (``h = 1``), decaying away from 0 when ``mu > 0``:
    ``r^|m| / (1/r - r)`` with ``r + 1/r = 2 + mu``, ``r < 1``. For ``mu = 0``
    (the mean mode of a periodic axis), ``-|m| / 2``, which grows instead.
    ``mu`` and ``m`` broadcast together. This is the Green's function along
    an open axis of one Fourier mode of the other axis, whose 5-point
    Laplacian contributes ``-mu``.
    """
    mu, m = np.broadcast_arrays(np.asarray(mu, dtype=float), np.abs(np.asarray(m)))
    s = np.sqrt(mu * (mu + 4))  # 1/r - r
    r = 1 + mu / 2 - s / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        g = r**m / s
    return np.where(mu > 0, g, -m / 2)


@functools.lru_cache(maxsize=1)
def _lattice_green_exact(size: int) -> np.ndarray:
    """``G(m, n)`` for ``0 <= m, n <= size`` by quadrature, see :func:`lattice_green`."""
    # G(m, n) = 1/pi int_0^pi (1 - r^m cos(n theta)) / (1/r - r) d theta, the
    # inverse Fourier transform along n of the line Green's functions, minus its
    # value at the origin; the integrand is analytic on [0, pi], but r^m falls
    # off over ~1/m near 0: composite Gauss-Legendre on narrow panels
    panels = 256
    x, w = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0, np.pi, panels + 1)
    half = 0.5 * (edges[1] - edges[0])
    theta = ((edges[:-1] + half)[:, None] + half * x).ravel()
    w = np.tile(half * w, panels)
    mu = 4 * np.sin(theta / 2) ** 2
    s = np.sqrt(mu * (mu + 4))
    r = 1 + mu / 2 - s / 2
    k = np.arange(size + 1)
    out = np.empty((size + 1, size + 1))
    for m in k:
        integrand = (1 - r**m * np.cos(k[:, None] * theta)) / s
        out[m] = integrand @ w / np.pi
    return out


def lattice_green(mmax: int, nmax: int) -> np.ndarray:
    """The lattice Green's function ``G(m, n)`` for ``0 <= m <= mmax, 0 <= n <= nmax``.

    ``G`` solves ``G(m+1, n) + G(m-1, n) + G(m, n+1) + G(m, n-1) - 4 G(m, n)
    = delta`` on the infinite 2D lattice, with ``G(0, 0) = 0``; it grows like
    ``log(r) / (2 pi)``. It is even in ``m`` and in ``n``. Computed by
    quadrature for ``m, n <= EXACT_RADIUS`` and from the asymptotic expansion
    of Martinsson & Rodin (2002) beyond, which agree to about 1.5e-11 there.
    """
    # in place, a few full-size temporaries at a time: this is the largest array
    # built for a grid open on both axes
    m2 = np.arange(mmax + 1.0)[:, None] ** 2
    n2 = np.arange(nmax + 1.0)[None, :] ** 2
    r2 = m2 + n2
    r2[0, 0] = 1  # replaced by the exact value below
    out = np.log(r2)
    out *= 0.5
    out += np.euler_gamma + 1.5 * np.log(2)
    out /= 2 * np.pi
    mn = m2 * n2
    term = m2 * m2 + n2 * n2  # m^4 + n^4
    term -= 6 * mn
    r6 = r2**3
    term /= 24 * np.pi * r6
    out -= term
    term = 43 * (m2**4 + n2**4)
    term -= 772 * mn * (m2 * m2 + n2 * n2)
    term += 1570 * mn * mn
    r6 *= r6  # r^12
    term /= 480 * np.pi * r6
    out -= term
    em, en = min(mmax, EXACT_RADIUS), min(nmax, EXACT_RADIUS)
    out[: em + 1, : en + 1] = _lattice_green_exact(EXACT_RADIUS)[: em + 1, : en + 1]
    return out


def _offsets(n_nodes: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """The offsets ``-(N-1) .. N-1`` between ``N`` nodes, and where each one goes in
    the circular convolution kernel of an FFT of ``length >= 2 N - 1``."""
    d = np.concatenate([np.arange(n_nodes), np.arange(-(n_nodes - 1), 0)])
    return d, d % length


class Poisson:
    """The velocity (and the streamfunction) of a vorticity field on ``grid``.

    The Fourier symbols are built once, in float64. ``streamfunction=False``
    skips the streamfunction's, which only :meth:`streamfunction` needs.
    """

    def __init__(self, grid: Grid, scheme: Scheme = "fd2", streamfunction: bool = True) -> None:
        if scheme not in ("fd2", "spectral"):
            raise ValueError(f"unknown scheme {scheme!r}, expected 'fd2' or 'spectral'")
        if scheme == "spectral" and any(grid.open):
            raise ValueError("the 'spectral' Poisson scheme needs periodic or walled axes")
        self.grid = grid
        self.scheme = scheme
        self.extended_shape = extended_shape(grid)
        if not any(grid.open):
            psi, u, v = self._symbols_transformed(grid, scheme)
        elif all(grid.open):
            psi, u, v = self._symbols_open(grid, streamfunction)
        else:
            psi, u, v = self._symbols_one_open(grid, streamfunction)
        self._psi = psi if streamfunction else None
        self._u, self._v = u, v

    def _symbols_transformed(self, grid: Grid, scheme: Scheme):
        """Periodic and walled axes: the symbols of the operators in Fourier space."""
        h = grid.h
        ext = self.extended_shape
        kx = 2 * np.pi * np.fft.fftfreq(ext[0], d=h)
        ky = 2 * np.pi * np.fft.rfftfreq(ext[1], d=h)
        kx, ky = np.meshgrid(kx, ky, indexing="ij")

        if scheme == "fd2":
            # minus the symbol of the 5-point Laplacian, and of central differences
            neg_lap = (4 / h**2) * (np.sin(kx * h / 2) ** 2 + np.sin(ky * h / 2) ** 2)
            dx = np.sin(kx * h) / h
            dy = np.sin(ky * h) / h
        else:
            neg_lap = kx**2 + ky**2
            dx = kx.copy()
            dy = ky.copy()
            # odd derivatives of the Nyquist mode are not representable
            if ext[0] % 2 == 0:
                dx[ext[0] // 2, :] = 0
            if ext[1] % 2 == 0:
                dy[:, -1] = 0

        # the mean of psi is arbitrary on a periodic domain: drop the zero mode
        # (with walls, the odd extension has no mean anyway)
        inv = np.divide(1.0, neg_lap, out=np.zeros_like(neg_lap), where=neg_lap > 0)
        return inv, 1j * dy * inv, -1j * dx * inv

    def _symbols_one_open(self, grid: Grid, streamfunction: bool):
        """One open axis: per Fourier mode of the other axis, a line Green's function."""
        h = grid.h
        ext = self.extended_shape
        a = grid.open.index(True)  # the open axis
        b = 1 - a
        # the other axis' modes, in the order of rfft2: full FFT along x, half along y
        theta = 2 * np.pi * (np.fft.fftfreq(ext[b]) if b == 0 else np.fft.rfftfreq(ext[b]))
        mu = 4 * np.sin(theta / 2)[:, None] ** 2
        d, where = _offsets(grid.shape[a], ext[a])

        def symbol(kernel):
            """The transform of a real kernel (modes, offsets): (x modes, y modes)."""
            k = np.zeros((len(mu), ext[a]))
            k[:, where] = kernel
            if a == 0:
                return np.fft.fft(k, axis=1).T
            return np.fft.rfft(k, axis=1)

        # psi = h^2 line_green * omega along the open axis, mode by mode
        psi = h**2 * line_green(mu, d)
        # along the transformed axis, the derivative multiplies by i sin(theta) / h
        factor = 1j * np.sin(theta) / h
        d_other = symbol(psi) * (factor[None, :] if a == 0 else factor[:, None])
        d_open = symbol(h * 0.5 * (line_green(mu, d + 1) - line_green(mu, d - 1)))
        psi = symbol(psi) if streamfunction else None
        if a == 0:  # x open: u = d/dy (transformed), v = -d/dx (open)
            return psi, d_other, -d_open
        return psi, d_open, -d_other

    def _symbols_open(self, grid: Grid, streamfunction: bool):
        """Both axes open: the lattice Green's function on the padded grid."""
        h = grid.h
        ext = self.extended_shape
        nx, ny = grid.shape
        g = lattice_green(nx, ny)  # one offset beyond the nodes, for the derivatives
        (dx, wx), (dy, wy) = _offsets(nx, ext[0]), _offsets(ny, ext[1])
        dx, dy = dx[:, None], dy[None, :]

        def green(i, j):
            return g[np.abs(i), np.abs(j)]

        def symbol(kernel):
            k = np.zeros(ext)
            k[np.ix_(wx, wy)] = kernel
            return np.fft.rfft2(k)

        # psi = -h^2 G * omega; u = d(psi)/dy, v = -d(psi)/dx (central differences)
        c = -0.5 * h
        u = symbol(c * (green(dx, dy + 1) - green(dx, dy - 1)))
        v = -symbol(c * (green(dx + 1, dy) - green(dx - 1, dy)))
        psi = symbol(-(h**2) * green(dx, dy)) if streamfunction else None
        return psi, u, v

    def _extend(self, omega: np.ndarray) -> np.ndarray:
        for axis, kind in enumerate(self.grid.boundaries):
            if kind == "wall":
                omega = odd_extension(omega, axis)
            elif kind == "open":
                omega = zero_padding(omega, axis, self.extended_shape[axis])
        return omega

    def _solve(self, omega: np.ndarray, symbol: np.ndarray) -> np.ndarray:
        w = np.fft.rfft2(self._extend(omega))
        f = np.fft.irfft2(w * symbol, s=self.extended_shape)
        nx, ny = self.grid.shape
        return f[:nx, :ny].astype(omega.dtype, copy=False)

    def streamfunction(self, omega: np.ndarray) -> np.ndarray:
        if self._psi is None:
            raise ValueError("built with streamfunction=False")
        return self._solve(omega, self._psi)

    def velocity(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(u, v)``; add a freestream separately.

        On periodic axes the mean flow is zero; on open axes the velocity
        vanishes far away (for a vorticity of zero total circulation).
        """
        return self._solve(omega, self._u), self._solve(omega, self._v)
