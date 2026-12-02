import numpy as np

from vicflow import Grid
from vicflow.diffusion import MAX_DIFFUSION_NUMBER, diffuse


def test_fourier_mode_decays_by_the_discrete_factor():
    grid = Grid.square(32)
    x, y = grid.coords()
    kx, ky = 2 * np.pi * 3, 2 * np.pi * 2
    f = np.cos(kx * x) * np.cos(ky * y)
    nu, dt = 0.05, 0.01

    mult = dt * nu / grid.h**2
    nsub = 1 + int(mult / MAX_DIFFUSION_NUMBER)
    assert nsub > 1  # this case exercises sub-stepping
    m = mult / nsub
    factor = (1 - 4 * m * (np.sin(kx * grid.h / 2) ** 2 + np.sin(ky * grid.h / 2) ** 2)) ** nsub

    out = diffuse(f, nu, dt, grid.h)
    np.testing.assert_allclose(out, factor * f, atol=1e-12)
    # and the discrete factor is close to the exact exp(-nu k^2 dt)
    assert abs(factor - np.exp(-nu * (kx**2 + ky**2) * dt)) < 0.02


def test_zero_viscosity_returns_a_copy():
    f = np.ones((8, 8))
    out = diffuse(f, 0.0, 0.1, 0.125)
    np.testing.assert_array_equal(out, f)
    assert out is not f
