import numpy as np

from vicflow import Grid, PeriodicPoisson


def laplacian_5pt(f, h):
    return (
        np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) + np.roll(f, -1, 1) - 4 * f
    ) / h**2


def central_diff(f, axis, h):
    return (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / (2 * h)


def test_fd2_inverts_the_5_point_laplacian_exactly():
    grid = Grid(64, 48)
    rng = np.random.default_rng(0)
    psi = rng.standard_normal(grid.shape)
    psi -= psi.mean()
    omega = -laplacian_5pt(psi, grid.h)

    solver = PeriodicPoisson(grid, "fd2")
    np.testing.assert_allclose(solver.streamfunction(omega), psi, atol=1e-9)
    u, v = solver.velocity(omega)
    np.testing.assert_allclose(u, central_diff(psi, 1, grid.h), atol=1e-8)
    np.testing.assert_allclose(v, -central_diff(psi, 0, grid.h), atol=1e-8)


def sine_mode(n):
    """psi = sin(2 pi x) cos(4 pi y) and the matching vorticity and velocity."""
    x, y = Grid.square(n).coords()
    psi = np.sin(2 * np.pi * x) * np.cos(4 * np.pi * y)
    omega = 20 * np.pi**2 * psi
    u = -4 * np.pi * np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y)
    v = -2 * np.pi * np.cos(2 * np.pi * x) * np.cos(4 * np.pi * y)
    return omega, u, v


def test_spectral_is_exact_for_resolved_modes():
    omega, u_exact, v_exact = sine_mode(32)
    u, v = PeriodicPoisson(Grid.square(32), "spectral").velocity(omega)
    np.testing.assert_allclose(u, u_exact, atol=1e-10)
    np.testing.assert_allclose(v, v_exact, atol=1e-10)


def test_fd2_converges_at_second_order():
    errors = []
    for n in (32, 64):
        omega, u_exact, _ = sine_mode(n)
        u, _ = PeriodicPoisson(Grid.square(n), "fd2").velocity(omega)
        errors.append(np.abs(u - u_exact).max())
    assert 3.5 < errors[0] / errors[1] < 4.5


def test_velocity_keeps_float32():
    omega, _, _ = sine_mode(16)
    u, v = PeriodicPoisson(Grid.square(16)).velocity(omega.astype(np.float32))
    assert u.dtype == v.dtype == np.float32
