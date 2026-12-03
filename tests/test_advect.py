import numpy as np

from vicflow import Grid
from vicflow.advect import advect, backtrace_rk4, interpolate, m4p_weights


def test_weights_sum_to_one_and_interpolate_nodes():
    t = np.linspace(0, 1, 101, endpoint=False)
    np.testing.assert_allclose(m4p_weights(t).sum(axis=0), 1.0, atol=1e-14)
    np.testing.assert_allclose(m4p_weights(np.array(0.0)), [0, 1, 0, 0], atol=1e-15)


def test_interpolation_is_third_order():
    rng = np.random.default_rng(1)
    pts = rng.random((2, 500))  # positions in [0, 1)^2
    errors = []
    for n in (32, 64):
        x, y = Grid.square(n).coords()
        f = np.sin(2 * np.pi * x) * np.cos(4 * np.pi * y) + np.cos(2 * np.pi * (x + 2 * y))
        exact = np.sin(2 * np.pi * pts[0]) * np.cos(4 * np.pi * pts[1]) + np.cos(
            2 * np.pi * (pts[0] + 2 * pts[1])
        )
        got = interpolate(f[np.newaxis], pts[0] * n, pts[1] * n)[0]
        errors.append(np.abs(got - exact).max())
    assert errors[0] / errors[1] > 6.5  # 8 for exact 3rd order


def test_interpolation_wraps_around_the_domain():
    f = np.random.default_rng(2).random((1, 16, 16))
    px = np.array([-0.25, 15.75, 3.5])
    py = np.array([7.0, 7.0, -16.5])
    np.testing.assert_allclose(interpolate(f, px, py), interpolate(f, px % 16, py % 16), atol=1e-14)


def test_uniform_flow_shifts_by_whole_cells_exactly():
    grid = Grid.square(32)
    f = np.random.default_rng(3).random((2, *grid.shape))
    dt = 0.01
    u = np.full(grid.shape, 3 * grid.h / dt)  # 3 cells per step to the right
    v = np.full(grid.shape, -2 * grid.h / dt)  # 2 cells per step down
    out = advect(f, u, v, dt, grid.h)
    np.testing.assert_allclose(out, np.roll(f, (3, -2), axis=(1, 2)), atol=1e-12)


def test_backtrace_follows_a_velocity_that_changes_in_time():
    """Shear flow u = (a + b t) sin(2 pi y): the exact departure point is known."""
    grid = Grid.square(32)
    _, y = grid.coords()
    a, b, t, dt = 0.3, 2.0, 0.4, 0.05
    shape = np.sin(2 * np.pi * y)
    zero = np.zeros(grid.shape)
    s = dt / grid.h
    nodes_x, nodes_y = np.meshgrid(np.arange(32.0), np.arange(32.0), indexing="ij")
    exact_x = nodes_x - s * (a + b * (t + dt / 2)) * shape  # integral of u over [t, t + dt]

    # extrapolated velocity: exact for a velocity linear in time
    px, py = backtrace_rk4((a + b * t) * shape, zero, dt, grid.h, (a + b * (t - dt)) * shape, zero)
    np.testing.assert_allclose(px, exact_x, atol=1e-10)
    np.testing.assert_allclose(py, nodes_y, atol=1e-12)

    # frozen velocity (vic2d): misses the change of velocity over the step
    px, _ = backtrace_rk4((a + b * t) * shape, zero, dt, grid.h)
    np.testing.assert_allclose(px - exact_x, s * b * dt / 2 * shape, atol=1e-10)
