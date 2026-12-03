"""Variable and adaptive time steps (``Simulation(courant=...)``, ``step(dt)``, ``run_until``)."""

import numpy as np
import pytest
from test_solver import smooth_random_vorticity, taylor_green

from vicflow import Grid, Simulation
from vicflow.advect import backtrace_rk4, extrapolate


def test_extrapolation_is_exact_for_a_velocity_linear_in_time():
    # u(t) = 1 + 2 t, known at t = -0.3 (previous step) and t = 0
    prev, now = np.array(1 - 0.6), np.array(1.0)
    mid, end = extrapolate(now, prev, dt=0.1, dt_prev=0.3)
    assert mid == pytest.approx(1 + 2 * 0.05)
    assert end == pytest.approx(1 + 2 * 0.1)


def test_backtrace_with_unequal_steps_is_exact_for_uniform_accelerating_flow():
    """u = a + b t is uniform in space: the departure point is x - (a dt + b dt^2 / 2) / h."""
    n, h, a, b = 16, 1 / 16, 0.5, 3.0
    dt, dt_prev = 0.02, 0.05
    u_prev, u = np.full((n, n), a - b * dt_prev), np.full((n, n), a)
    zero = np.zeros((n, n))
    px, _ = backtrace_rk4(u, zero, dt, h, u_prev, zero, dt_prev=dt_prev)
    x = np.broadcast_to(np.arange(n)[:, None], (n, n))
    np.testing.assert_allclose(px, x - (a * dt + b * dt**2 / 2) / h, atol=1e-12)
    # assuming equal steps extrapolates the wrong acceleration
    px_equal, _ = backtrace_rk4(u, zero, dt, h, u_prev, zero)
    assert np.abs(px_equal - px).max() > 1e-3


def test_unequal_steps_keep_the_second_order_energy_conservation():
    """Inviscid flow, steps alternating between 0.02 and 0.005 (about 3 and 0.8 cells).

    Extrapolating as if the steps were equal makes the energy drift by +8 %.
    """
    sim = Simulation(Grid.square(128), smooth_random_vorticity(128), viscosity=0.0, dt=0.01)
    e0 = sim.kinetic_energy()
    for k in range(40):
        sim.step(0.005 if k % 2 else 0.02)
    assert sim.time == pytest.approx(0.5)
    assert sim.last_dt == 0.005
    assert abs(sim.kinetic_energy() / e0 - 1) < 0.015


def test_fixed_step_by_default():
    grid, mode = taylor_green(32)
    sim = Simulation(grid, 10 * mode, viscosity=1e-3, dt=0.01)
    assert sim.courant is None and sim.last_dt is None
    sim.run(3)
    assert sim.last_dt == 0.01
    assert sim.time == pytest.approx(0.03)


def test_courant_number_bounds_the_step():
    """Taylor-Green decays, so the extrapolated speed is the current one."""
    grid, mode = taylor_green(64)
    sim = Simulation(grid, 10 * mode, viscosity=1e-3, dt=1.0, courant=2.0)
    for _ in range(5):
        vmax = sim.max_speed()
        sim.step()
        assert sim.last_dt == pytest.approx(2.0 * grid.h / vmax, rel=1e-12)


def test_largest_step_is_dt():
    grid, mode = taylor_green(64)
    sim = Simulation(grid, 1e-3 * mode, viscosity=1e-3, dt=0.01, courant=2.0)
    sim.run(3)
    assert sim.last_dt == 0.01


def test_flow_at_rest_takes_the_largest_step():
    grid = Grid(64, 32, y_boundary="wall")
    _, y = grid.coords()
    rho = np.tanh((y - 0.25) / 0.02) * np.ones(grid.shape)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01, density=rho, courant=1.0)
    sim.step()
    assert sim.last_dt == 0.01


def test_accelerating_flow_is_caught_one_step_early():
    """The speed is extrapolated from the last two steps: 2 v_now - v_before."""
    grid = Grid(64, 32, y_boundary="wall")
    x, y = grid.coords()
    rho = np.tanh((y - 0.25 - 0.01 * np.cos(2 * np.pi * x)) / 0.02)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-4, dt=0.05, density=rho, courant=0.5)
    sim.run(5)
    v_before = sim.max_speed()
    sim.step()
    v_now = sim.max_speed()
    assert v_now > v_before  # still accelerating
    planned = min(0.5 * grid.h / (2 * v_now - v_before), 1.4 * sim.last_dt, 0.05)
    sim.step()
    assert sim.last_dt == pytest.approx(planned, rel=1e-12)
    assert sim.last_dt < 0.5 * grid.h / v_now


def test_step_grows_by_at_most_1_4():
    grid, mode = taylor_green(64)
    sim = Simulation(grid, 10 * mode, viscosity=1e-3, dt=1.0, courant=2.0)
    sim.step()
    first = sim.last_dt
    sim.vorticity = 0.01 * sim.vorticity  # a thousand times slower
    sim.step()
    assert sim.last_dt == pytest.approx(1.4 * first, rel=1e-12)


def test_run_until_lands_exactly_without_tiny_steps():
    grid, mode = taylor_green(32)
    sim = Simulation(grid, 10 * mode, viscosity=1e-3, dt=0.01)
    assert sim.run_until(0.0151) == 2  # 1.51 steps: two equal ones
    assert sim.time == 0.0151
    assert sim.last_dt == pytest.approx(0.00755)
    assert sim.run_until(0.0151) == 0
    assert sim.run_until(0.04) == 3  # 2.49 steps: 0.01, then two of 0.00745
    assert sim.time == 0.04
    assert sim.last_dt == pytest.approx(0.00745)


def test_run_until_with_adaptive_steps():
    grid, mode = taylor_green(64)
    sim = Simulation(grid, 10 * mode, viscosity=1e-3, dt=1.0, courant=2.0)
    for frame in range(1, 4):
        sim.run_until(0.05 * frame)
        assert sim.time == 0.05 * frame
    # the shortened steps do not hold back the next one
    planned = 2.0 * grid.h / sim.max_speed()
    sim.step()
    assert sim.last_dt == pytest.approx(planned, rel=1e-12)


@pytest.mark.parametrize("kwargs", [{"dt": 0.0}, {"dt": -1.0}, {"dt": 0.01, "courant": 0.0}])
def test_invalid_steps_are_rejected(kwargs):
    grid, mode = taylor_green(16)
    with pytest.raises(ValueError, match="positive"):
        Simulation(grid, mode, viscosity=0.0, **kwargs)
    sim = Simulation(grid, mode, viscosity=0.0, dt=0.01)
    with pytest.raises(ValueError, match="positive"):
        sim.step(dt=0.0)


def test_a_blown_up_run_stops_the_adaptive_step():
    grid, mode = taylor_green(16)
    sim = Simulation(grid, mode, viscosity=0.0, dt=0.01, courant=1.0)
    w = sim.to_numpy(sim.vorticity)
    w[3, 3] = np.nan
    sim.vorticity = w
    with pytest.raises(FloatingPointError, match="blew up"):
        sim.step()


def adaptive_run(**kwargs):
    grid = Grid(64, 32, y_boundary="wall")
    x, y = grid.coords()
    rho = np.tanh((y - 0.25 - 0.01 * np.cos(2 * np.pi * x)) / 0.02)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=1e-4, dt=0.05, density=rho, courant=1.0, **kwargs
    )
    sim.run_until(1.0)
    return sim


def test_torch_cpu_float64_reproduces_numpy_with_adaptive_steps():
    pytest.importorskip("torch")
    ref = adaptive_run()
    sim = adaptive_run(backend="torch", device="cpu", dtype=np.float64)
    assert sim.step_count == ref.step_count
    assert sim.last_dt == pytest.approx(ref.last_dt, rel=1e-10)
    np.testing.assert_allclose(sim.to_numpy(sim.vorticity), ref.vorticity, rtol=0, atol=1e-9)
    np.testing.assert_allclose(sim.to_numpy(sim.density), ref.density, rtol=0, atol=1e-10)
