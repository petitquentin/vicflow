import warnings

import numpy as np
import pytest

from vicflow import Grid, Simulation


def taylor_green(n):
    """omega = sin(2 pi x) sin(2 pi y): a steady Euler flow that decays as exp(-8 pi^2 nu t)."""
    grid = Grid.square(n)
    x, y = grid.coords()
    return grid, np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)


@pytest.mark.parametrize("poisson", ["fd2", "spectral"])
@pytest.mark.parametrize("time_order", [1, 2])
def test_taylor_green_decays_at_the_viscous_rate(poisson, time_order):
    grid, mode = taylor_green(64)
    nu = 1e-3
    sim = Simulation(grid, 10 * mode, viscosity=nu, dt=0.01, poisson=poisson, time_order=time_order)
    sim.run(50)

    amplitude = (sim.vorticity * mode).sum() / (mode * mode).sum()
    exact = 10 * np.exp(-8 * np.pi**2 * nu * sim.time)
    assert abs(amplitude - exact) / exact < 2e-4
    # the flow keeps its shape
    assert np.abs(sim.vorticity - amplitude * mode).max() / amplitude < 2e-4


def smooth_random_vorticity(n, k0=4.0, peak=40.0, seed=0):
    """Random vorticity with energy around wavenumber k0, scaled to max |w| = peak."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, 1 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kk = np.hypot(kx, ky)
    phases = np.exp(2j * np.pi * rng.random((n, n)))
    w = np.real(np.fft.ifft2((kk / k0) ** 2 * np.exp(-((kk / k0) ** 2)) * phases))
    w -= w.mean()
    return peak * w / np.abs(w).max()


def test_second_order_in_time_removes_the_energy_drift():
    """Inviscid flow, so the energy should stay constant; steps of about 1.6 cells."""
    grid = Grid.square(128)
    w = smooth_random_vorticity(128)
    drift = {}
    for order in (1, 2):
        sim = Simulation(grid, w, viscosity=0.0, dt=0.01, time_order=order)
        e0 = sim.kinetic_energy()
        sim.run(50)
        drift[order] = sim.kinetic_energy() / e0 - 1
    assert drift[1] > 0.05  # vic2d's scheme gains energy (+9 % here)
    assert abs(drift[2]) < 0.01


def test_invalid_time_order_is_rejected():
    grid, mode = taylor_green(16)
    with pytest.raises(ValueError, match="time_order"):
        Simulation(grid, mode, viscosity=0.0, dt=0.01, time_order=3)


def test_freestream_is_added_to_the_velocity():
    grid, mode = taylor_green(16)
    sim = Simulation(grid, mode, viscosity=0.0, dt=0.01, freestream=(0.5, -0.25))
    assert sim.u.mean() == pytest.approx(0.5)
    assert sim.v.mean() == pytest.approx(-0.25)


def test_float32_state_stays_float32():
    grid, mode = taylor_green(16)
    sim = Simulation(grid, mode, viscosity=1e-3, dt=0.01, dtype=np.float32)
    sim.run(2)
    assert sim.vorticity.dtype == sim.u.dtype == sim.v.dtype == np.float32
    assert sim.step_count == 2
    assert sim.time == pytest.approx(0.02)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        Simulation(Grid(16, 8), np.zeros((8, 16)), viscosity=0.0, dt=0.01)


@pytest.mark.parametrize("vic2d_mean_flow", [False, True])
def test_shifting_the_initial_condition_shifts_the_flow(vic2d_mean_flow):
    """By default the solver is translation invariant on periodic grids; vic2d's mean-flow
    convention is not (it depends on the grid's first row and column)."""
    grid = Grid.square(32)
    w = smooth_random_vorticity(32)

    def run(w0):
        sim = Simulation(grid, w0, viscosity=1e-3, dt=0.01, vic2d_mean_flow=vic2d_mean_flow)
        sim.run(10)
        return sim.vorticity

    diff = np.abs(np.roll(run(w), (5, 11), (0, 1)) - run(np.roll(w, (5, 11), (0, 1)))).max()
    if vic2d_mean_flow:
        assert diff > 1e-6
    else:
        assert diff < 1e-10


def test_long_fixed_steps_warn_once():
    # a uniform freestream of 10 crosses 6.4 cells per step of 0.02 on 32 cells
    grid = Grid.square(32)

    def sim(**kwargs):
        args = dict(viscosity=1e-3, dt=0.02, freestream=(10.0, 0.0), check_finite_every=2)
        return Simulation(grid, np.zeros(grid.shape), **(args | kwargs))

    s = sim()
    with pytest.warns(RuntimeWarning, match=r"6\.4 cells per step.*courant=3") as record:
        s.run(4)
    assert record[0].filename == __file__  # the user's line, not vicflow's
    for go in (
        lambda s: s.step(),
        lambda s: s.run_until(0.04),
        lambda s: list(s.frames(0.04, 0.04)),
    ):
        with pytest.warns(RuntimeWarning) as record:
            go(sim(check_finite_every=1))
        assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.run(4)  # once per simulation
        sim(dt=0.01).run(4)  # 3.2 cells: fine
        sim(courant=3.0).run(4)  # the user chose the steps
        sim(check_finite_every=None).run(4)  # no checks asked for
