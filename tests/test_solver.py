import numpy as np
import pytest

from vicflow import Grid, Simulation


def taylor_green(n):
    """omega = sin(2 pi x) sin(2 pi y): a steady Euler flow that decays as exp(-8 pi^2 nu t)."""
    grid = Grid.square(n)
    x, y = grid.coords()
    return grid, np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)


@pytest.mark.parametrize("poisson", ["fd2", "spectral"])
def test_taylor_green_decays_at_the_viscous_rate(poisson):
    grid, mode = taylor_green(64)
    nu = 1e-3
    sim = Simulation(grid, 10 * mode, viscosity=nu, dt=0.01, poisson=poisson)
    sim.run(50)

    amplitude = (sim.vorticity * mode).sum() / (mode * mode).sum()
    exact = 10 * np.exp(-8 * np.pi**2 * nu * sim.time)
    assert abs(amplitude - exact) / exact < 2e-4
    # the flow keeps its shape
    assert np.abs(sim.vorticity - amplitude * mode).max() / amplitude < 2e-4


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
