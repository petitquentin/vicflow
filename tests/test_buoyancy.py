"""Density transport and buoyancy."""

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.buoyancy import baroclinic_source, first_difference
from vicflow.walls import vic2d_mean


def test_first_difference_is_exact_for_quadratics_at_walls():
    x = np.arange(9.0)[:, None] * np.ones(4)
    f = 3 + 2 * x - 0.5 * x**2
    np.testing.assert_allclose(first_difference(f, 0, boundary=True), 2 - x)  # f' with h = 1
    np.testing.assert_allclose(first_difference(f.T, 1, boundary=True), (2 - x).T)


def test_horizontal_layers_create_no_vorticity():
    grid = Grid(32, 16, "periodic", "wall")
    _, y = grid.coords()
    source = baroclinic_source(np.tanh(10 * (y - 0.25)), grid.h, 1.0, (0.0, -1.0), grid.walls)
    assert not source.any()


@pytest.mark.parametrize("gravity", [(0.0, -1.0), (1.0, 0.0), (0.6, -0.8)])
def test_heavy_fluid_falls_along_gravity(gravity):
    grid = Grid.square(64, "wall")
    x, y = grid.coords()
    blob = np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.1**2)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.005, density=blob, gravity=gravity
    )
    sim.run(40)
    rho = sim.density
    center = np.array([(rho * x).sum(), (rho * y).sum()]) / rho.sum()
    shift = center - 0.5
    assert shift @ np.array(gravity) > 0.003  # moved along gravity (by 0.004)
    assert abs(shift @ np.array([-gravity[1], gravity[0]])) < 1e-3  # and only along it


def test_density_is_conserved_and_diffuses():
    grid = Grid.square(64)
    x, y = grid.coords()
    rho = np.where((x - 0.5) ** 2 + (y - 0.3) ** 2 < 0.1**2, 1.0, 0.0)
    sim = Simulation(
        grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.005, density=rho, density_diffusivity=1e-3
    )
    sim.run(20)
    assert sim.density.sum() == pytest.approx(rho.sum(), rel=1e-3)
    assert sim.density.max() < 1  # smoothed


def test_density_shape_is_checked():
    grid = Grid.square(16)
    with pytest.raises(ValueError, match="density"):
        Simulation(grid, np.zeros(grid.shape), viscosity=0, dt=0.01, density=np.zeros((17, 16)))


@pytest.mark.parametrize("grid", [Grid(24, 16), Grid(24, 16, "periodic", "wall")], ids=str)
@pytest.mark.parametrize("vic2d_mean_flow", [True, False])
def test_mean_flow_along_periodic_axes(grid, vic2d_mean_flow):
    """With vic2d_mean_flow the velocity is shifted uniformly so that vic2d's mean (duplicate
    nodes, wall slip) is the freestream; by default the freestream is simply added."""
    w = np.random.default_rng(0).standard_normal(grid.shape)
    sim = Simulation(
        grid, w, viscosity=0, dt=0.01, freestream=(0.5, 0.0), vic2d_mean_flow=vic2d_mean_flow
    )
    raw, _ = sim._backend.velocity(sim.vorticity)  # before the shift and no-slip
    inner = (slice(None), slice(1, -1)) if grid.walls[1] else (slice(None), slice(None))
    shift = (sim.u - raw)[inner]
    assert np.ptp(shift) < 1e-12
    if vic2d_mean_flow:
        assert vic2d_mean(raw, grid, 0) + shift.mean() == pytest.approx(0.5, abs=1e-12)
    else:
        assert shift.mean() == pytest.approx(0.5, abs=1e-12)
