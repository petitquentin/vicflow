"""The public API: defaults, replacing fields between steps, what is exported."""

import numpy as np
import pytest

import vicflow
from vicflow import Grid, Simulation

BACKENDS = ["numpy", "torch"]


def modes(grid):
    x, y = grid.coords()
    w = np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y)
    w2 = np.cos(4 * np.pi * x) * np.sin(2 * np.pi * y)
    return w, w2


def numpy_of(sim, a):
    return sim.to_numpy(a).astype(np.float64)


def test_defaults_favour_stability_over_matching_vic2d():
    grid = Grid.square(16)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01)
    assert sim.time_order == 2
    assert sim.limiter == "scalars"
    assert sim.gravity == (0.0, -1.0)
    assert not sim.vic2d_mean_flow


def test_the_blow_up_error_is_exported():
    assert "SimulationDiverged" in vicflow.__all__
    assert issubclass(vicflow.SimulationDiverged, FloatingPointError)


def test_poisson_is_not_part_of_the_top_level_api():
    assert "Poisson" not in vicflow.__all__
    assert not hasattr(vicflow, "Poisson")
    from vicflow.poisson import Poisson  # noqa: F401  still importable from its module


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("boundary", ["periodic", "wall"])
def test_assigning_the_vorticity_recomputes_the_velocity(backend, boundary):
    if backend == "torch":
        pytest.importorskip("torch")
    grid = Grid.square(32, boundary)
    w, w2 = modes(grid)
    kw = {"viscosity": 1e-3, "dt": 0.01, "backend": backend}
    sim = Simulation(grid, w, **kw)
    sim.run(3)  # time_order=2: the previous velocity is now held
    sim.vorticity = w2
    fresh = Simulation(grid, w2, **kw)
    assert np.allclose(numpy_of(sim, sim.u), numpy_of(fresh, fresh.u))
    assert np.allclose(numpy_of(sim, sim.v), numpy_of(fresh, fresh.v))
    # the next step must not extrapolate from the replaced flow's velocity
    sim.step()
    fresh.step()
    assert np.allclose(numpy_of(sim, sim.vorticity), numpy_of(fresh, fresh.vorticity))


def test_assigned_fields_are_copied():
    grid = Grid.square(16)
    w, w2 = modes(grid)
    sim = Simulation(grid, w, viscosity=1e-3, dt=0.01)
    sim.vorticity = w2
    w2[:] = 0
    assert np.abs(sim.vorticity).max() > 0.5


def test_assigning_density_and_color():
    grid = Grid(32, 16, "periodic", "wall")
    w = np.zeros(grid.shape)
    rho = np.zeros(grid.shape)
    color = np.zeros((3, *grid.shape))
    sim = Simulation(grid, w, viscosity=1e-3, dt=0.01, density=rho, color=color)
    sim.density = np.ones(grid.shape)
    sim.color = np.full((3, *grid.shape), 0.5)
    assert np.all(sim.density == 1) and np.all(sim.color == 0.5)
    with pytest.raises(ValueError, match="density has shape"):
        sim.density = np.ones((4, 4))
    with pytest.raises(ValueError, match="color has shape"):
        sim.color = np.ones((4, *grid.shape))
    with pytest.raises(ValueError, match="vorticity has shape"):
        sim.vorticity = np.ones((4, 4))


def test_density_and_color_cannot_be_added_after_creation():
    grid = Grid.square(16)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01)
    with pytest.raises(ValueError, match="no density"):
        sim.density = np.zeros(grid.shape)
    with pytest.raises(ValueError, match="no color"):
        sim.color = np.zeros((3, *grid.shape))


def test_velocity_is_read_only():
    grid = Grid.square(16)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01)
    with pytest.raises(AttributeError):
        sim.u = np.zeros(grid.shape)
    with pytest.raises(AttributeError):
        sim.v = np.zeros(grid.shape)
