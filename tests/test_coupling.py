"""Particles acting on the flow: the reaction to their drag."""

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.advect import deposit, interpolate
from vicflow.backends.numpy_backend import NumpyBackend
from vicflow.buoyancy import baroclinic_source
from vicflow.particles import Particles, uniform

BOUNDS = [("periodic", "periodic"), ("wall", "open"), ("open", "wall")]


@pytest.mark.parametrize("bounds", BOUNDS, ids="-".join)
def test_deposit_is_the_transpose_of_interpolation(bounds):
    grid = Grid(20, 14, *bounds)
    rng = np.random.default_rng(0)
    nx, ny = grid.shape
    px = rng.random(300) * (nx + 6) - 3  # inside and beyond every edge
    py = rng.random(300) * (ny + 6) - 3
    values = rng.standard_normal((2, 300))
    field = rng.standard_normal((2, nx, ny))
    lhs = (deposit(values, px, py, grid.shape, bounds) * field).sum()
    # beyond open edges, the adjoint of reading zero (as the vorticity does)
    rhs = (values * interpolate(field, px, py, bounds, zero_outside=2)).sum()
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_deposit_keeps_the_total_inside():
    grid = Grid.square(16)
    out = deposit(np.array([[2.0, 3.0]]), np.array([3.3, 15.7]), np.array([4.1, 0.2]), grid.shape)
    assert out.sum() == pytest.approx(5.0)


def test_torch_deposit_matches_numpy():
    pytest.importorskip("torch")
    from vicflow.backends.torch_backend import TorchBackend

    for bounds in BOUNDS:
        grid = Grid(20, 14, *bounds)
        rng = np.random.default_rng(1)
        px, py = rng.random(200) * 26 - 3, rng.random(200) * 20 - 3
        values = rng.standard_normal((2, 200))
        tb = TorchBackend(grid, "fd2", np.float64, "cpu")
        out = tb.deposit(tb.asarray(values), tb.asarray(px), tb.asarray(py))
        ref = NumpyBackend(grid, "fd2").deposit(values, px, py)
        np.testing.assert_allclose(tb.to_numpy(out), ref, atol=1e-12)


def test_settling_particles_weigh_like_a_density_field():
    """At their terminal velocity, particles hand the fluid their weight: the
    vorticity is dt * the baroclinic source of the density M settling / tau."""
    grid = Grid(48, 48, "wall", "wall")
    rng = np.random.default_rng(2)
    n = 2000
    pos = 0.5 + 0.08 * rng.standard_normal((n, 2))
    tau, settling, mass, dt = 0.01, 0.05, 1e-5, 0.002
    vel = np.tile([0.0, -settling], (n, 1))  # already falling at their terminal speed
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0.0,
        dt=dt,
        particles=Particles(pos, vel, tau=tau, settling=settling, mass=mass),
    )
    start = sim.particles.positions.copy()
    sim.step()
    # still fluid: the particles moved straight down by settling * dt
    np.testing.assert_allclose(
        sim.particles.positions[:, 1], start[:, 1] - settling * dt, atol=1e-15
    )
    mid = 0.5 * (start + sim.particles.positions) / grid.h
    loading = deposit(np.full((1, n), mass), mid[:, 0], mid[:, 1], grid.shape, grid.boundaries)[0]
    rho = loading / grid.h**2 * settling / tau
    expected = dt * baroclinic_source(rho, grid.h, 1.0, (0.0, -1.0), grid.boundaries)
    inner = (slice(1, -1), slice(1, -1))  # the wall nodes are set by the walls
    np.testing.assert_allclose(sim._feedback[inner], expected[inner], rtol=1e-9, atol=1e-12)


def test_the_fluid_takes_the_momentum_the_particle_loses():
    """A heavy particle thrown through still fluid: the impulse of the vorticity
    it leaves, (sum y w, -sum x w) h^2, is the momentum it lost."""
    grid = Grid(64, 64, "open", "open")
    m, v0, tau = 1e-3, 0.5, 0.05
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0.0,
        dt=0.004,
        particles=Particles([[0.4, 0.5]], [[v0, 0.0]], tau=tau, mass=m),
    )
    sim.step()
    x, y = grid.coords()
    w = sim._feedback
    impulse = np.array([(y * w).sum(), -(x * w).sum()]) * grid.h**2
    lost = m * (np.array([v0, 0.0]) - sim.particles.velocity[0])
    np.testing.assert_allclose(impulse, lost, rtol=1e-10, atol=1e-16)


def test_a_sinking_cloud_drags_the_fluid_down():
    grid = Grid.square(64, "wall")
    pos = uniform(grid, 4000, seed=3) * [0.2, 0.2] + [0.4, 0.6]
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-3,
        dt=0.005,
        particles=Particles(pos, tau=0.02, settling=0.05, mass=2e-5),
    )
    sim.run(100)
    _, y = grid.coords()
    below = sim.v[28:36, 30:40]
    assert below.mean() < -0.005  # the fluid under the cloud moves down with it
    beside = sim.v[5:10, 30:40]
    assert beside.mean() > 0  # and comes back up beside it


def test_massless_particles_leave_the_flow_alone():
    grid = Grid.square(32)
    x, y = grid.coords()
    w = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    a = Simulation(grid, w, viscosity=1e-3, dt=0.01)
    b = Simulation(
        grid, w, viscosity=1e-3, dt=0.01, particles=Particles(uniform(grid, 100, seed=1), tau=0.1)
    )
    a.run(5)
    b.run(5)
    np.testing.assert_array_equal(a.vorticity, b.vorticity)
    assert b._feedback is None


def test_a_mass_needs_inertia():
    with pytest.raises(ValueError, match="tau > 0"):
        Particles([[0.5, 0.5]], mass=1.0)


def test_torch_couples_like_numpy():
    pytest.importorskip("torch")
    grid = Grid(40, 32, "periodic", "wall")
    sims = []
    for backend, kw in (("numpy", {}), ("torch", {"device": "cpu", "dtype": np.float64})):
        pos = uniform(grid, 500, seed=4) * [1, 0.3] + [0, 0.4]
        p = Particles(pos, tau=0.02, settling=0.1, mass=1e-5)
        sim = Simulation(
            grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.005, particles=p, backend=backend, **kw
        )
        sim.run(20)
        sims.append(sim)
    np.testing.assert_allclose(sims[1].to_numpy(sims[1].vorticity), sims[0].vorticity, atol=1e-10)
    np.testing.assert_allclose(
        sims[1].to_numpy(sims[1].particles.positions), sims[0].particles.positions, atol=1e-10
    )


def test_gpu_deposit_repeats_exactly():
    """Float atomics would sum in a different order at each run."""
    pytest.importorskip("torch")
    from vicflow.backends.torch_backend import TorchBackend, default_device

    if default_device().type == "cpu":
        pytest.skip("no GPU")
    grid = Grid.square(64)
    tb = TorchBackend(grid, "fd2", np.float32)
    rng = np.random.default_rng(5)
    n = 200_000
    px, py = tb.asarray(rng.random(n) * 4 + 30), tb.asarray(rng.random(n) * 4 + 30)  # crowded
    values = tb.asarray(rng.standard_normal((2, n)))
    a, b = tb.deposit(values, px, py), tb.deposit(values, px, py)
    assert np.array_equal(tb.to_numpy(a), tb.to_numpy(b))
    ref = NumpyBackend(grid, "fd2").deposit(
        tb.to_numpy(values).astype(float),
        tb.to_numpy(px).astype(float),
        tb.to_numpy(py).astype(float),
    )
    np.testing.assert_allclose(tb.to_numpy(a), ref, atol=1e-4 * np.abs(ref).max())
