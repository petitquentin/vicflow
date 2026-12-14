"""Color: passive scalars carried by the flow, any number of channels."""

import numpy as np
import pytest
from test_solver import smooth_random_vorticity

from vicflow import Grid, Simulation
from vicflow.diffusion import diffuse

GRIDS = [Grid(40, 32), Grid(40, 32, "wall", "wall"), Grid(40, 32, "periodic", "wall")]


def fields(grid, seed=0):
    n = max(grid.shape)
    nx, ny = grid.shape
    w = smooth_random_vorticity(n, seed=seed)[:nx, :ny]
    rgb = np.stack([smooth_random_vorticity(n, seed=seed + c)[:nx, :ny] for c in (1, 2, 3)])
    return w, 0.5 + rgb / 100  # colors in [0.1, 0.9]


def stripes(grid) -> np.ndarray:
    """Sharp-edged RGB stripes with values 0 and 1."""
    x, y = grid.coords()
    return np.stack([np.sin(2 * np.pi * k * (x + 0.3 * y)) > 0 for k in (2, 3, 5)]).astype(float)


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_color_does_not_act_on_the_flow(grid):
    w, rgb = fields(grid)
    kwargs = {"viscosity": 1e-3, "dt": 0.005, "time_order": 2}
    ref = Simulation(grid, w, **kwargs)
    sim = Simulation(grid, w, color=rgb, color_diffusivity=2e-3, **kwargs)
    ref.run(10)
    sim.run(10)
    np.testing.assert_array_equal(sim.vorticity, ref.vorticity)
    np.testing.assert_array_equal(sim.u, ref.u)


@pytest.mark.parametrize("limiter", ["none", "scalars"])
@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_each_channel_moves_like_a_density_without_buoyancy(grid, limiter):
    """A color channel is transported exactly as a density that does not push."""
    w, rgb = fields(grid)
    kwargs = {"viscosity": 1e-3, "dt": 0.005, "limiter": limiter}
    sim = Simulation(grid, w, color=rgb, color_diffusivity=2e-3, **kwargs)
    sim.run(10)
    for c in range(3):
        ref = Simulation(grid, w, density=rgb[c], density_diffusivity=2e-3, buoyancy=0.0, **kwargs)
        ref.run(10)
        np.testing.assert_allclose(sim.color[c], ref.density, rtol=0, atol=1e-14)


def test_color_alongside_density():
    """Density and color in the same advection pass, each with its own diffusivity."""
    grid = GRIDS[2]
    w, rgb = fields(grid)
    kwargs = {"viscosity": 1e-3, "dt": 0.005, "buoyancy": 5.0}
    rho = rgb[0] - 0.5
    sim = Simulation(grid, w, density=rho, density_diffusivity=1e-4, color=rgb, **kwargs)
    ref = Simulation(grid, w, density=rho, density_diffusivity=1e-4, **kwargs)
    sim.run(10)
    ref.run(10)
    np.testing.assert_array_equal(sim.density, ref.density)
    np.testing.assert_array_equal(sim.vorticity, ref.vorticity)
    assert sim.color_diffusivity == 1e-3  # the viscosity, by default
    assert sim.color.shape == rgb.shape

    # a color channel equal to the density follows it exactly, given the same diffusivity
    same = Simulation(grid, w, density=rho, density_diffusivity=1e-4, color=rho[None], **kwargs)
    other = Simulation(grid, w, density=rho, density_diffusivity=1e-4, color=rho[None], **kwargs)
    same.color_diffusivity = 1e-4
    same.run(10)
    other.run(10)
    np.testing.assert_array_equal(same.color[0], same.density)
    assert np.abs(other.color[0] - other.density).max() > 1e-6


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_a_uniform_color_stays_uniform(grid):
    w, _ = fields(grid)
    rgb = np.ones((3, *grid.shape)) * np.array([0.2, 0.5, 0.9])[:, None, None]
    sim = Simulation(grid, w, color=rgb, viscosity=1e-3, dt=0.005, color_diffusivity=1e-2)
    sim.run(10)
    np.testing.assert_allclose(sim.color, rgb, rtol=0, atol=1e-12)


@pytest.mark.parametrize("channels", [1, 2, 4, 7])
def test_any_number_of_channels(channels):
    grid = GRIDS[0]
    w, _ = fields(grid)
    rng = np.random.default_rng(1)
    dyes = rng.random((channels, *grid.shape))
    sim = Simulation(grid, w, color=dyes, viscosity=1e-3, dt=0.005)
    sim.run(3)
    assert sim.color.shape == dyes.shape
    assert not np.allclose(sim.color, dyes)


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_limiter_keeps_sharp_colors_in_range(grid):
    """M4' overshoots at sharp color edges; with the limiter the colors stay in [0, 1]."""
    w, _ = fields(grid)
    kwargs = {"viscosity": 1e-3, "dt": 0.01, "color": stripes(grid), "color_diffusivity": 0.0}
    plain = Simulation(grid, w, limiter="none", **kwargs)
    limited = Simulation(grid, w, limiter="scalars", **kwargs)
    plain.run(20)
    limited.run(20)
    assert plain.color.min() < -0.02 and plain.color.max() > 1.02
    assert limited.color.min() >= 0 and limited.color.max() <= 1


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_stacked_diffusion_is_channel_by_channel(grid):
    _, rgb = fields(grid)
    out = diffuse(rgb, 0.05, 0.01, grid.h, grid.walls)
    for c in range(3):
        np.testing.assert_array_equal(out[c], diffuse(rgb[c], 0.05, 0.01, grid.h, grid.walls))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_the_initial_color_is_copied(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    grid = GRIDS[0]
    w, rgb = fields(grid)
    keep = rgb.copy()
    sim = Simulation(grid, w, color=rgb, viscosity=1e-3, dt=0.01, backend=backend, device="cpu")
    rgb[:] = 0  # the caller reuses its array: the simulation must not see it
    np.testing.assert_array_equal(
        sim.to_numpy(sim.color), keep.astype(sim.to_numpy(sim.color).dtype)
    )
    sim.run(2)
    assert not rgb.any()


@pytest.mark.parametrize(
    "shape", [(32, 40), (40, 32), (3, 40, 31), (0, 40, 32), (1, 3, 40, 32)], ids=str
)
def test_color_shape_is_checked(shape):
    with pytest.raises(ValueError, match="color has shape"):
        Simulation(Grid(40, 32), np.zeros((40, 32)), color=np.zeros(shape), viscosity=0, dt=0.1)


def test_color_diffusivity_needs_a_color():
    with pytest.raises(ValueError, match="needs a color"):
        Simulation(Grid(8, 8), np.zeros((8, 8)), viscosity=0, dt=0.1, color_diffusivity=1e-3)
