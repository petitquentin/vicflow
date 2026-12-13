"""Walls: Dirichlet Poisson, wall stencils, mirrored interpolation, wall vorticity."""

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.advect import interpolate, node_index
from vicflow.diffusion import diffuse, second_difference
from vicflow.poisson import Poisson
from vicflow.walls import apply_no_slip, set_wall_vorticity, vic2d_mean

GRIDS = [
    Grid(24, 16, "wall", "wall"),
    Grid(24, 16, "periodic", "wall"),
    Grid(17, 23, "wall", "periodic"),
]


def interior(grid):
    """Slices selecting the non-wall nodes."""
    return tuple(slice(1, -1) if w else slice(None) for w in grid.walls)


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_fd2_solves_the_dirichlet_problem_exactly(grid):
    rng = np.random.default_rng(0)
    psi = np.zeros(grid.shape)
    psi[interior(grid)] = rng.standard_normal(psi[interior(grid)].shape)
    if not any(grid.walls):
        psi -= psi.mean()
    h = grid.h
    # 5-point Laplacian; rolls are right on interior nodes, whose neighbours are all stored
    lap = (
        np.roll(psi, 1, 0)
        + np.roll(psi, -1, 0)
        + np.roll(psi, 1, 1)
        + np.roll(psi, -1, 1)
        - 4 * psi
    ) / h**2
    omega = -lap
    omega[~np.pad(np.ones(psi[interior(grid)].shape, bool), _pad(grid))] = rng.random()  # walls

    solver = Poisson(grid, "fd2")
    np.testing.assert_allclose(solver.streamfunction(omega), psi, atol=1e-9)
    u, v = solver.velocity(omega)
    sl = interior(grid)
    central_y = (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)) / (2 * h)
    central_x = (np.roll(psi, -1, 0) - np.roll(psi, 1, 0)) / (2 * h)
    np.testing.assert_allclose(u[sl], central_y[sl], atol=1e-8)
    np.testing.assert_allclose(v[sl], -central_x[sl], atol=1e-8)


def _pad(grid):
    return [(1, 1) if w else (0, 0) for w in grid.walls]


def test_spectral_is_exact_for_sine_modes_in_a_box():
    grid = Grid(32, 24, "wall", "wall")
    lx, ly = grid.nx * grid.h, grid.ny * grid.h
    x, y = grid.coords()
    a, b = np.pi / lx, 2 * np.pi / ly
    psi = np.sin(a * x) * np.sin(b * y)
    u, v = Poisson(grid, "spectral").velocity((a**2 + b**2) * psi)
    np.testing.assert_allclose(u, b * np.sin(a * x) * np.cos(b * y), atol=1e-10)
    np.testing.assert_allclose(v, -a * np.cos(a * x) * np.sin(b * y), atol=1e-10)


def test_wall_diffusion_stencils():
    f = np.random.default_rng(1).random((7, 6))
    # the vorticity: vic2d's one-sided stencil
    d = second_difference(f, 0, boundary=True, zero_outside=True)
    np.testing.assert_allclose(d[1:-1], f[2:] + f[:-2] - 2 * f[1:-1])
    np.testing.assert_allclose(d[0], -f[2] + 6 * f[1] - 5 * f[0])
    np.testing.assert_allclose(d[-1], -f[-3] + 6 * f[-2] - 5 * f[-1])
    np.testing.assert_allclose(second_difference(f.T, 1, True, zero_outside=True), d.T)
    # the scalars: a mirror image beyond the wall
    d = second_difference(f, 0, boundary=True)
    np.testing.assert_allclose(d[1:-1], f[2:] + f[:-2] - 2 * f[1:-1])
    np.testing.assert_allclose(d[0], 2 * (f[1] - f[0]))
    np.testing.assert_allclose(d[-1], 2 * (f[-2] - f[-1]))
    np.testing.assert_allclose(second_difference(f.T, 1, boundary=True), d.T)


def test_scalar_diffusion_at_walls_keeps_the_range_and_the_total():
    # 1 on the wall and the next node, 0 beyond: vic2d's stencil pushed the wall
    # node above 1 (-0 + 6 - 5 > 0), so a density drifted out of its range
    grid = Grid(16, 12, "wall", "wall")
    f = np.zeros(grid.shape)
    f[:, :2] = 1.0
    g = diffuse(f, 0.1 * grid.h**2, 1.0, grid.h, grid.boundaries)
    assert g.min() >= 0 and g.max() <= 1
    for _ in range(100):
        g = diffuse(g, 0.1 * grid.h**2, 1.0, grid.h, grid.boundaries)
    assert g.min() >= 0 and g.max() <= 1
    # zero flux through the walls: the trapezoidal total is kept
    w = np.ones(grid.shape)
    w[[0, -1], :] *= 0.5
    w[:, [0, -1]] *= 0.5
    assert abs((w * g).sum() - (w * f).sum()) < 1e-12 * (w * f).sum()


def test_node_index_reflects_about_the_walls():
    i = np.arange(-6, 12)
    # 5 nodes (4 cells): ..., 2, 1, | 0 1 2 3 4 | 3 2 1 0 1 ...
    expected = [2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3]
    np.testing.assert_array_equal(node_index(i, 5, boundary=True), expected)
    np.testing.assert_array_equal(node_index(i, 5, boundary=False), i % 5)


def test_interpolation_mirrors_across_walls():
    f = np.random.default_rng(2).random((2, 9, 7))  # 8 x 6 cells
    walls = (True, True)
    px = np.array([0.3, 1.7, 2.5, 7.6])
    py = np.array([0.4, 5.2, 3.3, 1.0])
    inside = interpolate(f, px, py, walls)
    np.testing.assert_allclose(interpolate(f, -px, py, walls), inside, atol=1e-14)
    np.testing.assert_allclose(interpolate(f, px, 12 - py, walls), inside, atol=1e-14)
    # nodes, including wall nodes, are reproduced exactly
    ix, iy = np.meshgrid(np.arange(9.0), np.arange(7.0), indexing="ij")
    np.testing.assert_allclose(interpolate(f, ix, iy, walls), f, atol=1e-14)


def test_wall_vorticity_is_exact_for_parabolic_profiles():
    grid = Grid.square(16, "wall")
    x, y = grid.coords()
    u, v = y * (1 - y), 2 * x * (1 - x)
    w = np.full(grid.shape, np.nan)
    set_wall_vorticity(w, u, v, grid)
    np.testing.assert_allclose(w[0, 1:-1], 2)  # dv/dx at x = 0
    np.testing.assert_allclose(w[-1, 1:-1], -2)
    np.testing.assert_allclose(w[:, 0], -1)  # -du/dy at y = 0, corners included
    np.testing.assert_allclose(w[:, -1], 1)
    assert np.isnan(w[1:-1, 1:-1]).all()  # interior untouched

    apply_no_slip(u, v, grid)
    for f in (u, v):
        assert not f[[0, -1]].any() and not f[:, [0, -1]].any()


def test_freestream_through_a_wall_is_rejected():
    grid = Grid(16, 16, "periodic", "wall")
    w = np.zeros(grid.shape)
    Simulation(grid, w, viscosity=0.0, dt=0.01, freestream=(1.0, 0.0))  # along the walls: fine
    with pytest.raises(ValueError, match="walls"):
        Simulation(grid, w, viscosity=0.0, dt=0.01, freestream=(0.0, 1.0))


def test_step_does_not_modify_the_previous_state():
    grid = Grid.square(16, "wall")
    x, y = grid.coords()
    sim = Simulation(grid, 50 * np.sin(6 * x) * np.cos(5 * y), viscosity=1e-3, dt=0.01)
    frames = []
    for _ in range(3):
        sim.step()
        frames.append((sim.vorticity, sim.vorticity.copy()))
    for kept, snapshot in frames:
        np.testing.assert_array_equal(kept, snapshot)


def vic2d_velocity(psi, periodic, h):
    """vic2d's find_gradient_of_scalar_2nd_2d on its own nodes (duplicate first node on
    periodic axes): central differences, one-sided 2nd order at walls."""
    out = []
    for axis in (1, 0):  # u = dpsi/dy, v = -dpsi/dx
        g = np.moveaxis(psi, axis, 0)
        d = np.empty_like(g)
        d[1:-1] = (g[2:] - g[:-2]) / 2
        if periodic[axis]:
            d[0] = d[-1] = (g[1] - g[-2]) / 2
        else:
            d[0] = (-g[2] + 4 * g[1] - 3 * g[0]) / 2
            d[-1] = (g[-3] - 4 * g[-2] + 3 * g[-1]) / 2
        out.append(np.moveaxis(d, 0, axis) / h)
    return out[0], -out[1]


@pytest.mark.parametrize(
    "grid",
    [Grid(24, 16), Grid(24, 16, "periodic", "wall"), Grid(16, 24, "wall", "periodic")],
    ids=str,
)
def test_vic2d_mean_is_the_mean_over_vic2d_nodes(grid):
    """Independent check of walls.vic2d_mean: build vic2d's nodes and velocity explicitly."""
    w = np.random.default_rng(3).standard_normal(grid.shape)
    poisson = Poisson(grid, "fd2")
    u, v = poisson.velocity(w)
    psi = poisson.streamfunction(w)
    periodic = [not wall for wall in grid.walls]
    if periodic[0]:
        psi = np.vstack([psi, psi[:1]])
    if periodic[1]:
        psi = np.hstack([psi, psi[:, :1]])
    U, V = vic2d_velocity(psi, periodic, grid.h)
    for axis, (c, ref) in enumerate(((u, U), (v, V))):
        if periodic[axis]:
            assert vic2d_mean(c, grid, axis) == pytest.approx(ref.mean(), abs=1e-14)


def test_channel_flow_grows_symmetric_boundary_layers():
    grid = Grid(32, 16, "periodic", "wall")
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.005, freestream=(1.0, 0.0))
    # no vorticity yet: plug flow, zero on the walls; walls count for half in the energy
    assert sim.kinetic_energy() == pytest.approx(0.5 * (grid.ny - 1) / grid.ny)
    sim.run(20)
    w, u = sim.vorticity, sim.u
    assert (w[:, 0] < 0).all() and (w[:, -1] > 0).all()  # du/dy > 0 at the bottom
    np.testing.assert_allclose(w, -w[:, ::-1], atol=1e-10)
    np.testing.assert_allclose(u, u[:, ::-1], atol=1e-10)
    np.testing.assert_allclose(w, np.broadcast_to(w[:1], w.shape), atol=1e-10)  # uniform in x
    assert u[0, 1] < u[0, grid.ny // 2]
