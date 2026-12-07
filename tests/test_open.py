"""Open boundaries: free-space Poisson solve, clamped advection, zero-flux diffusion."""

import numpy as np
import pytest

from vicflow import Grid, Simulation
from vicflow.advect import interpolate, node_index
from vicflow.diffusion import diffuse, second_difference
from vicflow.poisson import (
    EXACT_RADIUS,
    Poisson,
    extended_shape,
    fast_length,
    lattice_green,
    line_green,
)

COMBINATIONS = [
    ("open", "open"),
    ("open", "periodic"),
    ("periodic", "open"),
    ("open", "wall"),
    ("wall", "open"),
]


def test_grid_with_open_axes():
    g = Grid(32, 16, "open", "periodic")
    assert g.shape == (33, 16)
    assert g.open == (True, False) and g.bounded == (True, False) and g.walls == (False, False)
    assert g.boundaries == ("open", "periodic")
    with pytest.raises(ValueError, match="unknown boundary"):
        Grid(8, 8, "free")


def test_fast_length():
    assert [fast_length(n) for n in (1, 7, 9, 17, 2049, 4097)] == [1, 8, 9, 18, 2160, 4320]
    for n in range(1, 300):
        m = fast_length(n)
        assert m >= n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        assert m == 1


def test_lattice_green_solves_the_5_point_laplacian():
    g = lattice_green(70, 60)
    assert g[0, 0] == 0
    np.testing.assert_allclose([g[1, 0], g[1, 1], g[2, 0]], [0.25, 1 / np.pi, 1 - 2 / np.pi])

    def at(m, n):
        return g[abs(m), abs(n)]

    lap = np.array(
        [
            [
                at(m + 1, n) + at(m - 1, n) + at(m, n + 1) + at(m, n - 1) - 4 * at(m, n)
                for n in range(59)
            ]
            for m in range(69)
        ]
    )
    delta = np.zeros_like(lap)
    delta[0, 0] = 1
    # exact (quadrature) inside EXACT_RADIUS, asymptotic beyond: the seam shows too
    np.testing.assert_allclose(lap, delta, atol=5e-11)
    assert EXACT_RADIUS < 59
    np.testing.assert_allclose(g[:50, :50], g[:50, :50].T, atol=1e-15)  # symmetric


def test_line_green_solves_its_equation():
    m = np.arange(-30, 31)
    for mu in (0.0, 1e-4, 0.3, 4.0):
        g = line_green(mu, m)
        res = g[2:] + g[:-2] - (2 + mu) * g[1:-1]
        expected = -(m[1:-1] == 0).astype(float)
        np.testing.assert_allclose(res, expected, atol=1e-10 * max(1, np.abs(g).max()))


def embedded(grid: Grid, margins: tuple[int, int]) -> tuple[Grid, tuple[slice, slice]]:
    """A larger grid with the same boundaries, extended along its open axes."""
    big = Grid(
        grid.nx + (2 * margins[0] if grid.open[0] else 0),
        grid.ny + (2 * margins[1] if grid.open[1] else 0),
        grid.x_boundary,
        grid.y_boundary,
    )
    sub = tuple(
        slice(m, m + n) if o else slice(None)
        for m, n, o in zip(margins, grid.shape, grid.open, strict=True)
    )
    return big, sub


@pytest.mark.parametrize("bounds", COMBINATIONS, ids="-".join)
@pytest.mark.parametrize("size", [(24, 16), (90, 70)])  # the second one goes past EXACT_RADIUS
def test_open_solution_does_not_depend_on_the_window(bounds, size):
    """The same vorticity in a larger open window gives the same psi (up to a
    constant) and the same velocity: there is no boundary condition on the edges."""
    grid = Grid(*size, *bounds)
    big, sub = embedded(grid, (13, 9))
    rng = np.random.default_rng(0)
    w = rng.standard_normal(grid.shape)
    for axis, wall in enumerate(grid.walls):
        if wall:
            w[(slice(None),) * axis + ([0, -1],)] = 0
    wb = np.zeros(big.shape)
    wb[sub] = w
    small, large = Poisson(grid), Poisson(big)
    # h differs between the two grids: compare psi / h^2 and u / h
    d = small.streamfunction(w) / grid.h**2 - large.streamfunction(wb)[sub] / big.h**2
    assert np.ptp(d) < 1e-10
    for a, b in zip(small.velocity(w), large.velocity(wb), strict=True):
        np.testing.assert_allclose(a / grid.h, b[sub] / big.h, atol=1e-11)


@pytest.mark.parametrize("bounds", COMBINATIONS, ids="-".join)
def test_open_solution_satisfies_the_discrete_system(bounds):
    grid = Grid(40, 28, *bounds)
    w = np.random.default_rng(1).standard_normal(grid.shape)
    for axis, wall in enumerate(grid.walls):
        if wall:
            w[(slice(None),) * axis + ([0, -1],)] = 0
    p = Poisson(grid)
    psi = p.streamfunction(w)
    u, v = p.velocity(w)
    h = grid.h
    inner = (slice(1, -1), slice(1, -1))
    lap = (
        psi[2:, 1:-1] + psi[:-2, 1:-1] + psi[1:-1, 2:] + psi[1:-1, :-2] - 4 * psi[1:-1, 1:-1]
    ) / h**2
    np.testing.assert_allclose(lap, -w[inner], atol=1e-9)
    np.testing.assert_allclose(u[inner], (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h), atol=1e-11)
    np.testing.assert_allclose(v[inner], -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h), atol=1e-11)
    for axis, wall in enumerate(grid.walls):
        if wall:  # psi = 0 on walls
            np.testing.assert_allclose(np.take(psi, [0, -1], axis), 0, atol=1e-12)


def test_lamb_oseen_vortex_converges_at_second_order():
    errors = []
    for n in (64, 128):
        g = Grid(n, n, "open", "open")
        x, y = g.coords()
        s, c = 0.08, 0.5
        r2 = (x - c) ** 2 + (y - c) ** 2
        w = np.exp(-r2 / s**2) / (np.pi * s**2)
        u, v = Poisson(g).velocity(w)
        with np.errstate(invalid="ignore", divide="ignore"):
            ut = np.where(r2 > 0, (1 - np.exp(-r2 / s**2)) / (2 * np.pi * r2), 0)
        errors.append(max(np.abs(u + ut * (y - c)).max(), np.abs(v - ut * (x - c)).max()))
    assert errors[0] < 0.01
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.05)


def test_spectral_scheme_rejects_open_axes():
    with pytest.raises(ValueError, match="spectral"):
        Poisson(Grid(16, 16, "open", "periodic"), "spectral")


def test_extended_shape():
    assert extended_shape(Grid(32, 16, "open", "wall")) == (fast_length(65), 32)


def test_node_index_clamps_at_open_ends():
    i = np.arange(-3, 9)
    np.testing.assert_array_equal(node_index(i, 5, "open"), np.clip(i, 0, 4))


def test_interpolation_extends_the_edge_values():
    grid = Grid(12, 8, "open", "open")
    f = np.random.default_rng(2).random((1, *grid.shape))
    py = np.linspace(0, 8, 17)
    out = interpolate(f, np.full_like(py, -2.5), py, grid.boundaries)  # beyond x = 0
    edge = interpolate(f, np.zeros_like(py), py, grid.boundaries)
    np.testing.assert_allclose(out, edge, atol=1e-14)


def test_diffusion_with_open_ends_has_no_flux():
    grid = Grid(20, 12, "open", "open")
    f = np.random.default_rng(3).random(grid.shape)
    assert second_difference(f, 0, "open").sum() == pytest.approx(0, abs=1e-12)
    out = diffuse(f, 0.1, 0.05, grid.h, grid.boundaries)
    assert out.sum() == pytest.approx(f.sum(), rel=1e-12)
    np.testing.assert_allclose(diffuse(np.ones(grid.shape), 0.1, 0.05, grid.h, grid.boundaries), 1)


@pytest.mark.parametrize("y_boundary", ["open", "periodic"])
def test_a_vortex_carried_out_of_an_open_box_leaves_the_freestream(y_boundary):
    grid = Grid(96, 48, "open", y_boundary)
    x, y = grid.coords()
    s = 0.04
    w = np.exp(-((x - 0.5) ** 2 + (y - 0.25) ** 2) / s**2) / (np.pi * s**2)
    sim = Simulation(grid, w, viscosity=1e-5, dt=0.005, freestream=(1.0, 0.0))
    sim.run_until(0.25)
    assert sim.vorticity.sum() * grid.h**2 == pytest.approx(1, rel=1e-2)  # still inside
    sim.run_until(0.8)
    assert np.abs(sim.vorticity).max() < 1e-8 * w.max()  # gone, and nothing came in
    np.testing.assert_allclose(sim.u, 1.0, atol=1e-6)
    np.testing.assert_allclose(sim.v, 0.0, atol=1e-6)


def test_a_dipole_moves_the_same_in_a_shifted_open_window():
    """No boundary condition on the edges: shifting the window by whole cells
    shifts the solution, as long as the vorticity stays away from the edges."""
    s = 0.03

    def dipole(grid, x0, y0):
        x, y = grid.coords()
        return 50 * (
            np.exp(-((x - x0) ** 2 + (y - y0 - s) ** 2) / s**2)
            - np.exp(-((x - x0) ** 2 + (y - y0 + s) ** 2) / s**2)
        )

    a = Grid(64, 64, "open", "open")
    b = Grid(64, 48, "open", "open")  # same h, the window moved and cut
    sa = Simulation(a, dipole(a, 0.3, 0.5), viscosity=1e-4, dt=0.004)
    sb = Simulation(b, dipole(b, 0.3, 0.5 - 10 * a.h), viscosity=1e-4, dt=0.004)
    sa.run(40)
    sb.run(40)
    np.testing.assert_allclose(sb.vorticity, sa.vorticity[:, 10:59], atol=1e-9)
    np.testing.assert_allclose(sb.u, sa.u[:, 10:59], atol=1e-9)


def test_vic2d_mean_flow_rejects_open_axes():
    with pytest.raises(ValueError, match="vic2d_mean_flow"):
        Simulation(
            Grid(8, 8, "open", "periodic"),
            np.zeros((9, 8)),
            viscosity=0,
            dt=0.1,
            vic2d_mean_flow=True,
        )


def test_freestream_across_open_axes_is_allowed():
    sim = Simulation(
        Grid(8, 8, "open", "open"), np.zeros((9, 9)), viscosity=0, dt=0.1, freestream=(0.5, -0.25)
    )
    np.testing.assert_allclose(sim.u, 0.5)
    np.testing.assert_allclose(sim.v, -0.25)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_vorticity_on_an_inflow_edge_is_not_fed_in(backend):
    """Beyond an open edge the vorticity is zero: a vortex sitting on the inflow
    edge is carried in once, not re-injected from its edge value at every step
    (which multiplied the circulation by 7 here)."""
    if backend == "torch":
        pytest.importorskip("torch")
    grid = Grid(64, 32, "open", "open")
    x, y = grid.coords()
    s = 0.04
    w = np.exp(-(x**2 + (y - 0.25) ** 2) / s**2) / (np.pi * s**2)
    sim = Simulation(grid, w, viscosity=1e-4, dt=0.005, freestream=(1.0, 0.0), backend=backend)
    start = float(sim.vorticity.sum()) * grid.h**2
    circulation = []
    for t in (0.1, 0.2, 0.5):
        sim.run_until(t)
        circulation.append(float(sim.vorticity.sum()) * grid.h**2)
    assert max(circulation) < 1.05 * start
    assert circulation[-1] > 0.5 * start  # what was inside is still on its way out


def test_vorticity_diffuses_out_through_open_edges():
    grid = Grid(20, 12, "open", "open")
    f = np.random.default_rng(3).random(grid.shape)
    d = second_difference(f, 0, "open", zero_outside=True)
    np.testing.assert_allclose(d[0], f[1] - 2 * f[0])
    out = diffuse(f, 0.1, 0.05, grid.h, grid.boundaries, zero_outside=True)
    assert out.sum() < f.sum()  # lost through the edges
    np.testing.assert_allclose(
        diffuse(np.zeros(grid.shape), 0.1, 0.05, grid.h, grid.boundaries, True), 0
    )
