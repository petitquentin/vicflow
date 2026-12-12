"""The optional M4' limiter: no new extrema, nothing else changed."""

import numpy as np
import pytest
from test_solver import smooth_random_vorticity

from vicflow import Grid, Simulation
from vicflow.advect import advect, interpolate, node_index

N = 64
H = 1 / N
DT = 0.01
GRIDS = [Grid(40, 32), Grid(40, 32, "wall", "wall"), Grid(40, 32, "periodic", "wall")]


def translate(f0, cells, steps, limit_from):
    """Advect ``f0`` (shape (k, N, N), periodic) by a uniform flow of ``cells`` per step."""
    ones = np.ones((N, N))
    u, v = (c * H / DT * ones for c in cells)
    f = f0.copy()
    for _ in range(steps):
        f = advect(f, u, v, DT, H, limit_from=limit_from)
    return f


def square() -> np.ndarray:
    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return ((abs(x - 32) < 10) & (abs(y - 32) < 10)).astype(float)


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_limited_values_stay_within_their_cell(grid):
    """At random points, inside and outside the domain: a limited field lies within
    the range of the 4 nodes around the point, and is M4' clipped to it; fields
    before ``limit_from`` are plain M4'."""
    rng = np.random.default_rng(0)
    nx, ny = grid.shape
    fields = rng.standard_normal((3, nx, ny))
    px = rng.uniform(-2 * nx, 3 * nx, 500)
    py = rng.uniform(-2 * ny, 3 * ny, 500)
    plain = interpolate(fields, px, py, grid.walls)
    out = interpolate(fields, px, py, grid.walls, limit_from=1)

    np.testing.assert_array_equal(out[0], plain[0])
    for p, (x, y) in enumerate(zip(px, py, strict=True)):
        i, j = int(np.floor(x)), int(np.floor(y))
        xs = [node_index(np.array(i + a), nx, grid.walls[0]) for a in (0, 1)]
        ys = [node_index(np.array(j + b), ny, grid.walls[1]) for b in (0, 1)]
        corners = fields[1:, xs][:, :, ys].reshape(2, 4)
        lo, hi = corners.min(axis=1), corners.max(axis=1)
        np.testing.assert_array_equal(out[1:, p], np.clip(plain[1:, p], lo, hi))
    assert (out[1:] != plain[1:]).any()  # random data: the limiter did clip somewhere


def test_values_at_the_nodes_are_exact():
    rng = np.random.default_rng(1)
    f = rng.standard_normal((1, N, N))
    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    np.testing.assert_array_equal(
        interpolate(f, x + 5.0, y - 3.0, limit_from=0)[0], np.roll(f[0], (-5, 3), (0, 1))
    )


def test_a_sharp_front_keeps_its_range():
    f0 = square()[None]
    plain = translate(f0, (0.37, 0.21), 50, None)
    limited = translate(f0, (0.37, 0.21), 50, 0)
    assert plain.min() < -0.1 and plain.max() > 1.1  # what the limiter is for
    assert limited.min() >= 0 and limited.max() <= 1
    # clipping is not conservative, but stays a small effect
    assert abs(limited.sum() - f0.sum()) < 0.02 * f0.sum()


def test_a_smooth_field_is_barely_changed():
    """A Gaussian of 4 cells: the limiter only clips its peak a little."""
    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    cells, steps = (0.37, 0.21), 50

    def gauss(cx, cy):
        return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 4.0**2))

    exact = gauss(32 + cells[0] * steps, 32 + cells[1] * steps)
    errors = [
        np.abs(translate(gauss(32, 32)[None], cells, steps, lim)[0] - exact).max()
        for lim in (None, 0)
    ]
    assert errors[1] < 1.5 * errors[0]


def rti(grid, limiter, steps=40, **kwargs):
    """A sharp density interface at mid-height, perturbed: a Rayleigh-Taylor start."""
    x, y = grid.coords()
    y0 = 0.5 * grid.shape[1] * grid.h + 0.02 * np.cos(2 * np.pi * x)
    rho = np.where(y > y0, 1.0, -1.0)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-5,
        dt=0.01,
        density=rho,
        density_diffusivity=0.0,
        buoyancy=5.0,
        limiter=limiter,
        **kwargs,
    )
    sim.run(steps)
    return sim


@pytest.mark.parametrize("grid", [Grid(64, 32), Grid(64, 32, "periodic", "wall")], ids=str)
def test_the_density_of_a_sharp_interface_stays_within_its_range(grid):
    plain = rti(grid, "none").density
    assert np.abs(plain).max() > 1.01
    for limiter in ("scalars", "all"):
        assert np.abs(rti(grid, limiter).density).max() <= 1


def test_scalars_leaves_the_vorticity_and_none_changes_nothing():
    grid = Grid.square(32)
    w = smooth_random_vorticity(32)
    runs = {}
    for limiter in (None, "none", "scalars", "all"):
        kwargs = {} if limiter is None else {"limiter": limiter}
        sim = Simulation(grid, w, viscosity=1e-4, dt=0.02, **kwargs)
        sim.run(10)
        runs[limiter] = sim.vorticity
    np.testing.assert_array_equal(runs["none"], runs[None])
    np.testing.assert_array_equal(runs["scalars"], runs[None])  # no density: no scalar
    assert np.abs(runs["all"] - runs[None]).max() > 0


def test_negative_limit_from_is_rejected():
    with pytest.raises(ValueError, match="limit_from"):
        interpolate(np.zeros((2, 8, 8)), np.zeros(3), np.zeros(3), limit_from=-1)


def test_unknown_limiter_is_rejected():
    with pytest.raises(ValueError, match="limiter"):
        Simulation(Grid.square(16), np.zeros((16, 16)), viscosity=0, dt=0.01, limiter="on")
