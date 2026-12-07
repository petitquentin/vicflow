"""Building blocks for initial fields: shapes, values, and the same pattern at every resolution."""

import numpy as np
import pytest

from vicflow import Grid, Simulation, palettes, scenes

GRIDS = [
    Grid(64, 32),
    Grid(64, 32, "periodic", "wall"),
    Grid(32, 64, "wall", "periodic"),
    Grid.square(32, "wall"),
]


def coarse(fine):
    """The nodes of a fine field that a grid half as fine also has."""
    return fine[..., ::2, ::2]


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_noise_is_the_same_at_every_resolution(grid):
    fine = Grid(2 * grid.nx, 2 * grid.ny, grid.x_boundary, grid.y_boundary)
    # the scale is resolved by both grids: every mode is kept, the nodes agree
    a = scenes.noise(grid, 0.2, seed=3)
    b = scenes.noise(fine, 0.2, seed=3)
    assert a.shape == grid.shape
    assert np.allclose(a, coarse(b), atol=1e-12)


def test_noise_dropped_modes_make_a_low_pass_version():
    # a scale below the coarse grid's cells: the coarse noise is the fine one, smoothed
    a = scenes.noise(Grid.square(32), 0.05, seed=1)
    b = scenes.noise(Grid.square(128), 0.05, seed=1)
    corr = np.corrcoef(a.ravel(), b[::4, ::4].ravel())[0, 1]
    assert 0.6 < corr < 0.99  # about 0.88: the coarse grid keeps ~77 % of the variance


def test_noise_statistics_and_seeds():
    grid = Grid.square(256)
    a = scenes.noise(grid, 0.02, seed=1)
    assert abs(a.mean()) < 1e-12  # no constant mode on a periodic grid
    assert 0.8 < a.std() < 1.2
    assert np.array_equal(a, scenes.noise(grid, 0.02, seed=1))
    assert not np.allclose(a, scenes.noise(grid, 0.02, seed=2))
    assert not np.allclose(scenes.noise(grid, 0.02), scenes.noise(grid, 0.02))
    with pytest.raises(ValueError):
        scenes.noise(grid, 0.0)


def test_noise_scale_sets_the_feature_size():
    grid = Grid.square(256)

    def mean_wavenumber(f):
        p = np.abs(np.fft.fft2(f)) ** 2
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(256, 1 / 256), np.fft.fftfreq(256, 1 / 256)))
        return np.sum(k * p) / np.sum(p)

    fine, smooth = scenes.noise(grid, 0.02, seed=0), scenes.noise(grid, 0.08, seed=0)
    assert 3 < mean_wavenumber(fine) / mean_wavenumber(smooth) < 5


@pytest.mark.parametrize("boundary", ["periodic", "wall"])
def test_turbulence_is_the_same_at_every_resolution(boundary):
    grid = Grid.square(128, boundary)
    w = scenes.turbulence(grid, 6.0, speed=0.3, seed=5)
    fine = scenes.turbulence(Grid.square(256, boundary), 6.0, speed=0.3, seed=5)
    assert np.allclose(w, coarse(fine), atol=1e-12 * np.abs(w).max())


def test_turbulence_rms_speed():
    grid = Grid.square(64)
    mean_square = np.mean(
        [
            np.mean(sim.u**2 + sim.v**2)
            for sim in (
                Simulation(grid, scenes.turbulence(grid, 3.0, 0.3, seed=s), viscosity=1e-3, dt=0.01)
                for s in range(40)
            )
        ]
    )
    assert np.sqrt(mean_square) == pytest.approx(0.3, rel=0.05)  # 0.303 measured


def test_noise_variance():
    grid = Grid.square(64, "wall")
    assert np.mean([scenes.noise(grid, 0.05, seed=s).var() for s in range(40)]) == pytest.approx(
        1.0, rel=0.05
    )


def test_turbulence_peaks_at_its_wavenumber():
    n = 256
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n, 1 / n), np.fft.fftfreq(n, 1 / n)))
    shells = sum(
        np.bincount(
            np.rint(k).astype(int).ravel(),
            (np.abs(np.fft.fft2(scenes.turbulence(Grid.square(n), 10.0, seed=s))) ** 2).ravel(),
        )
        for s in range(8)
    )
    # enstrophy per shell ~ q^5 exp(-2 q^2), q = k / k0: largest at q = sqrt(5/4)
    assert 10 <= np.argmax(shells) <= 12


def test_random_patterns_do_not_depend_on_float_rounding():
    # 506 and 512 cells: h * n rounds differently, and a scale where the mode
    # count is on the edge; the low Fourier modes must be the same
    scale = 3.04 / 177
    a = scenes.noise(Grid.square(506), scale, seed=0)
    b = scenes.noise(Grid.square(512), scale, seed=0)
    fa, fb = np.fft.fft2(a)[:6, :6] / 506**2, np.fft.fft2(b)[:6, :6] / 512**2
    assert np.allclose(fa, fb, atol=1e-9 * np.abs(fb).max())
    # 49 cells, where 49 * (1 / 49) != 1, nested in 98
    c = scenes.noise(Grid.square(49, "wall"), 0.2, seed=1)
    d = scenes.noise(Grid.square(98, "wall"), 0.2, seed=1)
    assert np.allclose(c, coarse(d), atol=1e-12)


def test_seeds():
    grid = Grid.square(16)
    for f in (
        lambda s: scenes.noise(grid, 0.1, s),
        lambda s: scenes.layers(grid, 3, wavy=0.1, seed=s),
    ):
        with pytest.raises(TypeError, match="SeedSequence"):
            f(np.random.default_rng(0))
        assert np.array_equal(f(np.int64(3)), f(3))
    # seeds derived for different uses (rows of modes, layers) never share a stream
    rows = scenes._child(1, scenes._ROWS, 0).generate_state(4)
    layers = scenes._child(1, scenes._LAYERS, 0).generate_state(4)
    assert not np.array_equal(rows, layers)


@pytest.mark.parametrize("axis", [0, 1])
def test_interface(axis):
    grid = Grid(64, 32, "periodic", "wall")
    flat = scenes.interface(grid, 0.2, axis=axis)
    assert flat.shape == (grid.shape[1 - axis],)
    assert np.all(flat == 0.2)
    a = scenes.interface(grid, 0.2, 0.01, axis=axis, seed=4)
    b = scenes.interface(grid, 0.2, 0.02, axis=axis, seed=4)
    assert np.allclose(b - 0.2, 2 * (a - 0.2))  # amplitude scales the perturbation
    fine = Grid(128, 64, "periodic", "wall")
    assert np.allclose(a, scenes.interface(fine, 0.2, 0.01, axis=axis, seed=4)[::2])
    with pytest.raises(ValueError):
        scenes.interface(grid, 0.2, 0.01, modes=(0, 4))


def test_interface_is_made_of_whole_waves_across_the_domain():
    line = scenes.interface(Grid(64, 32), 0.3, 0.01, modes=(2, 5), seed=0)
    spectrum = np.abs(np.fft.rfft(line - 0.3))
    assert np.all(spectrum[2:6] > 1e-6)
    assert np.allclose(np.delete(spectrum, [2, 3, 4, 5]), 0, atol=1e-12)  # periodic


def test_layers():
    grid = Grid(16, 40, "periodic", "wall")
    index = scenes.layers(grid, 4)
    assert index.shape == grid.shape and index.dtype.kind == "i"
    assert set(np.unique(index)) == {0, 1, 2, 3}
    assert np.all(np.diff(index, axis=1) >= 0)  # stacked upwards
    assert np.all(index == index[:1])  # flat
    counts = np.bincount(index[0])
    assert counts.max() - counts.min() <= 1
    custom = scenes.layers(grid, 2, edges=[0.1])
    _, y = grid.coords()
    assert np.array_equal(custom, (y >= 0.1).astype(int))
    wavy = scenes.layers(grid, 4, wavy=0.02, seed=1)
    assert not np.all(wavy == wavy[:1])
    assert np.array_equal(wavy, scenes.layers(grid, 4, wavy=0.02, seed=1))
    vertical = scenes.layers(grid, 4, axis=0)
    assert np.all(np.diff(vertical, axis=0) >= 0)
    with pytest.raises(ValueError):
        scenes.layers(grid, 3, edges=[0.5])
    with pytest.raises(ValueError):
        scenes.layers(grid, 2, axis=2)


def test_bands():
    grid = Grid(16, 30, "periodic", "wall")
    p = palettes.get("dusk")
    color = scenes.bands(grid, p)
    assert color.shape == (3, *grid.shape)
    assert np.allclose(color[:, 0, 0], p.colors[0])
    assert np.allclose(color[:, 0, -1], p.colors[-1])
    sampled = scenes.bands(grid, "dusk", count=3)
    assert np.allclose(sampled[:, 0, grid.shape[1] // 2], p(0.5))
    assert scenes.bands(grid, ["#000", "#fff"], axis=0).shape == (3, *grid.shape)


@pytest.mark.parametrize("axis", [0, 1])
def test_stripes(axis):
    grid = Grid.square(256, "wall")
    color = scenes.stripes(grid, "ember", width=(0.01, 0.03), jitter=0.0, axis=axis, seed=7)
    assert color.shape == (3, *grid.shape)
    assert np.all((color >= 0) & (color <= 1))
    line = color[:, :, 0] if axis == 0 else color[:, 0, :]
    other = color[:, 0, :] if axis == 0 else color[:, :, 0]
    assert np.all(other == other[:, :1])  # constant across the stripes
    # stripe widths, between the first and last stripe (cut by the walls)
    change = np.flatnonzero(np.any(np.diff(line, axis=1) != 0, axis=0))
    widths = np.diff(change) * grid.h
    assert widths.min() >= 0.01 - grid.h and widths.max() <= 0.03 + grid.h
    assert len(change) > 10
    # without jitter, each stripe takes a color of the palette
    curve = palettes.get("ember")(np.linspace(0, 1, 2001))
    distance = np.linalg.norm(line.T[:, :, None] - curve[None], axis=1).min(axis=1)
    assert distance.max() < 2e-3


def test_stripes_are_the_same_at_every_resolution():
    a = scenes.stripes(Grid.square(256, "wall"), "dusk", seed=2)
    b = scenes.stripes(Grid.square(512, "wall"), "dusk", seed=2)
    # stripe edges fall between the same nodes, except where an edge is within
    # rounding of a coarse node
    same = np.all(np.isclose(a, coarse(b)), axis=0)
    assert same.mean() > 0.99


def test_stripes_rejects_bad_widths():
    with pytest.raises(ValueError):
        scenes.stripes(Grid.square(16), "dusk", width=(0.0, 0.1))
    with pytest.raises(ValueError):
        scenes.stripes(Grid.square(16), "dusk", width=(0.2, 0.1))


def test_density_from_luminance():
    grid = Grid(8, 8)
    dark = np.zeros((3, *grid.shape))
    color = dark.copy()
    color[:, :, 4:] = 0.8  # bright on top
    rho = scenes.density_from_luminance(color)
    assert np.all(rho[:, 4:] < 0) and np.all(rho[:, :4] > 0)  # bright is light
    assert np.allclose(rho, np.clip(rho, -1, 1))
    assert np.allclose(scenes.density_from_luminance(color, -4.0), -rho)
    assert np.allclose(scenes.density_from_luminance(dark), 0)
    assert np.allclose(scenes.luminance(np.ones((3, 2, 2))), 1)
    with pytest.raises(ValueError):
        scenes.luminance(np.ones((2, 4, 4)))


def test_vortex():
    grid = Grid.square(64, "wall")
    w = scenes.vortex(grid, (0.5, 0.5), 0.2, 3.0)
    x, y = grid.coords()
    r = np.hypot(x - 0.5, y - 0.5)
    assert np.allclose(w[r <= 0.16], 3.0)
    assert np.all(w[r >= 0.2] == 0)
    assert np.all((w >= 0) & (w <= 3))
    with pytest.raises(ValueError):
        scenes.vortex(grid, (0.5, 0.5), 0.0, 1.0)


def test_vortex_wraps_on_periodic_axes():
    periodic = scenes.vortex(Grid.square(64), (0.0, 0.5), 0.1, 1.0)
    assert periodic[-1, 32] > 0.5  # just left of x = 0, across the boundary
    assert np.allclose(periodic, np.roll(periodic[::-1], 1, axis=0))  # symmetric about x = 0
    walled = scenes.vortex(Grid.square(64, "wall"), (0.0, 0.5), 0.1, 1.0)
    assert walled[-1, 32] == 0


@pytest.mark.parametrize("angle", [0.0, np.pi / 2, 3.0])
def test_dipole_travels_in_its_direction(angle):
    grid = Grid.square(64)
    w = scenes.dipole(grid, (0.5, 0.5), 0.08, 20.0, angle=angle)
    assert abs(w.sum()) < 1e-9 * np.abs(w).sum()  # no net circulation
    sim = Simulation(grid, w, viscosity=1e-4, dt=0.002)
    x, y = grid.coords()

    def centroid(f):
        a = np.abs(f)
        return np.array([np.sum(a * x), np.sum(a * y)]) / a.sum()

    start = centroid(sim.vorticity)
    sim.run(40)
    moved = centroid(sim.vorticity) - start
    assert np.dot(moved, [np.cos(angle), np.sin(angle)]) > 0.9 * np.linalg.norm(moved)
    assert np.linalg.norm(moved) > 0.01


def test_shear_layer_jumps_by_twice_its_speed():
    grid = Grid(64, 256, "periodic", "wall")
    w = scenes.shear_layer(grid, 0.125, speed=0.5, thickness=0.01)
    assert np.all(w <= 0) and np.all(np.isfinite(w))
    # u = -integral of w dy: from -speed below to +speed above
    jump = -np.trapezoid(w[0], dx=grid.h)
    assert jump == pytest.approx(1.0, rel=1e-3)
    wavy = scenes.shear_layer(grid, 0.125, wavy=0.01, seed=0)
    assert not np.allclose(wavy, wavy[:1])
    with pytest.raises(ValueError):
        scenes.shear_layer(grid, 0.1, thickness=0.0)


def test_a_seed_sequence_can_be_reused():
    grid = Grid.square(32, "wall")
    seed = np.random.SeedSequence(5)
    assert np.array_equal(scenes.noise(grid, 0.1, seed), scenes.noise(grid, 0.1, seed))
    assert np.array_equal(
        scenes.layers(grid, 3, wavy=0.02, seed=seed), scenes.layers(grid, 3, wavy=0.02, seed=seed)
    )


def test_fine_noise_on_a_coarse_grid_is_cheap():
    # only the modes the grid can hold are drawn: no gigabytes for a tiny grid
    a = scenes.noise(Grid.square(16), 0.001, seed=0)
    assert a.shape == (16, 16) and 0 < a.std() < 0.2


def test_disk():
    grid = Grid(64, 32, "open", "periodic")
    d = scenes.disk(grid, (0.5, 0.25), 0.1)
    x, y = grid.coords()
    r = np.hypot(x - 0.5, y - 0.25)
    assert d.min() == 0 and d.max() == 1
    assert np.all(d[r < 0.1 - grid.h] == 1) and np.all(d[r > 0.1 + grid.h] == 0)
    sharp = scenes.disk(grid, (0.5, 0.25), 0.1, edge=0)
    np.testing.assert_array_equal(sharp, (r <= 0.1).astype(float))
    # the area, to within a cell
    assert d.sum() * grid.h**2 == pytest.approx(np.pi * 0.01, rel=0.02)
    wrapped = scenes.disk(grid, (0.5, 0.0), 0.1)  # wraps across y = 0 (periodic)
    assert wrapped[32, -1] > 0
    with pytest.raises(ValueError):
        scenes.disk(grid, (0.5, 0.5), 0.0)
