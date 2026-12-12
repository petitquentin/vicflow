"""Sources added during a run, callbacks and frames."""

import math

import numpy as np
import pytest

from vicflow import Grid, Simulation, scenes, sources

BACKENDS = ["numpy", "torch"]


def needs(backend):
    if backend == "torch":
        pytest.importorskip("torch")


def array(sim, a):
    return sim.to_numpy(a).astype(np.float64)


def still(backend="numpy", **kw):
    """A fluid at rest with density and color, nothing diffusing: only the sources act."""
    grid = Grid(16, 8)
    x, y = grid.coords()
    args = {
        "viscosity": 0.0,
        "dt": 0.04,
        "density": np.zeros(grid.shape),
        "density_diffusivity": 0.0,
        "color": np.stack([x, y, 0 * x]),
        "color_diffusivity": 0.0,
        "backend": backend,
    }
    return Simulation(grid, np.zeros(grid.shape), **{**args, **kw})


def tol(sim):
    return 1e-12 if sim.backend == "numpy" else 1e-5


# the ready-made sources


@pytest.mark.parametrize("backend", BACKENDS)
def test_rate_adds_over_its_window_whatever_the_steps(backend):
    needs(backend)
    sim = still(backend, sources=[sources.Rate("density", 2.0, start=0.1, end=0.25)])
    sim.run(10)  # steps of 0.04 straddle both ends of the window
    np.testing.assert_allclose(array(sim, sim.density), 2.0 * 0.15, rtol=tol(sim))
    sim = still(backend, sources=[sources.Rate("color", np.array([1.0, 2.0, 3.0])[:, None, None])])
    start = array(sim, sim.color)
    sim.run_until(0.5)
    np.testing.assert_allclose(
        array(sim, sim.color) - start,
        np.array([0.5, 1.0, 1.5])[:, None, None] + 0 * start,
        atol=tol(sim),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_impulse_is_added_once_in_the_step_holding_its_time(backend):
    needs(backend)
    grid = Grid(16, 8)
    drop = np.zeros((3, *grid.shape))
    drop[0, 4, 4] = 0.5
    sim = still(backend, sources=[sources.Impulse("color", drop, at=0.08)])
    start = array(sim, sim.color)
    sim.run(2)  # [0, 0.04), [0.04, 0.08): not yet
    np.testing.assert_allclose(array(sim, sim.color), start, atol=tol(sim))
    sim.run(1)  # [0.08, 0.12): at the start of this step
    np.testing.assert_allclose(array(sim, sim.color), start + drop, atol=tol(sim))
    sim.run(5)
    np.testing.assert_allclose(array(sim, sim.color), start + drop, atol=tol(sim))
    late = still(backend)
    late.run(3)
    late.sources.append(sources.Impulse("color", drop, at=0.05))  # already past
    late.run(3)
    np.testing.assert_allclose(array(late, late.color), start, atol=tol(sim))


@pytest.mark.parametrize("backend", BACKENDS)
def test_relax_closes_the_gap_exponentially(backend):
    needs(backend)
    grid = Grid(16, 8)
    target = np.ones((3, *grid.shape))
    for dt in (0.04, 0.013):
        sim = still(backend, dt=dt, sources=[sources.Relax("color", target, rate=3.0)])
        gap = 1 - array(sim, sim.color)
        sim.run_until(0.5)
        np.testing.assert_allclose(
            1 - array(sim, sim.color), gap * math.exp(-1.5), atol=10 * tol(sim)
        )
    # where: only in the band where it is 1
    band = np.zeros(grid.shape)
    band[:, :2] = 1
    sim = still(backend, sources=[sources.Relax("color", target, rate=3.0, where=band)])
    start = array(sim, sim.color)
    sim.run_until(0.5)
    c = array(sim, sim.color)
    np.testing.assert_allclose(c[:, :, 2:], start[:, :, 2:], atol=tol(sim))
    np.testing.assert_allclose(1 - c[:, :, :2], (1 - start[:, :, :2]) * math.exp(-1.5), atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_suppress_matches_vic2d(backend):
    needs(backend)
    # uniform vorticity on a periodic grid: no velocity, nothing else changes it
    grid = Grid(16, 16)
    sim = Simulation(
        grid,
        np.full(grid.shape, 3.0),
        viscosity=1e-3,
        dt=0.02,
        backend=backend,
        sources=[sources.Suppress(0.5)],
    )
    w = 3.0
    for _ in range(4):
        sim.step()
        w *= math.exp(-0.5 * 0.02 * w * w)
    np.testing.assert_allclose(array(sim, sim.vorticity), w, rtol=10 * tol(sim))


def test_rate_sustains_a_decaying_flow():
    # Taylor-Green: viscosity makes it decay as exp(-2 k^2 nu t); a source of
    # 2 k^2 nu w0 keeps it steady
    grid = Grid.square(32)
    x, y = grid.coords()
    k = 2 * np.pi
    w0 = np.sin(k * x) * np.sin(k * y)
    nu = 1e-3
    forced = Simulation(
        grid,
        w0,
        viscosity=nu,
        dt=0.01,
        poisson="spectral",
        sources=[sources.Rate("vorticity", 2 * k * k * nu * w0)],
    )
    free = Simulation(grid, w0, viscosity=nu, dt=0.01, poisson="spectral")
    forced.run_until(1.0)
    free.run_until(1.0)
    assert np.abs(free.vorticity - w0).max() > 0.07  # decayed by exp(-0.079)
    assert np.abs(forced.vorticity - w0).max() < 1e-3


def noise_variance(dt):
    grid = Grid.square(64)  # 12288 samples: the variance to about 1.3 %
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0.0,
        dt=dt,
        color=np.zeros((3, *grid.shape)),
        color_diffusivity=0.0,
        sources=[sources.Noise(2.0, field="color", seed=1)],
    )
    start = array(sim, sim.color)
    sim.run_until(0.4)
    return np.var(array(sim, sim.color) - start)


def test_noise_is_white_in_time():
    # uniform in [-1, 1) has variance 1/3: a^2 T / 3 whatever the steps
    expected = 4.0 * 0.4 / 3
    for dt in (0.04, 0.005):
        assert noise_variance(dt) == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("backend", BACKENDS)
def test_noise_depends_on_the_seed_and_step_only(backend, tmp_path):
    needs(backend)
    grid = Grid.square(32)
    x, y = grid.coords()
    w = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    kw = {"viscosity": 1e-3, "dt": 0.01, "backend": backend}

    def run(seed, steps=6):
        sim = Simulation(grid, w, **kw, sources=[sources.Noise(5.0, seed=seed)])
        sim.run(steps)
        return sim

    a, b, c = run(1), run(1), run(2)
    np.testing.assert_array_equal(array(a, a.vorticity), array(b, b.vorticity))
    assert not np.array_equal(array(a, a.vorticity), array(c, c.vorticity))
    # resumed from a file with the source added again: the same noise
    half = run(1, steps=3)
    half.save(tmp_path / "half.npz")
    with pytest.warns(RuntimeWarning, match="Noise"):  # sources are not saved
        assert Simulation.load(tmp_path / "half.npz").sources == []
    resumed = Simulation.load(tmp_path / "half.npz", sources=[sources.Noise(5.0, seed=1)])
    resumed.run(3)
    np.testing.assert_array_equal(array(resumed, resumed.vorticity), array(a, a.vorticity))
    assert sources.Noise(1.0).seed != sources.Noise(1.0).seed  # drawn when not given


# the protocol


@pytest.mark.parametrize("backend", BACKENDS)
def test_sources_cost_no_extra_solve_and_keep_the_history(backend, monkeypatch):
    needs(backend)
    grid = Grid.square(32)
    x, y = grid.coords()
    w = np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y)
    sim = Simulation(
        grid,
        w,
        viscosity=1e-3,
        dt=0.01,
        backend=backend,
        sources=[sources.Rate("vorticity", w), sources.Noise(0.1, seed=0)],
    )
    sim.run(2)
    solves = []
    velocity = sim._backend.velocity
    monkeypatch.setattr(sim._backend, "velocity", lambda o: solves.append(1) or velocity(o))
    sim.run(5)
    assert len(solves) == 5
    assert sim._u_prev is not None  # time_order=2 extrapolates from the previous step


def test_a_vorticity_source_drives_the_flow():
    grid = Grid.square(32)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-3,
        dt=0.01,
        sources=[sources.Impulse("vorticity", scenes.vortex(grid, (0.5, 0.5), 0.05, 10.0), at=0)],
    )
    sim.step()
    assert sim.max_speed() > 0.1  # the velocity of the step's end includes it


def test_every_source_sees_the_state_at_the_start_of_the_step():
    seen = []

    def first(sim, dt):
        seen.append(float(sim.density.max()))
        return {"density": np.ones(sim.grid.shape)}

    def second(sim, dt):
        seen.append(float(sim.density.max()))
        return None

    sim = still(sources=[first, second])
    sim.step()
    assert seen == [0.0, 0.0]
    np.testing.assert_allclose(sim.density, 1.0)
    sim.step()
    assert seen[2:] == [1.0, 1.0]


def test_custom_sources_and_their_errors():
    sim = still()
    start = sim.color.copy()
    sim.sources = [lambda s, dt: {"color": dt * np.ones(s.grid.shape)}]  # broadcast to channels
    sim.run(3)
    np.testing.assert_allclose(sim.color, start + 0.12)
    sim.sources = [lambda s, dt: {"color": None, "density": 0.5}]  # None: no change
    sim.step()
    np.testing.assert_allclose(sim.density, 0.5)

    def fails(source, error, match):
        bad = still(sources=[source])
        with pytest.raises(error, match=match):
            bad.step()

    fails(lambda s, dt: 3.0, TypeError, "expected a dict")
    fails(lambda s, dt: {"pressure": 1.0}, ValueError, "fields are")
    fails(lambda s, dt: {"density": np.ones((3, 3))}, ValueError, "does not fit")
    fails(lambda s, dt: {"color": np.ones((2, 16, 8))}, ValueError, "does not fit")
    grid = Grid(16, 8)
    plain = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0.0,
        dt=0.1,
        sources=[sources.Rate("density", 1.0)],
    )
    with pytest.raises(ValueError, match="lacks"):
        plain.step()
    with pytest.raises(ValueError, match="field must be"):
        sources.Rate("temperature", 1.0)


def test_sources_take_device_arrays_without_copies():
    torch = pytest.importorskip("torch")
    sim = still("torch")
    t = torch.ones(sim.grid.shape, device=sim._backend.device, dtype=sim._backend.dtype)
    assert sim._backend.like(t) is t
    sim.sources = [lambda s, dt: {"density": t}]
    sim.step()
    np.testing.assert_allclose(array(sim, sim.density), 1.0)


# callbacks and frames


def plain(**kw):
    grid = Grid.square(16)
    x, y = grid.coords()
    w = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    return Simulation(grid, w, viscosity=1e-3, dt=0.01, **kw)


def test_callbacks_follow_the_step_count():
    sim = plain()
    calls = []
    sim.run(10, callback=lambda s: calls.append(s.step_count), every=3)
    assert calls == [3, 6, 9]
    sim.run(4, callback=lambda s: calls.append(s.step_count), every=3)
    assert calls[3:] == [12]  # the simulation's count, not this run's
    calls.clear()
    sim.run_until(0.2, callback=lambda s: calls.append(s.step_count), every=4)
    assert calls == [16, 20]  # from step 14: its own count would give 18
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="every"):
            sim.run(1, every=bad)


def test_frames_land_on_multiples_of_the_interval():
    sim = plain()
    times = [(k, sim.time, sim.step_count) for k in sim.frames(0.1, until=0.5)]
    assert [k for k, _, _ in times] == [0, 1, 2, 3, 4, 5]
    assert [t for _, t, _ in times] == [0.1 * k for k in range(6)]
    assert [n for _, _, n in times] == [0, 10, 20, 30, 40, 50]  # no split steps from rounding
    # with an adaptive step, still exactly there
    sim = plain(courant=0.3)
    assert [round(sim.time, 15) for _ in sim.frames(0.07, until=0.21)] == [0, 0.07, 0.14, 0.21]
    # without until: as long as the loop goes
    sim = plain()
    for k in sim.frames(0.05):
        if k == 3:
            break
    assert sim.time == 3 * 0.05
    for bad in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="interval"):
            next(plain().frames(bad))


def test_frames_count_from_time_zero(tmp_path):
    sim = plain()
    sim.run(3)  # t = 0.03, between frames
    assert [k for k in sim.frames(0.02, until=0.1)] == [2, 3, 4, 5]
    sim = plain()
    for k in sim.frames(0.1, until=0.3):
        if k == 2:
            sim.save(tmp_path / "at2.npz")
    resumed = Simulation.load(tmp_path / "at2.npz")
    assert [k for k in resumed.frames(0.1, until=0.4)] == [2, 3, 4]


# reviewed edge cases


def test_impulse_ignores_the_rounding_of_the_time():
    grid = Grid(16, 8)
    drop = np.zeros((3, *grid.shape))
    drop[1, 3, 3] = 1.0
    # 0.1 + 0.1 = 0.20000000000000004: the step from there ends past 0.3, but 0.3
    # belongs to the next step, which starts at 0.30000000000000004
    sim = still(dt=0.1, sources=[sources.Impulse("color", drop, at=0.3)])
    start = sim.color.copy()
    sim.run(3)
    np.testing.assert_array_equal(sim.color, start)
    sim.run(1)
    np.testing.assert_array_equal(sim.color, start + drop)
    # run_until resets the time to its target after a step that rounds past it:
    # an impulse at that target must not fire in both steps
    target = 0.9638385459738009
    sim = still(dt=1.0, sources=[sources.Impulse("density", 1.0, at=target)])
    sim.run_until(0.2906867793032967)
    sim.run_until(target)
    sim.run(2)
    np.testing.assert_allclose(sim.density, 1.0)
    # just before the end of run_until's two shortened steps, followed by full
    # ones: windows of steps of different lengths must still meet exactly
    sim = still(dt=0.01, sources=[sources.Impulse("density", 1.0, at=0.0451 - 9e-12)])
    sim.run_until(0.0451)
    sim.run(2)
    np.testing.assert_allclose(sim.density, 1.0)


@pytest.mark.parametrize("courant", [None, 0.5])
def test_impulse_fires_once_through_frames_and_split_steps(courant):
    grid = Grid(16, 8)
    sim = still(dt=0.03, courant=courant, sources=[sources.Impulse("density", 1.0, at=0.25)])
    for k in sim.frames(0.05, until=0.6):
        assert float(sim.density.max()) == (1.0 if k * 0.05 > 0.25 else 0.0)
    assert sim.grid == grid


def test_a_vorticity_impulse_is_not_extrapolated_through():
    grid = Grid.square(32)
    kick = scenes.vortex(grid, (0.5, 0.5), 0.1, 20.0)
    x, y = grid.coords()

    def run(order, steps):
        sim = Simulation(
            grid,
            0.1 * np.sin(2 * np.pi * x),
            viscosity=1e-4,
            dt=0.01,
            time_order=order,
            color=np.sin(4 * np.pi * y)[None],
            sources=[sources.Impulse("vorticity", kick, at=0)],
        )
        sim.run(steps)
        return sim

    # the kick enters at step 1, which has no history anyway; step 2 must not
    # extrapolate from the velocity before it (1.5 times the vortex's for one
    # step), so it is order 1 too: both orders agree for two steps
    second, first = run(2, 2), run(1, 2)
    assert second._u_prev is not None  # history again from step 2 on
    np.testing.assert_allclose(second.color, first.color, atol=1e-12)
    np.testing.assert_allclose(second.vorticity, first.vorticity, atol=1e-12)
    assert not np.allclose(run(2, 4).color, run(1, 4).color, atol=1e-9)  # then order 2


def test_noise_on_two_fields_with_one_seed_differs():
    sim = still()
    w = sources.Noise(1.0, "vorticity", seed=7)(sim, 0.04)["vorticity"]
    c = sources.Noise(1.0, "color", seed=7)(sim, 0.04)["color"]
    assert np.abs(np.corrcoef(w.ravel(), c[0].ravel())[0, 1]) < 0.3


def test_sources_on_missing_fields_and_bad_windows():
    grid = Grid(16, 8)
    bare = Simulation(grid, np.zeros(grid.shape), viscosity=0.0, dt=0.1)
    for source in (sources.Noise(1.0, "color"), sources.Relax("density", 0.0, rate=1.0)):
        bare.sources = [source]
        with pytest.raises(ValueError, match="lacks"):
            bare.step()
    with pytest.raises(ValueError, match="start"):
        sources.Rate("density", 1.0, start=2.0, end=1.0)
    with pytest.raises(ValueError, match="seed"):
        sources.Noise(1.0, seed=-3)


def test_sources_with_walls_and_an_adaptive_step():
    grid = Grid(16, 8, "wall", "wall")
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=0.0,
        dt=0.05,
        courant=1.0,
        density=np.zeros(grid.shape),
        density_diffusivity=0.0,
        sources=[sources.Rate("density", 2.0, start=0.1, end=0.3)],
    )
    sim.run_until(0.5)
    np.testing.assert_allclose(sim.density, 0.4, rtol=1e-12)


def test_saved_files_record_the_sources(tmp_path):
    import json

    sim = still(sources=[sources.Noise(1.0, seed=4), sources.Suppress(0.1, end=2.0)])
    sim.run(2)
    sim.save(tmp_path / "s.npz")
    with np.load(tmp_path / "s.npz") as npz:
        recorded = json.loads(npz["header"].item())["sources"]
    assert recorded == [repr(s) for s in sim.sources]
    assert "seed=4" in recorded[0] and "end=2.0" in recorded[1]
    loaded = Simulation.load(tmp_path / "s.npz", sources=sim.sources)
    assert loaded.sources == sim.sources
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Simulation.load(tmp_path / "s.npz", sources=[]).sources == []  # on purpose


def test_frames_take_a_callback():
    sim = plain()
    calls = []
    frames = list(
        sim.frames(0.05, until=0.2, callback=lambda s: calls.append(s.step_count), every=7)
    )
    assert frames == [0, 1, 2, 3, 4] and calls == [7, 14]
