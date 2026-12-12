"""Saving and resuming a simulation, and detecting a blow-up."""

import json
from pathlib import Path

import numpy as np
import pytest

import vicflow
from vicflow import Grid, Simulation, SimulationDiverged
from vicflow.solver import FILE_VERSION

BACKENDS = ["numpy", "torch"]
FIELDS = ("vorticity", "density", "color", "u", "v")


def needs(backend):
    if backend == "torch":
        pytest.importorskip("torch")


def channel():
    """A small Rayleigh-Taylor channel with color: every kind of state."""
    grid = Grid(48, 24, "periodic", "wall")
    x, y = grid.coords()
    rho = np.tanh((y - 0.25 - 0.01 * np.cos(4 * np.pi * x)) / 0.02)
    color = np.stack([rho, -rho, np.sin(2 * np.pi * x)])
    kw = {"viscosity": 1e-4, "dt": 0.02, "density": rho, "color": color}
    return grid, np.zeros(grid.shape), kw


def periodic():
    grid = Grid(32, 32)
    x, y = grid.coords()
    return grid, np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y), {"viscosity": 1e-3, "dt": 0.01}


def obstacle_in_open_box():
    """A flow past an obstacle, out of an open box: the state of format 2."""
    grid = Grid(40, 24, "open", "open")
    x, y = grid.coords()
    chi = np.clip(0.5 - (np.hypot(x - 0.3, y - 0.3) - 0.08) / (2 * grid.h), 0, 1)
    rho = np.tanh((y - 0.3) / 0.05)
    kw = {"viscosity": 1e-3, "dt": 0.01, "freestream": (1.0, 0.0), "obstacle": chi}
    return grid, np.zeros(grid.shape), {**kw, "density": rho, "color": np.stack([x, y])}


def particles_in_a_channel():
    """Tracers and heavy colored particles, some bouncing off the walls."""
    from vicflow.particles import Particles, uniform

    grid, w, kw = channel()
    rng = np.random.default_rng(4)
    parts = Particles(
        uniform(grid, 200, seed=5),
        tau=rng.random(200) * 0.1,
        settling=0.05,
        color=rng.random((200, 3)),
    )
    return grid, w, {**kw, "particles": parts}


def massive_particles():
    """Heavy settling particles that drag the fluid (the feedback is state)."""
    from vicflow.particles import Particles, uniform

    grid, w, kw = channel()
    parts = Particles(uniform(grid, 300, seed=6), tau=0.05, settling=0.1, mass=1e-4, speed=1.5)
    return grid, w, {**kw, "particles": parts}


def state(sim):
    return {n: sim.to_numpy(getattr(sim, n)) for n in FIELDS if getattr(sim, n) is not None}


def assert_same_run(a, b):
    sa, sb = state(a), state(b)
    assert sa.keys() == sb.keys()
    for name in sa:
        np.testing.assert_array_equal(sa[name], sb[name], err_msg=name)
    assert (a.time, a.step_count, a.last_dt) == (b.time, b.step_count, b.last_dt)
    if a.obstacle is not None:
        assert a.obstacle_impulse() == b.obstacle_impulse()
    assert (a.particles is None) == (b.particles is None)
    if a.particles is not None:
        for name in (
            "positions",
            "velocity",
            "tau",
            "settling",
            "speed",
            "mass",
            "color",
            "marked",
        ):
            pa, pb = getattr(a.particles, name), getattr(b.particles, name)
            assert (pa is None) == (pb is None), name
            if pa is not None:
                np.testing.assert_array_equal(a.to_numpy(pa), b.to_numpy(pb), err_msg=name)
    assert (a._feedback is None) == (b._feedback is None)
    if a._feedback is not None:
        np.testing.assert_array_equal(a.to_numpy(a._feedback), b.to_numpy(b._feedback))


def calm(sim):
    """Slow the flow down 10x: the adaptive step then grows at its 1.4x limit."""
    sim.vorticity = 0.1 * sim.to_numpy(sim.vorticity)


SETUPS = {
    # fixed step, frozen velocity: only the fields matter
    "periodic, order 1": (periodic, {"time_order": 1}, None),
    "channel, fixed dt": (channel, {}, None),
    "channel, freestream, vic2d mean flow": (
        channel,
        {"freestream": (0.2, 0.0), "vic2d_mean_flow": True, "limiter": "all"},
        None,
    ),
    # previous velocity (order 2), a shortened step, and an adaptive step
    # bound by the speed while the flow accelerates (the speed's history)
    "channel, courant": (channel, {"dt": 0.2, "courant": 0.5}, None),
    # ... or growing at its limit after a slowdown (the last planned step)
    "channel, courant, slowed": (channel, {"dt": 0.2, "courant": 0.5}, calm),
    "obstacle, open box, courant": (obstacle_in_open_box, {"dt": 0.05, "courant": 1.0}, None),
    "particles, channel, courant": (particles_in_a_channel, {"dt": 0.2, "courant": 0.5}, None),
    "massive particles": (massive_particles, {}, None),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("setup", SETUPS)
def test_resuming_continues_bit_for_bit(tmp_path, backend, setup):
    needs(backend)
    make, extra, after = SETUPS[setup]
    grid, w, kw = make()
    kw = {**kw, **extra, "backend": backend}
    straight, saved = Simulation(grid, w, **kw), Simulation(grid, w, **kw)
    for sim in (straight, saved):
        sim.run(12)
        sim.run_until(sim.time + 0.013)  # ends on a short step: a stale reference
        if after:
            after(sim)
    saved.save(tmp_path / "run.npz")
    resumed = Simulation.load(tmp_path / "run.npz")
    assert resumed.backend == backend
    assert resumed._backend.dtype == straight._backend.dtype
    assert_same_run(resumed, saved)
    straight.run(15)
    resumed.run(15)
    assert_same_run(resumed, straight)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_obstacle_impulse_resumes_bit_for_bit(tmp_path, backend):
    """Saved between two folds of the impulse onto its float64 total: the
    partial sum on the device is restored too."""
    needs(backend)
    grid, w, kw = obstacle_in_open_box()
    straight, saved = (Simulation(grid, w, **kw, backend=backend) for _ in range(2))
    for sim in (straight, saved):
        sim.run(70)  # one fold at 64, 6 steps in the partial sum
    saved.save(tmp_path / "run.npz")
    resumed = Simulation.load(tmp_path / "run.npz")
    assert_same_run(resumed, saved)
    straight.run(70)
    resumed.run(70)
    assert_same_run(resumed, straight)


@pytest.mark.parametrize("backend", BACKENDS)
def test_resuming_before_the_first_step(tmp_path, backend):
    needs(backend)
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw, courant=1.0, backend=backend)
    sim.save(tmp_path / "start.npz")
    resumed = Simulation.load(tmp_path / "start.npz")
    sim.run(10)
    resumed.run(10)
    assert_same_run(resumed, sim)


def test_parameters_round_trip(tmp_path):
    grid = Grid(32, 16, "periodic", "wall")
    x, y = grid.coords()
    rho = np.tanh((y - 0.25) / 0.05)
    params = {
        "viscosity": 2e-4,
        "dt": 0.015,
        "density_diffusivity": 3e-5,
        "color_diffusivity": 4e-6,
        "buoyancy": 0.7,
        "gravity": (0.1, 1.0),
        "freestream": (0.3, 0.0),
        "poisson": "spectral",
        "time_order": 1,
        "vic2d_mean_flow": True,
        "limiter": "all",
        "courant": 1.5,
        "check_finite_every": None,
    }
    sim = Simulation(grid, np.zeros(grid.shape), density=rho, color=rho[None], **params)
    sim.run(3)
    sim.save(tmp_path / "p.npz")
    loaded = Simulation.load(tmp_path / "p.npz")
    assert loaded.grid == grid
    for name, value in params.items():
        assert getattr(loaded, name) == value, name
    assert loaded.color.shape == (1, *grid.shape)
    # without density or color, their parameters are not stored and load fine
    grid, w, kw = periodic()
    Simulation(grid, w, **kw).save(tmp_path / "w.npz")
    loaded = Simulation.load(tmp_path / "w.npz")
    assert loaded.density is None and loaded.color is None


def test_loading_on_another_backend_or_dtype(tmp_path):
    pytest.importorskip("torch")
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw, backend="torch")
    sim.run(5)
    sim.save(tmp_path / "t.npz")
    # another backend: its default dtype
    on_numpy = Simulation.load(tmp_path / "t.npz", backend="numpy")
    assert on_numpy._backend.dtype == np.float64
    saved = state(sim)
    for name in ("vorticity", "density", "color"):
        # float32 values are exact in float64
        np.testing.assert_array_equal(getattr(on_numpy, name), saved[name], err_msg=name)
    # the velocity is recomputed in float64 from the float32 vorticity: float32 rounding
    np.testing.assert_allclose(on_numpy.u, saved["u"], atol=1e-5)
    sim.run(5)
    on_numpy.run(5)
    np.testing.assert_allclose(on_numpy.vorticity, state(sim)["vorticity"], atol=1e-4)
    # an explicit dtype wins
    assert Simulation.load(
        tmp_path / "t.npz", backend="numpy", dtype=np.float32
    )._backend.dtype == (np.float32)


def test_the_file_is_a_plain_npz_with_a_json_header(tmp_path):
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw)
    sim.run(3)
    sim.save(tmp_path / "f.npz")
    with np.load(tmp_path / "f.npz", allow_pickle=False) as npz:
        assert sorted(npz.files) == sorted(
            ["header", "vorticity", "density", "color", "u_prev", "v_prev"]
        )
        header = json.loads(npz["header"].item())
        np.testing.assert_array_equal(npz["density"], sim.density)
    assert header["format"] == "vicflow.Simulation"
    assert header["format_version"] == 1  # nothing format 1 lacks: older versions read it
    assert header["vicflow_version"] == vicflow.__version__
    assert header["state"]["step_count"] == 3
    saved_from = header["saved_from"]
    assert {k: saved_from[k] for k in ("backend", "device", "dtype", "fused_kernel")} == {
        "backend": "numpy",
        "device": "cpu",
        "dtype": "float64",
        "fused_kernel": None,
    }
    assert saved_from["numpy"] == np.__version__


@pytest.mark.parametrize("what", ["obstacle", "open"])
def test_obstacles_and_open_boundaries_need_format_2(tmp_path, what):
    """Format 1 readers would drop the obstacle silently, or fail on the grid."""
    assert FILE_VERSION == 2
    grid = Grid(16, 16, "open" if what == "open" else "periodic", "periodic")
    extra = {"obstacle": np.zeros(grid.shape)} if what == "obstacle" else {}
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01, **extra)
    sim.save(tmp_path / "f.npz")
    with np.load(tmp_path / "f.npz", allow_pickle=False) as npz:
        assert json.loads(npz["header"].item())["format_version"] == 2
        assert ("obstacle" in npz.files) == (what == "obstacle")
    resumed = Simulation.load(tmp_path / "f.npz")
    assert resumed.grid == grid
    if what == "obstacle":
        np.testing.assert_array_equal(resumed.obstacle, sim.obstacle)


def test_save_writes_exactly_the_given_path(tmp_path):
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw)
    sim.save(tmp_path / "checkpoint")  # np.savez would have added ".npz"
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint"]
    Simulation.load(tmp_path / "checkpoint")


def test_an_interrupted_save_keeps_the_previous_file(tmp_path, monkeypatch):
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw)
    sim.save(tmp_path / "run.npz")
    before = (tmp_path / "run.npz").read_bytes()
    sim.run(2)

    def fail(a):
        raise OSError("disk full")

    monkeypatch.setattr(sim._backend, "to_numpy", fail)
    with pytest.raises(OSError, match="disk full"):
        sim.save(tmp_path / "run.npz")
    assert (tmp_path / "run.npz").read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["run.npz"]  # no temporary file left


def test_a_blown_up_state_is_not_saved(tmp_path):
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw)
    sim.save(tmp_path / "run.npz")
    before = (tmp_path / "run.npz").read_bytes()
    poisoned(sim, np.nan, index=(3, 4))
    with pytest.raises(SimulationDiverged):
        sim.save(tmp_path / "run.npz")
    assert (tmp_path / "run.npz").read_bytes() == before


def test_files_that_are_not_simulations_are_rejected(tmp_path):
    (tmp_path / "text.npz").write_text("hello")
    with pytest.raises(ValueError, match="not a readable"):
        Simulation.load(tmp_path / "text.npz")
    with pytest.raises(FileNotFoundError):
        Simulation.load(tmp_path / "missing.npz")
    np.savez(tmp_path / "plain.npz", vorticity=np.zeros((8, 8)))
    with pytest.raises(ValueError, match="no header"):
        Simulation.load(tmp_path / "plain.npz")

    grid, w, kw = periodic()
    Simulation(grid, w, **kw).save(tmp_path / "ok.npz")

    def rewrite(name, change):
        with np.load(tmp_path / "ok.npz") as npz:
            arrays = dict(npz)
        header = json.loads(arrays["header"].item())
        change(header)
        arrays["header"] = np.array(json.dumps(header))
        np.savez(tmp_path / name, **arrays)
        return tmp_path / name

    other = rewrite("other.npz", lambda h: h.update(format="something.else"))
    with pytest.raises(ValueError, match="not a vicflow simulation"):
        Simulation.load(other)
    newer = rewrite("newer.npz", lambda h: h.update(format_version=FILE_VERSION + 1))
    with pytest.raises(ValueError, match="upgrade vicflow"):
        Simulation.load(newer)
    for bad in (True, 0, "1"):
        with pytest.raises(ValueError, match="format version"):
            Simulation.load(rewrite("bad.npz", lambda h, v=bad: h.update(format_version=v)))
    with pytest.raises(ValueError, match="no 'state'"):
        Simulation.load(rewrite("nostate.npz", lambda h: h.pop("state")))
    # parameters go through the format 1 table, not straight to Simulation()
    with pytest.raises(ValueError, match="unknown: \\['brightness'\\]"):
        Simulation.load(rewrite("unknown.npz", lambda h: h["parameters"].update(brightness=2)))
    with pytest.raises(ValueError, match="missing: \\['limiter'\\]"):
        Simulation.load(rewrite("missing.npz", lambda h: h["parameters"].pop("limiter")))


def test_truncated_files_are_rejected_clearly(tmp_path):
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw)
    sim.run(2)
    sim.save(tmp_path / "run.npz")
    data = (tmp_path / "run.npz").read_bytes()
    for size in (len(data) // 2, len(data) - 30, 10):
        (tmp_path / "cut.npz").write_bytes(data[:size])
        with pytest.raises(ValueError, match="not a readable"):
            Simulation.load(tmp_path / "cut.npz")


def test_arrays_of_the_wrong_shape_are_rejected(tmp_path):
    grid, w, kw = periodic()
    Simulation(grid, w, **kw).save(tmp_path / "ok.npz")
    with np.load(tmp_path / "ok.npz") as npz:
        arrays = dict(npz)
    arrays["vorticity"] = np.zeros((5, 5))
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="vorticity has shape"):
        Simulation.load(tmp_path / "bad.npz")


def test_numpy_scalars_in_parameters_are_saved(tmp_path):
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw)
    sim.dt = np.float32(0.01)
    sim._time = np.float64(0.5)  # as if after steps
    sim.save(tmp_path / "s.npz")
    loaded = Simulation.load(tmp_path / "s.npz")
    assert loaded.dt == float(np.float32(0.01)) and loaded.time == 0.5


def test_concurrent_saves_to_one_path(tmp_path):
    import threading

    grid, w, kw = channel()
    sims = [Simulation(grid, w, **kw) for _ in range(4)]
    errors = []

    def save(sim):
        try:
            for _ in range(5):
                sim.save(tmp_path / "shared.npz")
        except Exception as e:  # pragma: no cover - the failure being tested
            errors.append(e)

    threads = [threading.Thread(target=save, args=(s,)) for s in sims]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert [p.name for p in tmp_path.iterdir()] == ["shared.npz"]
    Simulation.load(tmp_path / "shared.npz")


def test_save_keeps_links_and_permissions(tmp_path):
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw)
    target = tmp_path / "runs" / "latest.npz"
    target.parent.mkdir()
    sim.save(target)
    target.chmod(0o640)
    link = tmp_path / "link.npz"
    link.symlink_to(target)
    sim.run(2)
    sim.save(link)
    assert link.is_symlink() and link.resolve() == target
    assert target.stat().st_mode & 0o777 == 0o640
    assert Simulation.load(link).step_count == 2


def test_the_blow_up_error_survives_pickling():
    import pickle

    for e in (
        SimulationDiverged(20, 0.2, ["vorticity", "u"], 10),
        SimulationDiverged(3, 0.1, ["u", "v"], None, reason="the speed overflows"),
    ):
        again = pickle.loads(pickle.dumps(e))
        assert type(again) is SimulationDiverged
        assert vars(again) == vars(e)
        assert str(again) == str(e)


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")
def test_a_speed_that_overflows_is_a_blow_up():
    # finite fields, but |u|^2 overflows float32: the adaptive step cannot go on
    grid, w, kw = periodic()
    sim = Simulation(grid, 1e21 * w, **kw, dtype=np.float32, courant=0.5)
    with pytest.raises(SimulationDiverged, match="the speed overflows at step 0") as caught:
        sim.step()
    # not "still finite at step 0", which the check of the fields would have recorded
    assert caught.value.last_finite_step is None
    assert "not finite" not in str(caught.value) and "still finite" not in str(caught.value)
    assert sim._last_finite_step is None  # nor for the errors that follow


def _header_is(value):
    return lambda h, a: a.update(header=np.array(value))


def _edit(f):
    def change(h, a):
        f(h)
        a["header"] = np.array(json.dumps(h))

    return change


MALFORMED = {
    "numeric header": _header_is(3.0),
    "JSON list header": _header_is("[1, 2]"),
    "extra grid key": _edit(lambda h: h["grid"].update(nz=4)),
    "bad grid value": _edit(lambda h: h["grid"].update(x_boundary="open")),
    "no backend": _edit(lambda h: h["saved_from"].pop("backend")),
    "no time": _edit(lambda h: h["state"].pop("time")),
    "complex vorticity": lambda h, a: a.update(vorticity=a["vorticity"] + 1j),
    "integer density": lambda h, a: a.update(density=a["density"].astype(np.int64)),
}


@pytest.mark.parametrize("case", MALFORMED)
def test_malformed_headers_and_arrays_are_rejected(tmp_path, case):
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw)
    sim.run(1)
    sim.save(tmp_path / "ok.npz")
    with np.load(tmp_path / "ok.npz") as npz:
        arrays = dict(npz)
    MALFORMED[case](json.loads(arrays["header"].item()), arrays)
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError):
        Simulation.load(tmp_path / "bad.npz")


# where it resumes


def test_torch_resumes_on_the_saved_device_and_kernel(tmp_path):
    torch = pytest.importorskip("torch")
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw, backend="torch", device="cpu")
    sim.save(tmp_path / "cpu.npz")
    assert Simulation.load(tmp_path / "cpu.npz").device == "cpu"
    sim = Simulation(grid, w, **kw, backend="torch", dtype=torch.float64, device="cpu")
    sim.save(tmp_path / "f64.npz")
    loaded = Simulation.load(tmp_path / "f64.npz")
    assert (str(loaded._backend.device), loaded._backend.dtype) == ("cpu", torch.float64)

    gpu = Simulation(grid, w, **kw, backend="torch")
    if gpu._backend.fused_kernel_name is None:
        pytest.skip("no fused kernel on this machine")
    gpu._backend.use_fused_kernel = False  # e.g. to compare with plain PyTorch
    gpu.run(3)
    gpu.save(tmp_path / "plain.npz")
    resumed = Simulation.load(tmp_path / "plain.npz")
    assert not resumed._backend.use_fused_kernel
    gpu.run(10)
    resumed.run(10)
    assert_same_run(resumed, gpu)


def test_a_missing_device_resumes_elsewhere_with_a_warning(tmp_path):
    pytest.importorskip("torch")
    grid, w, kw = channel()
    Simulation(grid, w, **kw, backend="torch", device="cpu").save(tmp_path / "t.npz")
    with np.load(tmp_path / "t.npz") as npz:
        arrays = dict(npz)
    header = json.loads(arrays["header"].item())
    header["saved_from"]["device"] = "cuda:77"
    arrays["header"] = np.array(json.dumps(header))
    np.savez(tmp_path / "far.npz", **arrays)
    with pytest.warns(RuntimeWarning, match="cuda:77"):
        sim = Simulation.load(tmp_path / "far.npz")
    sim.run(2)


# blow-up detection


def poisoned(sim, value, field="vorticity", index=(5, 7)):
    """A blow-up: the setters refuse NaNs and infinities, so through the internals."""
    a = sim.to_numpy(getattr(sim, field))
    a[index] = value
    setattr(sim, f"_{field}", sim._backend.asarray(a))
    if field == "vorticity":
        sim._u_prev = sim._v_prev = sim._vmax_prev = sim._prev_span = None
        sim._update_velocity()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NaN arithmetic, on purpose
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_blow_ups_are_caught_at_the_next_check(backend, value):
    needs(backend)
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw, backend=backend, check_finite_every=10)
    sim.run(13)  # checked finite at step 10
    poisoned(sim, value)
    sim.run(6)  # no check in steps 14 to 19
    with pytest.raises(SimulationDiverged) as caught:
        sim.run(10)
    e = caught.value
    assert isinstance(e, FloatingPointError)
    assert (e.step, e.last_finite_step) == (20, 10)
    assert e.time == pytest.approx(0.2)
    assert "vorticity" in e.fields and "u" in e.fields
    assert "step 20" in str(e) and "step 10" in str(e)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NaN arithmetic, on purpose
def test_the_check_can_be_turned_off():
    grid, w, kw = periodic()
    for off in (None, 0):
        sim = Simulation(grid, w, **kw, check_finite_every=off)
        assert sim.check_finite_every is None
        poisoned(sim, np.nan)
        sim.run(250)  # carries on, as before
        assert np.isnan(sim.vorticity).all()
        with pytest.raises(SimulationDiverged):
            sim.check_finite()  # still available by hand


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NaN arithmetic, on purpose
def test_the_adaptive_step_catches_a_blow_up_at_once():
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw, courant=1.0, check_finite_every=None)
    sim.run(3)
    poisoned(sim, np.nan)
    with pytest.raises(SimulationDiverged) as caught:
        sim.step()
    assert caught.value.step == 3
    assert caught.value.fields == ["vorticity", "u", "v"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NaN arithmetic, on purpose
def test_density_and_color_are_checked():
    grid, w, kw = channel()
    sim = Simulation(grid, w, **kw, check_finite_every=1)
    poisoned(sim, np.inf, field="density", index=(1, 1))
    with pytest.raises(SimulationDiverged) as caught:
        sim.step()
    assert "density" in caught.value.fields


@pytest.mark.parametrize("bad", [-1, 1.5, True, "10"])
def test_check_finite_every_is_validated(bad):
    grid, w, kw = periodic()
    with pytest.raises(ValueError, match="check_finite_every"):
        Simulation(grid, w, **kw, check_finite_every=bad)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NaN arithmetic, on purpose
def test_resumed_runs_keep_the_check_schedule(tmp_path):
    grid, w, kw = periodic()
    sim = Simulation(grid, w, **kw, check_finite_every=10)
    sim.run(13)
    sim.save(tmp_path / "r.npz")
    resumed = Simulation.load(tmp_path / "r.npz")
    assert resumed.check_finite_every == 10
    poisoned(resumed, np.nan)
    with pytest.raises(SimulationDiverged) as caught:
        resumed.run(10)
    assert (caught.value.step, caught.value.last_finite_step) == (20, 13)  # save checks too


# files written by earlier versions

DATA = Path(__file__).parent / "data"


def format_1_simulation():
    """The run saved in tests/data/simulation-format-1.npz (7 steps, NumPy).

    That file was written once, by vicflow 0.2.0 + this feature, with
    ``format_1_simulation().save(...)``. Never regenerate it: it stands for
    every format 1 file out there, which later versions must keep reading.
    """
    grid = Grid(16, 8, "periodic", "wall")
    x, y = grid.coords()
    rho = np.tanh((y - 0.25 - 0.02 * np.cos(2 * np.pi * x)) / 0.05)
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-3,
        dt=0.05,
        density=rho,
        density_diffusivity=5e-4,
        color=np.stack([rho, x]),
        courant=0.5,
    )
    sim.run(7)
    return sim


def test_format_1_files_still_load():
    """The format, not the physics: a later change of the numerics must not break it."""
    path = DATA / "simulation-format-1.npz"
    loaded = Simulation.load(path)
    assert loaded.grid == Grid(16, 8, "periodic", "wall")
    expected = {
        "viscosity": 1e-3,
        "dt": 0.05,
        "density_diffusivity": 5e-4,
        "color_diffusivity": 1e-3,
        "buoyancy": 1.0,
        "gravity": (0.0, -1.0),
        "freestream": (0.0, 0.0),
        "poisson": "fd2",
        "time_order": 2,
        "vic2d_mean_flow": False,
        "limiter": "scalars",
        "courant": 0.5,
        "check_finite_every": 100,
    }
    for name, value in expected.items():
        assert getattr(loaded, name) == value, name
    assert (loaded.time, loaded.step_count, loaded.last_dt) == (0.35, 7, 0.05)
    assert loaded._prev_span == 0.05 and loaded._planned_dt == 0.05
    assert loaded._vmax_prev == pytest.approx(0.0270130972946929, rel=1e-15)
    with np.load(path) as npz:
        for name in ("vorticity", "density", "color"):
            np.testing.assert_array_equal(getattr(loaded, name), npz[name], err_msg=name)
        np.testing.assert_array_equal(loaded._u_prev, npz["u_prev"])
    loaded.run(3)  # and it runs on
    loaded.check_finite()


def test_format_2_files_still_load():
    """tests/data/simulation-format-2.npz, written once by vicflow 0.4.0 from PyPI.

    Never regenerate it: it stands for every format 2 file out there. Made with
    0.4.0's API (``diffusivity`` was renamed ``density_diffusivity`` in 1.0)::

        grid = Grid(16, 8, "open", "wall")
        x, y = grid.coords()
        rho = np.tanh((y - 0.25) / 0.05)
        rng = np.random.default_rng(3)
        pos = np.column_stack([rng.uniform(0.6, 0.95, 6), rng.uniform(0.05, 0.45, 6)])
        parts = Particles(
            pos,
            tau=np.array([0, 0, 0.05, 0.05, 0.1, 0.1]),
            settling=np.array([0, 0, 0.1, 0.1, 0.2, 0.2]),
            mass=np.array([0, 0, 0, 0, 1e-3, 1e-3]),
            color=rng.uniform(0, 1, (6, 3)),
        )
        sim = Simulation(
            grid,
            0.5 * np.sin(2 * np.pi * x) * np.sin(4 * np.pi * y),
            viscosity=1e-3,
            dt=0.02,
            density=rho,
            diffusivity=5e-4,
            freestream=(0.5, 0.0),
            obstacle=scenes.disk(grid, (0.3, 0.25), 0.08),
            particles=parts,
            courant=0.5,
        )
        sim.run(9)
        sim.save("simulation-format-2.npz")
    """
    path = DATA / "simulation-format-2.npz"
    loaded = Simulation.load(path)
    assert loaded.grid == Grid(16, 8, "open", "wall")
    expected = {
        "viscosity": 1e-3,
        "dt": 0.02,
        "density_diffusivity": 5e-4,
        "buoyancy": 1.0,
        "gravity": (0.0, -1.0),
        "freestream": (0.5, 0.0),
        "poisson": "fd2",
        "time_order": 2,
        "vic2d_mean_flow": False,
        "limiter": "scalars",
        "courant": 0.5,
        "check_finite_every": 100,
    }
    for name, value in expected.items():
        assert getattr(loaded, name) == value, name
    assert loaded.color is None
    assert (loaded.time, loaded.step_count, loaded.last_dt) == (0.18, 9, 0.02)
    assert loaded._vmax_prev == pytest.approx(0.8344780046628673, rel=1e-15)
    assert loaded.obstacle_impulse() == pytest.approx(
        (0.059967797129805184, 2.4150310601247607e-05), rel=1e-12
    )
    with np.load(path) as npz:
        for name in ("vorticity", "density", "obstacle"):
            np.testing.assert_array_equal(getattr(loaded, name), npz[name], err_msg=name)
        np.testing.assert_array_equal(loaded._u_prev, npz["u_prev"])
        np.testing.assert_array_equal(loaded._feedback, npz["particle_feedback"])
        np.testing.assert_array_equal(loaded.particles.positions, npz["particle_position"])
        assert len(loaded.particles) == 6
    loaded.run(3)  # and it runs on
    loaded.check_finite()


@pytest.mark.parametrize(
    "edit",
    [
        lambda a: a.pop("particle_position"),
        lambda a: a.update(particle_marked=a["particle_marked"] * np.nan),
        lambda a: a.update(particle_tau=a["particle_tau"][:-1]),
    ],
    ids=["no positions", "NaN trail starts", "short tau"],
)
def test_malformed_particles_are_rejected(tmp_path, edit):
    grid, w, kw = particles_in_a_channel()
    Simulation(grid, w, **kw).save(tmp_path / "ok.npz")
    with np.load(tmp_path / "ok.npz") as npz:
        arrays = dict(npz)
    edit(arrays)
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="particle"):
        Simulation.load(tmp_path / "bad.npz")
