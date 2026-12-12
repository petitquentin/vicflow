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


# the API frozen in 1.0


def small(backend="numpy", **kw):
    grid = Grid(16, 8, "periodic", "wall")
    x, y = grid.coords()
    return Simulation(
        grid,
        np.sin(2 * np.pi * x) * np.sin(np.pi * y / (8 * grid.h)),
        viscosity=1e-3,
        dt=0.01,
        backend=backend,
        **kw,
    )


def needs(backend):
    if backend == "torch":
        pytest.importorskip("torch")


@pytest.mark.parametrize(
    "name",
    [
        "grid",
        "poisson",
        "time_order",
        "limiter",
        "vic2d_mean_flow",
        "backend",
        "device",
        "dtype",
        "fused_kernel",
        "time",
        "step_count",
        "last_dt",
    ],
)
def test_what_a_simulation_was_built_with_is_read_only(name):
    sim = small()
    with pytest.raises(AttributeError):
        setattr(sim, name, getattr(sim, name))


@pytest.mark.parametrize(
    "name, good, bad, error",
    [
        ("dt", 0.02, 0.0, ValueError),
        ("dt", 0.02, float("nan"), ValueError),
        ("courant", 1.5, -1.0, ValueError),
        ("courant", None, 0.0, ValueError),
        ("viscosity", 0.0, -1e-3, ValueError),
        ("density_diffusivity", 1e-4, -1.0, ValueError),
        ("color_diffusivity", 1e-4, float("inf"), ValueError),
        ("buoyancy", 2.0, float("nan"), ValueError),
        ("buoyancy", -1.0, True, TypeError),
        ("gravity", (0.0, 1.0), (0.0,), ValueError),
        ("freestream", (0.3, 0.0), (0.0, 0.3), ValueError),  # through the walls
        ("check_finite_every", 7, -1, ValueError),
        ("sources", [], [1], TypeError),
    ],
)
def test_parameters_that_may_change_are_checked(name, good, bad, error):
    sim = small(density=np.zeros((16, 9)), color=np.zeros((3, 16, 9)))
    setattr(sim, name, good)
    assert getattr(sim, name) == good
    with pytest.raises(error, match=name if error is ValueError else None):
        setattr(sim, name, bad)
    assert getattr(sim, name) == good  # unchanged
    sim.run(2)


def test_parameters_of_fields_a_run_lacks_cannot_be_set():
    sim = small()
    for name in ("density_diffusivity", "buoyancy", "color_diffusivity", "gravity"):
        with pytest.raises(ValueError, match="no density|no color|needs a density"):
            setattr(sim, name, 1.0 if name != "gravity" else (0.0, 1.0))


def test_changing_the_freestream_recomputes_the_velocity_at_once():
    sim = small(time_order=2)
    sim.run(3)
    u = sim.to_numpy(sim.u)
    sim.freestream = (0.25, 0.0)
    interior = (slice(None), slice(1, -1))  # zero on the walls
    np.testing.assert_allclose(sim.to_numpy(sim.u)[interior], u[interior] + 0.25, atol=1e-12)
    assert sim._u_prev is None  # no extrapolation across the change
    sim.run(2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_device_dtype_and_kernel(backend):
    needs(backend)
    sim = small(backend)
    assert sim.backend == backend
    assert isinstance(sim.device, str)
    if backend == "numpy":
        assert sim.device == "cpu" and sim.dtype == np.float64 and sim.fused_kernel is None
    else:
        import torch

        assert sim.dtype == torch.float32
        assert sim.fused_kernel in (None, "triton", "metal")
    plain = small(backend, fused_kernel=False)
    assert plain.fused_kernel is None
    with pytest.raises(TypeError, match="fused_kernel"):
        small(backend, fused_kernel="no")


@pytest.mark.parametrize("backend", BACKENDS)
def test_asarray_gives_arrays_of_the_simulation(backend):
    needs(backend)
    sim = small(backend)
    a = sim.asarray(np.ones((16, 9)))
    assert type(a) is type(sim.vorticity) and a.dtype == sim.dtype
    assert sim.asarray(a) is a  # not copied when it already is one


@pytest.mark.parametrize("field", ["vorticity", "density", "color"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_fields_with_nans_are_refused(field, value):
    shapes = {"vorticity": (16, 9), "density": (16, 9), "color": (3, 16, 9)}
    bad = np.zeros(shapes[field])
    bad[(0,) * bad.ndim] = value
    kw = {"density": np.zeros((16, 9)), "color": np.zeros((3, 16, 9))}
    with pytest.raises(ValueError, match=f"{field} has NaNs"):
        if field == "vorticity":
            Simulation(Grid(16, 8, "periodic", "wall"), bad, viscosity=1e-3, dt=0.01, **kw)
        else:
            small(**{**kw, field: bad})
    sim = small(**kw)
    with pytest.raises(ValueError, match=f"{field} has NaNs"):
        setattr(sim, field, bad)


def test_complex_fields_and_negative_viscosity_are_refused():
    grid = Grid.square(8)
    with pytest.raises(TypeError, match="real"):
        Simulation(grid, np.zeros(grid.shape, complex), viscosity=1e-3, dt=0.01)
    with pytest.raises(ValueError, match="viscosity"):
        Simulation(grid, np.zeros(grid.shape), viscosity=-1e-3, dt=0.01)
    sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-3, dt=0.01)
    with pytest.raises(TypeError, match="real"):
        sim.vorticity = np.zeros(grid.shape, complex)


def test_buoyancy_and_gravity_without_density_are_refused_whatever_their_value():
    grid = Grid.square(8)
    w = np.zeros(grid.shape)
    for kw in ({"buoyancy": 1.0}, {"buoyancy": 2.0}, {"gravity": (0.0, -1.0)}):
        with pytest.raises(ValueError, match="need"):
            Simulation(grid, w, viscosity=1e-3, dt=0.01, **kw)
    sim = Simulation(grid, w, viscosity=1e-3, dt=0.01, density=w, buoyancy=2.0)
    assert sim.buoyancy == 2.0 and sim.gravity == (0.0, -1.0)


def test_grids_need_integer_sizes():
    assert Grid(np.int64(16), 8).nx == 16 and type(Grid(np.int64(16), 8).nx) is int
    for bad in (16.0, "16", True):
        with pytest.raises(TypeError, match="integer"):
            Grid(bad, 8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_velocity_arrays_cannot_be_changed_in_place_on_numpy(backend):
    needs(backend)
    sim = small(backend)
    if backend == "numpy":
        with pytest.raises(ValueError, match="read-only"):
            sim.u[0, 0] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            sim.v[...] += 1.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", ["periodic", "walls", "open, obstacle", "vorticity only"])
def test_arrays_read_from_a_simulation_are_snapshots(backend, case):
    """An array read from the simulation is not changed by the steps that follow."""
    needs(backend)
    from vicflow import scenes

    boundaries = {
        "periodic": ("periodic",) * 2,
        "walls": ("wall",) * 2,
        "open, obstacle": ("open", "wall"),
        "vorticity only": ("periodic",) * 2,  # w goes straight into the diffusion
    }
    grid = Grid(16, 8, *boundaries[case])
    x, y = grid.coords()
    kw = {"density": np.tanh((y - 0.25) / 0.05), "color": np.stack([x, y, x * y])}
    if case == "open, obstacle":
        kw.update(obstacle=scenes.disk(grid, (0.3, 0.25), 0.08), freestream=(0.5, 0.0))
    if case == "vorticity only":
        kw = {}
    sim = Simulation(
        grid,
        np.sin(2 * np.pi * x) * np.cos(np.pi * y),
        viscosity=1e-3,
        dt=0.02,
        backend=backend,
        **kw,
    )
    sim.run(2)
    names = (
        ("vorticity", "u", "v")
        if case == "vorticity only"
        else ("vorticity", "density", "color", "u", "v")
    )
    held = {n: getattr(sim, n) for n in names}
    copies = {n: sim.to_numpy(a) for n, a in held.items()}
    sim.run(3)
    for n in names:
        np.testing.assert_array_equal(sim.to_numpy(held[n]), copies[n], err_msg=n)
        assert not np.array_equal(sim.to_numpy(getattr(sim, n)), copies[n]), n


def test_repr_says_what_and_where():
    sim = small(density=np.zeros((16, 9)))
    sim.run(3)
    text = repr(sim)
    for part in ("16x8", "periodic/wall", "vorticity, density", "after 3 steps", "numpy on cpu"):
        assert part in text, text


def test_run_returns_its_count_and_checks_it():
    sim = small()
    assert sim.run(3) == 3 and sim.step_count == 3
    assert sim.run(0) == 0
    for bad in (-1, 2.0, True):
        with pytest.raises(ValueError, match="steps"):
            sim.run(bad)


def test_the_blow_up_advice_fits_the_settings():
    from vicflow.solver import SimulationDiverged

    for kw, advice, absent in (
        ({"time_order": 1}, "time_order=2", None),
        ({}, "a smaller dt", "time_order"),
        ({"courant": 1.0}, "a smaller courant", "time_order"),
    ):
        sim = small(**kw)
        sim._vorticity = sim._vorticity * np.nan
        with pytest.raises(SimulationDiverged) as caught:
            sim.check_finite()
        message = str(caught.value)
        assert advice.lower() in message.lower(), message
        if absent:
            assert absent not in message, message
    import pickle

    e = pickle.loads(pickle.dumps(caught.value))
    assert str(e) == message and e.advice == caught.value.advice


def test_image_options_are_keyword_only(tmp_path):
    from vicflow.image import read_color, read_image, write_image

    f = np.linspace(0, 1, 12).reshape(4, 3)
    with pytest.raises(TypeError):
        write_image(tmp_path / "f.png", f, 16)
    write_image(tmp_path / "f.png", f, bits=16, vmin=0, vmax=1)
    for read in (read_image, read_color):
        with pytest.raises(TypeError):
            read(tmp_path / "f.png", 0, 1)
    assert read_image(tmp_path / "f.png", vmin=-1, vmax=1).shape == (1, 4, 3)
    assert not hasattr(vicflow.image, "PLANES")


def test_top_level_exports():
    for name in ("Grid", "Simulation", "SimulationDiverged", "Source", "Array", "ArrayLike"):
        assert name in vicflow.__all__ and hasattr(vicflow, name)
    for name in ("Boundary", "Limiter", "PoissonScheme", "BackendName", "DTypeLike"):
        assert name in vicflow.__all__
    assert "particles" in vicflow.__all__


def test_the_package_ships_type_information():
    from importlib.resources import files

    assert files("vicflow").joinpath("py.typed").is_file()


def frozen_callables():
    """Every public function, method and property of the API frozen in 1.0."""
    from vicflow import image

    for name in image.__all__:
        yield f"image.{name}", getattr(image, name)
    for cls in (vicflow.Grid, vicflow.Simulation, vicflow.SimulationDiverged):
        for name, member in vars(cls).items():
            if name.startswith("_") and name != "__init__":
                continue
            if isinstance(member, property):
                yield f"{cls.__name__}.{name}", member.fget
            elif isinstance(member, classmethod | staticmethod):
                yield f"{cls.__name__}.{name}", member.__func__
            elif callable(member):
                yield f"{cls.__name__}.{name}", member


@pytest.mark.parametrize("name, function", list(frozen_callables()), ids=lambda x: str(x))
def test_the_frozen_api_is_annotated_and_documented(name, function):
    import inspect

    signature = inspect.signature(function)
    for p in signature.parameters.values():
        if p.name not in ("self", "cls"):
            assert p.annotation is not inspect.Parameter.empty, f"{name}({p.name})"
    assert signature.return_annotation is not inspect.Signature.empty, name
    if not name.endswith("__init__"):
        assert function.__doc__, f"{name} has no docstring"
