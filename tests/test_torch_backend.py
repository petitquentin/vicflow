import numpy as np
import pytest
from test_solver import smooth_random_vorticity

from vicflow import Grid, Simulation
from vicflow.advect import advect as numpy_advect

torch = pytest.importorskip("torch")
from vicflow.backends.torch_backend import TorchBackend, default_device  # noqa: E402

ACCELERATOR = default_device().type if default_device().type != "cpu" else None


def run(n, steps, **kwargs):
    sim = Simulation(Grid.square(n), smooth_random_vorticity(n), viscosity=1e-4, dt=0.01, **kwargs)
    sim.run(steps)
    return sim


@pytest.mark.parametrize("time_order", [1, 2])
@pytest.mark.parametrize("poisson", ["fd2", "spectral"])
def test_torch_cpu_float64_reproduces_numpy(time_order, poisson):
    ref = run(64, 10, time_order=time_order, poisson=poisson)
    sim = run(
        64,
        10,
        time_order=time_order,
        poisson=poisson,
        backend="torch",
        device="cpu",
        dtype=np.float64,
    )
    np.testing.assert_allclose(sim.to_numpy(sim.vorticity), ref.vorticity, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sim.to_numpy(sim.u), ref.u, rtol=0, atol=1e-10)


def translation_error(backend: TorchBackend, steps: int = 50) -> float:
    """Max difference with NumPy float64 after translating a sine along the grid's long axis.

    0.3 cells per step, so that the departure points fall between nodes.
    """
    grid = backend.grid
    long_axis = 0 if grid.nx > grid.ny else 1
    n = grid.shape[long_axis]
    profile = np.sin(2 * np.pi * np.arange(n) / 64)
    f = np.broadcast_to(np.expand_dims(profile, 1 - long_axis), grid.shape)[None]
    dt = 0.01
    vel = [np.zeros(grid.shape), np.zeros(grid.shape)]
    vel[long_axis][:] = 0.3 * grid.h / dt

    ref = f.copy()
    out = backend.asarray(f)
    u, v = (backend.asarray(c) for c in vel)
    for _ in range(steps):
        ref = numpy_advect(ref, *vel, dt, grid.h, boundaries=grid.boundaries)
        out = backend.advect(out, u, v, dt, grid.h)
    return float(np.abs(backend.to_numpy(out) - ref).max())


LONG_GRIDS = [Grid(16384, 4), Grid(4, 16384, "wall", "wall")]


@pytest.mark.parametrize("device", ["cpu"] + ([ACCELERATOR] if ACCELERATOR else []))
@pytest.mark.parametrize("grid", LONG_GRIDS, ids=str)
def test_float32_precision_does_not_degrade_with_grid_size(device, grid):
    """Absolute float32 positions near index 16384 are off by ~1e-3 cells (error ~1e-3 here);
    the backtrace must work with displacements from the nodes instead (error ~3e-6)."""
    backend = TorchBackend(grid, "fd2", np.float32, device)
    backend.use_fused_kernel = False
    assert translation_error(backend) < 2e-5


WALLED_GRIDS = [
    Grid(48, 32, "wall", "wall"),
    Grid(37, 29, "periodic", "wall"),
    Grid(29, 37, "wall", "periodic"),
]


def walled_run(grid, steps, **kwargs):
    w = smooth_random_vorticity(64)[: grid.shape[0], : grid.shape[1]]
    sim = Simulation(grid, w, viscosity=1e-3, dt=0.005, **kwargs)
    sim.run(steps)
    return sim


@pytest.mark.parametrize("grid", WALLED_GRIDS, ids=str)
@pytest.mark.parametrize("time_order", [1, 2])
@pytest.mark.parametrize("poisson", ["fd2", "spectral"])
def test_torch_cpu_float64_reproduces_numpy_with_walls(grid, time_order, poisson):
    kw = {"time_order": time_order, "poisson": poisson}
    ref = walled_run(grid, 10, **kw)
    sim = walled_run(grid, 10, **kw, backend="torch", device="cpu", dtype=np.float64)
    np.testing.assert_allclose(sim.to_numpy(sim.vorticity), ref.vorticity, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sim.to_numpy(sim.u), ref.u, rtol=0, atol=1e-10)
    assert sim.kinetic_energy() == pytest.approx(ref.kinetic_energy(), rel=1e-12)


@pytest.mark.skipif(ACCELERATOR is None, reason="no GPU (CUDA or MPS) available")
@pytest.mark.parametrize("grid", WALLED_GRIDS, ids=str)
def test_gpu_float32_matches_numpy_with_walls(grid):
    ref = walled_run(grid, 20, time_order=2)
    sim = walled_run(grid, 20, time_order=2, backend="torch")
    w = sim.to_numpy(sim.vorticity)
    assert np.abs(w - ref.vorticity).max() < 1e-4 * np.abs(ref.vorticity).max()
    assert sim.kinetic_energy() == pytest.approx(ref.kinetic_energy(), rel=1e-5)


OPEN_GRIDS = [
    Grid(40, 32, "open", "open"),
    Grid(37, 29, "open", "periodic"),
    Grid(29, 37, "wall", "open"),
]


def open_run(grid, steps, **kwargs):
    """A flow through an open box, past an obstacle, with density and color."""
    x, y = grid.coords()
    w = smooth_random_vorticity(64)[: grid.shape[0], : grid.shape[1]]
    chi = np.clip(0.5 - (np.hypot(x - 0.3, y - 0.3) - 0.1) / (2 * grid.h), 0, 1)
    sim = Simulation(
        grid,
        w,
        viscosity=1e-3,
        dt=0.005,
        density=np.tanh((y - 0.4) / 0.05),
        color=np.stack([x, y]),
        freestream=(0.5, 0.0) if not grid.walls[0] else (0.0, 0.3),
        obstacle=chi,
        **kwargs,
    )
    sim.run(steps)
    return sim


@pytest.mark.parametrize("grid", OPEN_GRIDS, ids=str)
@pytest.mark.parametrize("time_order", [1, 2])
def test_torch_cpu_float64_reproduces_numpy_with_open_boundaries_and_obstacles(grid, time_order):
    ref = open_run(grid, 10, time_order=time_order)
    sim = open_run(grid, 10, time_order=time_order, backend="torch", device="cpu", dtype=np.float64)
    for name in ("vorticity", "u", "v", "density", "color"):
        a, b = sim.to_numpy(getattr(sim, name)), getattr(ref, name)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, err_msg=name)
    np.testing.assert_allclose(sim.obstacle_impulse(), ref.obstacle_impulse(), rtol=1e-10)


@pytest.mark.skipif(ACCELERATOR is None, reason="no GPU (CUDA or MPS) available")
@pytest.mark.parametrize("grid", OPEN_GRIDS, ids=str)
def test_gpu_float32_matches_numpy_with_open_boundaries_and_obstacles(grid):
    ref = open_run(grid, 20)
    sim = open_run(grid, 20, backend="torch")
    w = sim.to_numpy(sim.vorticity)
    assert np.abs(w - ref.vorticity).max() < 1e-4 * np.abs(ref.vorticity).max()
    assert np.abs(sim.to_numpy(sim.color) - ref.color).max() < 1e-4


@pytest.mark.skipif(ACCELERATOR is None, reason="no GPU (CUDA or MPS) available")
@pytest.mark.parametrize("time_order", [1, 2])
def test_gpu_float32_matches_numpy(time_order):
    ref = run(128, 20, time_order=time_order)
    sim = run(128, 20, time_order=time_order, backend="torch")
    assert sim._backend.device.type == ACCELERATOR
    w = sim.to_numpy(sim.vorticity)
    assert w.dtype == np.float32
    assert np.abs(w - ref.vorticity).max() < 1e-4 * np.abs(ref.vorticity).max()
    assert sim.kinetic_energy() == pytest.approx(ref.kinetic_energy(), rel=1e-5)


@pytest.mark.skipif(ACCELERATOR != "mps", reason="needs Apple's MPS backend")
def test_mps_rejects_float64():
    with pytest.raises(ValueError, match="float64"):
        Simulation(
            Grid.square(16),
            np.zeros((16, 16)),
            viscosity=0.0,
            dt=0.01,
            backend="torch",
            device="mps",
            dtype=np.float64,
        )


def test_numpy_backend_rejects_a_gpu_device():
    with pytest.raises(ValueError, match="CPU only"):
        Simulation(Grid.square(16), np.zeros((16, 16)), viscosity=0.0, dt=0.01, device="mps")


def test_torch_dtypes_and_tensors_are_accepted():
    w = smooth_random_vorticity(16)
    sim = Simulation(
        Grid.square(16),
        w,
        viscosity=0.0,
        dt=0.01,
        backend="torch",
        device="cpu",
        dtype=torch.float64,
    )
    assert sim.vorticity.dtype == torch.float64
    # a tensor, possibly on another device, is copied, not aliased
    t = torch.as_tensor(w, dtype=torch.float32, device=default_device())
    sim = Simulation(Grid.square(16), t, viscosity=0.0, dt=0.01, backend="torch", device="cpu")
    t[0, 0] = 1e3
    assert sim.to_numpy(sim.vorticity)[0, 0] != 1e3


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_to_numpy_returns_a_copy(backend):
    sim = Simulation(
        Grid.square(16),
        smooth_random_vorticity(16),
        viscosity=0.0,
        dt=0.01,
        backend=backend,
        device="cpu",
    )
    w = sim.to_numpy(sim.vorticity)
    w[0, 0] = 1e3
    assert sim.to_numpy(sim.vorticity)[0, 0] != 1e3


def density_run(grid, steps, **kwargs):
    n = max(grid.shape)
    w = smooth_random_vorticity(n)[: grid.shape[0], : grid.shape[1]]
    rho = smooth_random_vorticity(n, seed=1)[: grid.shape[0], : grid.shape[1]] / 40
    sim = Simulation(
        grid,
        w,
        viscosity=1e-3,
        dt=0.005,
        density=rho,
        density_diffusivity=5e-4,
        buoyancy=20.0,
        gravity=(0.6, -0.8),
        **kwargs,
    )
    sim.run(steps)
    return sim


@pytest.mark.parametrize("limiter", ["none", "scalars", "all"])
@pytest.mark.parametrize("grid", [Grid(40, 32), *WALLED_GRIDS], ids=str)
def test_torch_cpu_float64_reproduces_numpy_with_density(grid, limiter):
    kwargs = {"time_order": 2, "limiter": limiter}
    ref = density_run(grid, 10, **kwargs)
    sim = density_run(grid, 10, backend="torch", device="cpu", dtype=np.float64, **kwargs)
    np.testing.assert_allclose(sim.to_numpy(sim.density), ref.density, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim.to_numpy(sim.vorticity), ref.vorticity, rtol=0, atol=1e-10)


@pytest.mark.skipif(ACCELERATOR is None, reason="no GPU (CUDA or MPS) available")
@pytest.mark.parametrize("limiter", ["none", "scalars", "all"])
@pytest.mark.parametrize("grid", [Grid(40, 32), *WALLED_GRIDS], ids=str)
def test_gpu_float32_matches_numpy_with_density(grid, limiter):
    ref = density_run(grid, 20, limiter=limiter)
    sim = density_run(grid, 20, backend="torch", limiter=limiter)
    rho = sim.to_numpy(sim.density)
    assert np.abs(rho - ref.density).max() < 1e-4 * np.abs(ref.density).max()
    w = sim.to_numpy(sim.vorticity)
    assert np.abs(w - ref.vorticity).max() < 1e-4 * np.abs(ref.vorticity).max()


def color_run(grid, steps, **kwargs):
    """A density run that also carries three color channels."""
    n = max(grid.shape)
    nx, ny = grid.shape
    rgb = np.stack([smooth_random_vorticity(n, seed=s)[:nx, :ny] for s in (2, 3, 4)])
    return density_run(grid, steps, color=0.5 + rgb / 100, color_diffusivity=2e-4, **kwargs)


@pytest.mark.parametrize("limiter", ["none", "scalars"])
@pytest.mark.parametrize("grid", [Grid(40, 32), *WALLED_GRIDS], ids=str)
def test_torch_cpu_float64_reproduces_numpy_with_color(grid, limiter):
    kwargs = {"time_order": 2, "limiter": limiter}
    ref = color_run(grid, 10, **kwargs)
    sim = color_run(grid, 10, backend="torch", device="cpu", dtype=np.float64, **kwargs)
    np.testing.assert_allclose(sim.to_numpy(sim.color), ref.color, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim.to_numpy(sim.density), ref.density, rtol=0, atol=1e-12)


@pytest.mark.skipif(ACCELERATOR is None, reason="no GPU (CUDA or MPS) available")
@pytest.mark.parametrize("limiter", ["none", "scalars"])
@pytest.mark.parametrize("grid", [Grid(40, 32), *WALLED_GRIDS], ids=str)
def test_gpu_float32_matches_numpy_with_color(grid, limiter):
    ref = color_run(grid, 20, limiter=limiter)
    sim = color_run(grid, 20, backend="torch", limiter=limiter)
    assert sim.color.device.type == ACCELERATOR
    # the color varies by +-0.01 around 0.5: compare its variations
    rgb = sim.to_numpy(sim.color)
    assert np.abs(rgb - ref.color).max() < 1e-3 * np.abs(ref.color - 0.5).max()
