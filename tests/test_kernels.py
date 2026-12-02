"""The fused native advection kernels against the pure-PyTorch path."""

import numpy as np
import pytest
from test_solver import smooth_random_vorticity

from vicflow import Grid, Simulation

torch = pytest.importorskip("torch")
from vicflow.backends.torch_backend import TorchBackend, default_device  # noqa: E402


def fused_backend(grid):
    backend = TorchBackend(grid, "fd2", np.float32, default_device())
    if not backend.use_fused_kernel:
        pytest.skip(f"no fused advection kernel on {backend.device}")
    return backend


def both_paths(backend, *args):
    backend.use_fused_kernel = False
    ref = backend.advect(*args)
    backend.use_fused_kernel = True
    return backend.to_numpy(backend.advect(*args)), backend.to_numpy(ref)


def random_flow(backend, grid, max_cells):
    """A smooth periodic velocity field and the dt that moves fluid up to max_cells cells."""
    n = max(grid.shape)
    w = smooth_random_vorticity(n)[: grid.nx, : grid.ny]
    u, v = backend.velocity(backend.asarray(w))
    dt = max_cells * grid.h / float(torch.sqrt(u**2 + v**2).max())
    return u, v, dt


# 96x64 is rectangular; 37x53 and 53x37 are rectangular both ways and their
# node counts are not multiples of the kernel block size (partial last block)
@pytest.mark.parametrize("shape", [(96, 64), (37, 53), (53, 37)])
@pytest.mark.parametrize("time_order", [1, 2])
def test_fused_advection_matches_pytorch(shape, time_order):
    grid = Grid(*shape)
    backend = fused_backend(grid)
    fields = backend.asarray(np.random.default_rng(0).standard_normal((3, *grid.shape)))
    u, v, dt = random_flow(backend, grid, max_cells=6)
    prev = (0.8 * u + 0.1, 1.1 * v - 0.05) if time_order == 2 else (None, None)

    out, ref = both_paths(backend, fields, u, v, dt, grid.h, *prev)
    # float32 rounding only: an indexing error would show up as an O(1) difference
    assert np.abs(out - ref).max() < 1e-4 * np.abs(ref).max()


def test_fused_advection_wraps_around_the_domain():
    grid = Grid.square(64)
    backend = fused_backend(grid)
    f = np.random.default_rng(1).random((2, 64, 64))
    dt = 0.01
    ones = torch.ones(grid.shape, device=backend.device)
    u = ones * (70 * grid.h / dt)  # 70 cells: more than once around
    v = ones * (-3 * grid.h / dt)
    out = backend.to_numpy(backend.advect(backend.asarray(f), u, v, dt, grid.h))
    np.testing.assert_allclose(out, np.roll(f, (70, -3), axis=(1, 2)), atol=1e-5)


def test_non_float32_fields_fall_back_to_pytorch():
    """The kernels read float32 buffers: other dtypes must take the PyTorch path."""
    grid = Grid.square(32)
    backend = fused_backend(grid)
    fields = backend.asarray(np.random.default_rng(2).random((2, 32, 32))).half()
    u, v, dt = random_flow(backend, grid, max_cells=2)
    out, ref = both_paths(backend, fields, u, v, dt, grid.h)
    assert out.dtype == np.float16
    np.testing.assert_array_equal(out, ref)


def test_no_fused_kernel_on_cpu_or_in_float64():
    grid = Grid.square(16)
    for device, dtype in [("cpu", np.float32), ("cpu", np.float64)] + (
        [("cuda", np.float64)] if torch.cuda.is_available() else []
    ):
        backend = TorchBackend(grid, "fd2", dtype, device)
        assert not backend.use_fused_kernel
        assert backend.fused_kernel_name is None
        with pytest.raises(ValueError, match="no fused advection kernel"):
            backend.use_fused_kernel = True


def test_the_expected_kernel_is_picked_on_gpus():
    backend = fused_backend(Grid.square(16))
    expected = {"cuda": "triton", "mps": "metal"}[backend.device.type]
    assert backend.fused_kernel_name == expected


def test_simulation_with_and_without_fused_kernel():
    grid = Grid.square(128)
    w = smooth_random_vorticity(128)
    sims = []
    for fused in (False, True):
        sim = Simulation(grid, w, viscosity=1e-4, dt=0.01, time_order=2, backend="torch")
        if not sim.backend.use_fused_kernel and fused:
            pytest.skip(f"no fused advection kernel on {sim.backend.device}")
        sim.backend.use_fused_kernel = fused
        sim.run(20)
        sims.append(sim)
    a, b = (s.to_numpy(s.vorticity) for s in sims)
    assert np.abs(a - b).max() < 1e-4 * np.abs(a).max()
