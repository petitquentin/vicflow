"""The fused native advection kernels against the pure-PyTorch path.

On a GPU (CUDA or MPS) a missing kernel is a failure, not a skip: otherwise a
broken install (no Triton, a torch without the right CUDA) would only show up
as a 20x slowdown. Set VICFLOW_ALLOW_NO_FUSED_KERNEL=1 when that is expected.
"""

import functools
import gc
import importlib
import os

import numpy as np
import pytest
from test_solver import smooth_random_vorticity
from test_torch_backend import LONG_GRIDS, translation_error

from vicflow import Grid, Simulation

torch = pytest.importorskip("torch")
from vicflow.backends.torch_backend import TorchBackend, default_device  # noqa: E402

KERNEL_REQUIRED = default_device().type in ("cuda", "mps") and (
    os.environ.get("VICFLOW_ALLOW_NO_FUSED_KERNEL") != "1"
)


def require_kernel(backend):
    if backend.use_fused_kernel:
        return
    message = f"no fused advection kernel on {backend.device}"
    if KERNEL_REQUIRED:
        pytest.fail(f"{message} (set VICFLOW_ALLOW_NO_FUSED_KERNEL=1 if expected)")
    pytest.skip(message)


def fused_backend(grid):
    backend = TorchBackend(grid, "fd2", np.float32, default_device())
    require_kernel(backend)
    return backend


def count_kernel_calls(backend) -> list:
    """Wrap the backend's fused kernel; the returned list grows by one per call."""
    kernel = backend._fused_advect
    calls = []

    @functools.wraps(kernel)  # keeps __module__, hence fused_kernel_name
    def spy(*args):
        calls.append(None)
        return kernel(*args)

    backend._fused_advect = spy
    return calls


def both_paths(backend, *args, fused=True):
    """Advect with the PyTorch path, then with the kernel, checking it runs iff ``fused``."""
    calls = count_kernel_calls(backend)
    backend.use_fused_kernel = False
    ref = backend.advect(*args)
    assert not calls
    backend.use_fused_kernel = True
    out = backend.advect(*args)
    assert len(calls) == int(fused), "the fused kernel was not used" if fused else "it was used"
    return backend.to_numpy(out), backend.to_numpy(ref)


def random_flow(backend, grid, max_cells):
    """A smooth velocity field and the dt that moves fluid up to max_cells cells."""
    n = max(grid.shape)
    w = smooth_random_vorticity(n)[: grid.shape[0], : grid.shape[1]]
    u, v = backend.velocity(backend.asarray(w))
    dt = max_cells * grid.h / float(torch.sqrt(u**2 + v**2).max())
    return u, v, dt


# rectangular both ways, node counts not multiples of the kernel block size
# (partial last block), every combination of periodic axes, walls and open ends
GRIDS = [
    Grid(96, 64),
    Grid(37, 53),
    Grid(53, 37),
    Grid(37, 53, "wall", "wall"),
    Grid(53, 36, "periodic", "wall"),
    Grid(36, 53, "wall", "periodic"),
    Grid(37, 53, "open", "open"),
    Grid(53, 36, "open", "periodic"),
    Grid(36, 53, "periodic", "open"),
    Grid(37, 52, "open", "wall"),
    Grid(52, 37, "wall", "open"),
]


@pytest.mark.parametrize("grid", GRIDS, ids=str)
@pytest.mark.parametrize("time_order", [1, 2])
@pytest.mark.parametrize("limit_from", [None, 0, 1, 2])
@pytest.mark.parametrize("k", [3, 5])  # 5: vorticity, density and RGB
@pytest.mark.parametrize("zero_outside", [0, 1])  # 1: the vorticity reads 0 beyond open ends
def test_fused_advection_matches_pytorch(grid, time_order, limit_from, k, zero_outside):
    backend = fused_backend(grid)
    fields = backend.asarray(np.random.default_rng(0).standard_normal((k, *grid.shape)))
    u, v, dt = random_flow(backend, grid, max_cells=6)
    prev = (0.8 * u + 0.1, 1.1 * v - 0.05) if time_order == 2 else (None, None)

    args = (fields, u, v, dt, grid.h, *prev, limit_from, None, zero_outside)
    out, ref = both_paths(backend, *args)
    # float32 rounding only: an indexing error would show up as an O(1) difference
    assert np.abs(out - ref).max() < 1e-4 * np.abs(ref).max()


@pytest.mark.parametrize("limit_from", [None, 0])
def test_fused_advection_keeps_nans_like_pytorch(limit_from):
    """A NaN must spread the same way with or without the limiter, so that a blow-up
    is not hidden on the GPU (Metal's clamp and min/max drop NaNs)."""
    grid = Grid.square(32)
    backend = fused_backend(grid)
    f = np.random.default_rng(5).random((1, 32, 32))
    f[0, 10, 20] = np.nan
    ones = torch.ones(grid.shape, device=backend.device)
    dt = 0.01
    u, v = ones * (0.3 * grid.h / dt), ones * (-0.2 * grid.h / dt)
    out, ref = both_paths(backend, backend.asarray(f), u, v, dt, grid.h, None, None, limit_from)
    assert np.isnan(ref).sum() == 16
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    np.testing.assert_allclose(out[~np.isnan(out)], ref[~np.isnan(ref)], atol=1e-6)


@pytest.mark.parametrize("cells", [2.5, 37.5, 101.3])
def test_fused_advection_reflects_at_walls(cells):
    """Uniform flow towards the bottom-left corner of a 40 x 24 box: the departure
    points lie beyond the opposite walls, up to several reflections away."""
    grid = Grid(40, 24, "wall", "wall")
    backend = fused_backend(grid)
    f = backend.asarray(np.random.default_rng(4).random((2, *grid.shape)))
    ones = torch.ones(grid.shape, device=backend.device)
    dt = 0.01
    u, v = ones * (-cells * grid.h / dt), ones * (-0.6 * cells * grid.h / dt)
    out, ref = both_paths(backend, f, u, v, dt, grid.h)
    np.testing.assert_allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("cells", [2.5, 37.5])
@pytest.mark.parametrize("limit_from", [None, 0])
def test_fused_advection_clamps_at_open_ends(cells, limit_from):
    """Uniform flow out of the bottom-left corner of an open box: the departure
    points lie beyond the opposite edges, where the edge values are read (or
    zero, for the first field)."""
    grid = Grid(40, 24, "open", "open")
    backend = fused_backend(grid)
    f = backend.asarray(np.random.default_rng(6).random((2, *grid.shape)))
    ones = torch.ones(grid.shape, device=backend.device)
    dt = 0.01
    u, v = ones * (-cells * grid.h / dt), ones * (-0.6 * cells * grid.h / dt)
    out, ref = both_paths(backend, f, u, v, dt, grid.h, None, None, limit_from, None, 1)
    np.testing.assert_allclose(out, ref, atol=1e-5)
    if cells > 30:  # from node 5 on, the whole stencil lies beyond x = 1
        np.testing.assert_array_equal(out[0, 5:], 0)
        assert np.all(out[1, 5:] > 0)


def test_fused_advection_wraps_around_the_domain():
    grid = Grid.square(64)
    backend = fused_backend(grid)
    f = np.random.default_rng(1).random((2, 64, 64))
    dt = 0.01
    ones = torch.ones(grid.shape, device=backend.device)
    u = ones * (70 * grid.h / dt)  # 70 cells: more than once around
    v = ones * (-3 * grid.h / dt)
    calls = count_kernel_calls(backend)
    out = backend.to_numpy(backend.advect(backend.asarray(f), u, v, dt, grid.h))
    assert len(calls) == 1
    np.testing.assert_allclose(out, np.roll(f, (70, -3), axis=(1, 2)), atol=1e-5)


@pytest.mark.parametrize("grid", LONG_GRIDS, ids=str)
def test_fused_precision_does_not_degrade_with_grid_size(grid):
    """See test_torch_backend: the kernels must use displacements from the nodes too."""
    backend = fused_backend(grid)
    calls = count_kernel_calls(backend)
    assert translation_error(backend) < 2e-5
    assert calls


def test_non_float32_fields_fall_back_to_pytorch():
    """The kernels read float32 buffers: other dtypes must take the PyTorch path."""
    grid = Grid.square(32)
    backend = fused_backend(grid)
    fields = backend.asarray(np.random.default_rng(2).random((2, 32, 32))).half()
    u, v, dt = random_flow(backend, grid, max_cells=2)
    out, ref = both_paths(backend, fields, u, v, dt, grid.h, fused=False)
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


def test_a_failing_or_wrong_kernel_falls_back_with_a_warning(monkeypatch):
    if default_device().type not in ("cuda", "mps"):
        pytest.skip("no GPU")
    name = {"cuda": "triton_advect", "mps": "metal_advect"}[default_device().type]
    module = importlib.import_module(f"vicflow.backends.kernels.{name}")
    real = module.advect

    def broken(*args):
        raise RuntimeError("toolchain exploded")

    def wrong(fields, vel_now, vel_mid, vel_end, s, bounds, limit_from, zero):  # e.g. a wrong ABI
        return real(fields, vel_now, vel_mid, vel_end, -s, bounds, limit_from, zero)

    for fake, reason in [(broken, "toolchain exploded"), (wrong, "relative error")]:
        monkeypatch.setattr(module, "advect", fake)
        with pytest.warns(RuntimeWarning, match=reason):
            backend = TorchBackend(Grid.square(16), "fd2", np.float32, default_device())
        assert not backend.use_fused_kernel


def test_triton_kernels_pin_fp_fusion(monkeypatch):
    """FMA fusion is Triton's default up to 3.9 only: every launch must ask for it."""
    if default_device().type != "cuda":
        pytest.skip("Triton runs on CUDA")
    from vicflow.backends.kernels import triton_advect

    grid = Grid(37, 53, "open", "wall")
    backend = fused_backend(grid)
    seen = {}
    for name in ("_advect_kernel", "_sample_kernel"):
        kernel = getattr(triton_advect, name)

        def spy(*args, _run=kernel.run, _name=name, **kwargs):
            seen[_name] = kwargs.get("enable_fp_fusion")
            return _run(*args, **kwargs)

        monkeypatch.setattr(kernel, "run", spy)
    w = backend.asarray(np.random.default_rng(9).standard_normal((1, *grid.shape)))
    u = backend.asarray(np.zeros(grid.shape))
    p = backend.asarray(np.array([3.25]))
    triton_advect.advect(w, (u, u), (u, u), (u, u), 0.5, grid.boundaries)
    triton_advect.sample(w, p, p, grid.boundaries)
    assert seen == {"_advect_kernel": True, "_sample_kernel": True}


def test_simulation_with_and_without_fused_kernel():
    grid = Grid.square(128)
    w = smooth_random_vorticity(128)
    sims = []
    for fused in (False, True):
        sim = Simulation(grid, w, viscosity=1e-4, dt=0.01, time_order=2, backend="torch")
        require_kernel(sim._backend)
        sim._backend.use_fused_kernel = fused
        calls = count_kernel_calls(sim._backend)
        sim.run(20)
        assert len(calls) == (20 if fused else 0)
        sims.append(sim)
    a, b = (s.to_numpy(s.vorticity) for s in sims)
    assert np.abs(a - b).max() < 1e-4 * np.abs(a).max()


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_fused_sampling_at_particles_matches_pytorch(grid):
    backend = fused_backend(grid)
    assert backend._fused_sample is not None
    rng = np.random.default_rng(7)
    fields = backend.asarray(rng.standard_normal((2, *grid.shape)))
    nx, ny = grid.shape
    # inside and up to 5 cells beyond every edge, and exactly on the nodes
    px = backend.asarray(np.concatenate([rng.random(4000) * (nx + 10) - 5, np.arange(nx)]))
    py = backend.asarray(np.concatenate([rng.random(4000) * (ny + 10) - 5, np.zeros(nx)]))
    out = backend.sample(fields, px, py)
    backend.use_fused_kernel = False
    ref = backend.sample(fields, px, py)
    np.testing.assert_allclose(backend.to_numpy(out), backend.to_numpy(ref), atol=1e-5)
    np.testing.assert_allclose(
        backend.to_numpy(out)[:, 4000:], backend.to_numpy(fields)[:, :, 0], atol=1e-6
    )


@pytest.mark.parametrize("m", [0, 1])
def test_fused_sampling_of_no_or_one_particle(m):
    grid = Grid(37, 53, "open", "wall")
    backend = fused_backend(grid)
    fields = backend.asarray(np.random.default_rng(8).standard_normal((2, *grid.shape)))
    px = backend.asarray(np.full(m, 3.25))
    py = backend.asarray(np.full(m, 7.5))
    out = backend.sample(fields, px, py)
    assert tuple(out.shape) == (2, m)
    backend.use_fused_kernel = False
    np.testing.assert_allclose(
        backend.to_numpy(out), backend.to_numpy(backend.sample(fields, px, py)), atol=1e-6
    )


def test_a_sampling_kernel_that_returns_nans_falls_back(monkeypatch):
    if default_device().type not in ("cuda", "mps"):
        pytest.skip("no GPU")
    name = {"cuda": "triton_advect", "mps": "metal_advect"}[default_device().type]
    module = importlib.import_module(f"vicflow.backends.kernels.{name}")

    def nans(fields, px, py, boundaries):
        return torch.full((len(fields), *px.shape), float("nan"), device=fields.device)

    monkeypatch.setattr(module, "sample", nans)
    with pytest.warns(RuntimeWarning, match="nan"):
        backend = TorchBackend(Grid.square(16), "fd2", np.float32, default_device())
    assert not backend.use_fused_kernel and backend._fused_sample is None


# Fields of more than 2^31 elements in all: the kernels' 64-bit offsets between fields.
# Tens of GB of GPU memory, so opt-in: VICFLOW_LARGE_TESTS=1 (skipped too if memory is short).
LARGE_TESTS = os.environ.get("VICFLOW_LARGE_TESTS") == "1"


def kernel_module():
    name = {"cuda": "triton_advect", "mps": "metal_advect"}.get(default_device().type)
    if name is None:
        pytest.skip("no GPU")
    require_kernel(TorchBackend(Grid.square(16), "fd2", np.float32, default_device()))
    return importlib.import_module(f"vicflow.backends.kernels.{name}")


def require_memory(nbytes):
    if not LARGE_TESTS:
        pytest.skip("set VICFLOW_LARGE_TESTS=1 to run (tens of GB of GPU memory)")
    gc.collect()
    device = default_device()
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(index)[0]
        # a per-process cap (torch.cuda.set_per_process_memory_fraction) binds first
        total = torch.cuda.get_device_properties(index).total_memory
        cap = torch.cuda.get_per_process_memory_fraction(index) * total
        free = min(free, cap - torch.cuda.memory_reserved(index))
    else:
        torch.mps.empty_cache()
        free = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    if free < 1.1 * nbytes:
        pytest.skip(f"needs ~{nbytes / 2**30:.0f} GiB of GPU memory, {free / 2**30:.0f} free")


def cellular_flow(nx, ny, amplitude, device):
    """u, v of a cellular flow (one cell per domain), without large temporaries."""
    x = torch.arange(nx, device=device, dtype=torch.float32) * (2 * np.pi / nx)
    y = torch.arange(ny, device=device, dtype=torch.float32) * (2 * np.pi / ny)
    u = torch.cos(x)[:, None] * torch.sin(y)[None, :]
    v = torch.sin(x)[:, None] * torch.cos(y)[None, :]
    return u.mul_(amplitude), v.mul_(-amplitude)


def scaled_copies(k, shape, device, seed):
    """k fields: fields 0 and 1 random, field f >= 2 field 1 times scale[f] / scale[1].

    The ratios are powers of two, positive and negative. The kernels are linear in each
    field and their limiter commutes with a positive or negative factor, so (floats being
    exact under a power-of-two factor) the output of field f is exactly the ratio times
    that of field 1, whatever offset field f sits at.
    """
    gen = torch.Generator(device).manual_seed(seed)
    fields = torch.empty((k, *shape), device=device)
    fields[:2].uniform_(-1, 1, generator=gen)
    scale = [1.0] + [(-1.0) ** f * 2.0 ** (f - k // 2) for f in range(1, k)]
    for f in range(2, k):
        torch.mul(fields[1], scale[f] / scale[1], out=fields[f])
    return fields, scale


def scaling_errors(out, scale, n):
    """{(field, element offset): max |out[f] - scale[f] / scale[1] out[1]|}, nonzero only."""
    errors = {}
    for f in range(2, len(scale)):
        expected = out[1] * (scale[f] / scale[1])
        if not torch.equal(out[f], expected):
            errors[(f, f * n)] = float((out[f] - expected).abs().max())
        del expected
    return errors


@pytest.mark.parametrize(
    "k, shape, bounds, beyond",
    [
        # vorticity, density, RGB and one more: the last field starts beyond 2^31
        (6, (20801, 20800), ("wall", "open"), 2**31),
        # 40 fields, the last one starting beyond 2^32
        (40, (10500, 10500), ("periodic", "periodic"), 2**32),
    ],
    ids=["beyond-2^31", "beyond-2^32"],
)
def test_fused_advection_of_more_than_2_31_elements(k, shape, bounds, beyond):
    """Every field of the stack, wherever it sits, advects exactly as field 1 does."""
    kernel = kernel_module()
    nx, ny = shape
    n = nx * ny
    assert (k - 1) * n >= beyond and n < 2**31
    require_memory(4 * (2 * k * n + 4 * n))  # fields, output, u, v, temporaries
    device = default_device()
    fields, scale = scaled_copies(k, shape, device, seed=0)
    vel = cellular_flow(*shape, 3.3, device)  # up to 3.3 cells per unit of s
    out = kernel.advect(fields, vel, vel, vel, 1.0, bounds, limit_from=1, zero_outside=1)
    # The last field in absolute terms, on a slab of rows far from the x edges, against
    # a small launch on that slab (rows within 8 cells of the slab's ends differ: its
    # x ends are open). Another compiled variant, so Triton may round differently.
    a, b = nx - 300, nx - 100
    slab = fields[k - 1 : k, a - 8 : b + 8].contiguous()
    vslab = tuple(c[a - 8 : b + 8].contiguous() for c in vel)
    small = kernel.advect(slab, vslab, vslab, vslab, 1.0, ("open", bounds[1]), limit_from=0)
    last_gap = float((out[k - 1, a:b] - small[0, 8:-8]).abs().max()) / abs(scale[k - 1])
    # field 1 against the kernel on that field alone, at full size
    alone = kernel.advect(fields[1:2], vel, vel, vel, 1.0, bounds, limit_from=0)[0]
    gap = float((out[1] - alone).abs().max())
    moved = not torch.equal(out[1], fields[1])
    peak = float(out[1].abs().max())
    del fields, alone, vel, slab, vslab, small
    errors = scaling_errors(out, scale, n)
    del out
    assert moved and peak > 0.5, "the kernel did not advect anything"
    assert gap < 1e-5, f"field 1 differs from its advection alone by {gap}"
    assert last_gap < 1e-5, f"field {k - 1} differs from a small launch by {last_gap} (relative)"
    assert not errors, f"fields differ from their scaled copy (field, offset): {errors}"


@pytest.mark.parametrize(
    "k, shape, m, beyond",
    [
        (6, (20801, 20800), 100_000, 2**31),  # fields beyond 2^31
        (5, (64, 48), 2**31 // 4 + 4097, 2**31),  # the output beyond 2^31
    ],
    ids=["fields-beyond-2^31", "output-beyond-2^31"],
)
def test_fused_sampling_of_more_than_2_31_elements(k, shape, m, beyond):
    kernel = kernel_module()
    n = shape[0] * shape[1]
    assert (k - 1) * max(n, m) >= beyond and n < 2**31
    require_memory(4 * (k * n + 2 * m + k * m + 2 * m))  # fields, px, py, output, temporaries
    device = default_device()
    fields, scale = scaled_copies(k, shape, device, seed=1)
    gen = torch.Generator(device).manual_seed(2)
    # positions inside and up to 3 cells beyond every edge
    px = torch.empty(m, device=device).uniform_(-3, shape[0] + 3, generator=gen)
    py = torch.empty(m, device=device).uniform_(-3, shape[1] + 3, generator=gen)
    bounds = ("open", "wall")
    out = kernel.sample(fields, px, py, bounds)
    # the last field's last particles in absolute terms, against a small launch
    tail = slice(m - 100_000, m)
    small = kernel.sample(fields[k - 1 : k], px[tail], py[tail], bounds)[0]
    last_gap = float((out[k - 1, tail] - small).abs().max()) / abs(scale[k - 1])
    peak = float(out[1].abs().max())
    del fields, px, py, small
    errors = scaling_errors(out, scale, m)
    del out
    assert peak > 0.5, "the kernel did not sample anything"
    assert last_gap < 1e-5, f"field {k - 1} differs from a small launch by {last_gap} (relative)"
    assert not errors, f"fields differ from their scaled copy (field, offset): {errors}"
