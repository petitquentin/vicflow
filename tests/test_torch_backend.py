import numpy as np
import pytest
from test_solver import smooth_random_vorticity

from vicflow import Grid, Simulation

torch = pytest.importorskip("torch")
from vicflow.backends.torch_backend import default_device  # noqa: E402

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


@pytest.mark.skipif(ACCELERATOR is None, reason="no GPU (CUDA or MPS) available")
@pytest.mark.parametrize("time_order", [1, 2])
def test_gpu_float32_matches_numpy(time_order):
    ref = run(128, 20, time_order=time_order)
    sim = run(128, 20, time_order=time_order, backend="torch")
    assert sim.backend.device.type == ACCELERATOR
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
