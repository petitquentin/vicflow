"""Compare vicflow with the legacy vic2d runs in tests/reference/data.

The "fd2" Poisson scheme solves the same discrete system as vic2d, but
exactly (FFT) where vic2d iterates with MUDPACK: on periodic grids MUDPACK
stops after 10 cycles with a relative error around 4e-4, well above its
1e-5 target. That small velocity error is the only known difference: after
one step the fields agree to the 16-bit precision of the reference images,
then they drift apart slowly, faster once the shear layers roll up.
"""

import numpy as np
import pytest
from legacy import DATA, VORT_RANGE, read_field, read_stats, read_vorticity

from vicflow import Grid, Simulation


@pytest.fixture(scope="module", params=["numpy", "torch"])
def shear_run(request):
    """Run the 'shear' case for 100 steps; keep the energy at every step and four frames.

    The torch backend runs on the GPU when there is one, in float32 like vic2d.
    """
    if request.param == "torch":
        pytest.importorskip("torch")
    w0 = read_field(DATA / "inputs" / "shear_vort.png", *VORT_RANGE)
    sim = Simulation(
        Grid.square(256), w0, viscosity=1e-4, dt=0.01, poisson="fd2", backend=request.param
    )
    energy, frames = [], {}
    for step in range(1, 101):
        sim.step()
        energy.append(sim.kinetic_energy())
        if step % 25 == 0:
            frames[step] = sim.to_numpy(sim.vorticity).astype(np.float64)
    return np.array(energy), frames


def test_shear_kinetic_energy_matches_legacy(shear_run):
    energy, _ = shear_run
    legacy = read_stats("shear")[:, 2]  # line k is the state after k + 1 steps
    np.testing.assert_allclose(energy, legacy, rtol=1e-4)


def test_shear_vorticity_matches_legacy_before_roll_up(shear_run):
    _, frames = shear_run
    diff = frames[25] - read_vorticity("shear", 25)
    assert np.abs(diff).max() < 0.2  # peak vorticity is about 30
    assert np.sqrt(np.mean(diff**2)) < 0.03


@pytest.mark.parametrize("step", [50, 75, 100])
def test_shear_vorticity_stays_close_to_legacy(shear_run, step):
    _, frames = shear_run
    diff = frames[step] - read_vorticity("shear", step)
    assert np.sqrt(np.mean(diff**2)) < 1.0  # under 4 % of the peak vorticity


@pytest.fixture(scope="module", params=["numpy", "torch"])
def ellipse_run(request):
    """Run the 'ellipse' case (walls all round) for 100 steps."""
    if request.param == "torch":
        pytest.importorskip("torch")
    w0 = read_field(DATA / "inputs" / "ellipse_vort.png", *VORT_RANGE, periodic=False)
    sim = Simulation(Grid.square(256, "wall"), w0, viscosity=1e-4, dt=0.01, backend=request.param)
    energy, wmax, frames = [], [], {}
    for step in range(1, 101):
        sim.step()
        energy.append(sim.kinetic_energy())
        wmax.append(sim.max_vorticity())
        if step % 50 == 0:
            frames[step] = sim.to_numpy(sim.vorticity).astype(np.float64)
    return np.array(energy), np.array(wmax), frames


def test_ellipse_energy_and_peak_vorticity_match_legacy(ellipse_run):
    """With walls MUDPACK converges, and vicflow follows vic2d closely: the energy to
    2e-5, the peak vorticity (created at the walls on the first step) to 1e-3.
    Checked by hand to 200 steps: the same, and vorticity within 2e-3."""
    energy, wmax, _ = ellipse_run
    stats = read_stats("ellipse")[: len(energy)]
    np.testing.assert_allclose(energy, stats[:, 2], rtol=3e-5)
    np.testing.assert_allclose(wmax, stats[:, 3], rtol=1e-3)


@pytest.mark.parametrize("step", [50, 100])
def test_ellipse_vorticity_matches_legacy(ellipse_run, step):
    _, _, frames = ellipse_run
    ref = read_field(DATA / "ellipse" / f"vort_{step:06d}.png", *VORT_RANGE, periodic=False)
    diff = frames[step] - ref
    # the reference images are quantized to 0.003: this is agreement to the last bit or two
    assert np.abs(diff).max() < 0.005
    assert np.sqrt(np.mean(diff**2)) < 0.001
