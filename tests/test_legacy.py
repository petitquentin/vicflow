"""Compare vicflow with the legacy vic2d runs in tests/reference/data.

vicflow reproduces vic2d's discrete scheme, including, with
``vic2d_mean_flow=True``, how it sets the mean velocity on periodic axes. The "fd2" Poisson scheme
solves the same discrete system as vic2d, exactly (FFT) where vic2d iterates
with MUDPACK (which on periodic grids stops at a ~4e-4 error, and with walls
converges to its 1e-5 tolerance). The fields then agree to the 8- or 16-bit
precision of the reference images over the first 100 steps, on NumPy and on
the GPU in float32.

vic2d's stat.dat sums the kinetic energy in float32, sequentially, which alone
is off by up to ~1e-3 on smooth fields: the energy is compared after summing
it the same way (``legacy.vic2d_energy``).
"""

from dataclasses import dataclass, field

import numpy as np
import pytest
from legacy import (
    DATA,
    TEMP_RANGE,
    VORT_RANGE,
    read_color_field,
    read_field,
    read_stats,
    vic2d_energy,
)

from vicflow import Grid, Simulation


@dataclass(frozen=True)
class Case:
    grid: Grid
    kwargs: dict = field(default_factory=dict)
    vorticity_input: str | None = None  # else zero
    density_input: str | None = None
    color_input: str | None = None
    energy_rtol: float = 3e-5


CASES = {
    # periodic double shear layer
    "shear": Case(Grid.square(256), {"viscosity": 1e-4}, vorticity_input="shear_vort.png"),
    # elliptical vortex in a box: wall vorticity creation
    "ellipse": Case(
        Grid.square(256, "wall"), {"viscosity": 1e-4}, vorticity_input="ellipse_vort.png"
    ),
    # Rayleigh-Taylor: density and buoyancy, periodic x, walls y. vic2d's MUDPACK
    # tolerance (1e-5) shows as a constant 5e-5 offset in the energy
    "rti": Case(
        Grid(256, 256, "periodic", "wall"),
        {"viscosity": 1e-4, "density_diffusivity": 1e-4, "buoyancy": 1.0, "gravity": (0.0, 1.0)},
        density_input="rti_temp.png",
        energy_rtol=1e-4,
    ),
    # the same with color: passive, with its own diffusivity, in the same advection pass
    "rticolor": Case(
        Grid(256, 256, "periodic", "wall"),
        {
            "viscosity": 1e-4,
            "density_diffusivity": 1e-4,
            "color_diffusivity": 3e-4,
            "buoyancy": 1.0,
            "gravity": (0.0, 1.0),
        },
        density_input="rti_temp.png",
        color_input="rti_color.png",
        energy_rtol=1e-4,
    ),
    # channel started by a freestream: boundary layers, vic2d's mean-velocity shift
    "channel": Case(Grid(256, 256, "periodic", "wall"), {"viscosity": 1e-3, "freestream": (1, 0)}),
    # the same along y
    "ychan": Case(Grid(256, 256, "wall", "periodic"), {"viscosity": 1e-3, "freestream": (0, 1)}),
}
STEPS = 100
FRAMES = (50, 100)


def read_case_field(path, value_range, grid: Grid) -> np.ndarray:
    """A vic2d image on ``grid``: drop vic2d's duplicate last node on periodic axes.

    ``value_range`` None reads a color image, ``(3, nx, ny)``.
    """
    if value_range is None:
        f = read_color_field(path, periodic=False)
    else:
        f = read_field(path, *value_range, periodic=False)
    wx, wy = grid.walls
    return f[..., : None if wx else -1, : None if wy else -1]


@pytest.fixture(scope="module", params=[(c, b) for c in CASES for b in ("numpy", "torch")])
def run(request):
    """Run a case for 100 steps; keep the statistics at every step and two frames.

    The torch backend runs on the GPU when there is one, in float32 like vic2d.
    """
    name, backend = request.param
    if backend == "torch":
        pytest.importorskip("torch")
    case = CASES[name]
    inputs = DATA / "inputs"
    w0 = np.zeros(case.grid.shape)
    if case.vorticity_input:
        w0 = read_case_field(inputs / case.vorticity_input, VORT_RANGE, case.grid)
    kwargs = dict(case.kwargs)
    if case.density_input:
        kwargs["density"] = read_case_field(inputs / case.density_input, TEMP_RANGE, case.grid)
    if case.color_input:
        kwargs["color"] = read_case_field(inputs / case.color_input, None, case.grid)
    sim = Simulation(
        case.grid,
        w0,
        dt=0.01,
        backend=backend,
        vic2d_mean_flow=True,
        time_order=1,
        limiter="none",
        **kwargs,
    )

    stats, frames = [], {}
    for step in range(1, STEPS + 1):
        sim.step()
        energy = vic2d_energy(sim.to_numpy(sim.u), sim.to_numpy(sim.v), case.grid.walls)
        stats.append((energy, sim.max_vorticity(), sim.max_speed()))
        if step in FRAMES:
            frames[step] = {"vort": sim.to_numpy(sim.vorticity).astype(np.float64)}
            if sim.density is not None:
                frames[step]["temp"] = sim.to_numpy(sim.density).astype(np.float64)
            if sim.color is not None:
                frames[step]["out"] = sim.to_numpy(sim.color).astype(np.float64)
    return name, np.array(stats), frames


def test_statistics_match_legacy(run):
    name, stats, _ = run
    legacy = read_stats(name)[:STEPS]  # line k is the state after k + 1 steps
    np.testing.assert_allclose(stats[:, 0], legacy[:, 2], rtol=CASES[name].energy_rtol)
    np.testing.assert_allclose(stats[:, 1], legacy[:, 3], rtol=1e-3)  # max |w|
    np.testing.assert_allclose(stats[:, 2], legacy[:, 4], rtol=1e-4)  # max |u|


@pytest.mark.parametrize("step", FRAMES)
def test_fields_match_legacy_images(run, step):
    """Within a few quantization steps of the images: 0.003 for vorticity (16-bit),
    0.008 for density (8-bit), 1.5e-5 for color (16-bit RGB). The color tolerance
    is 3e-5, two quantization steps: the observed error is 1.1e-5, while a 1e-4
    color diffusivity instead of 3e-4 gives 0.05."""
    name, _, frames = run
    grid = CASES[name].grid
    kinds = (("vort", VORT_RANGE, 0.01), ("temp", TEMP_RANGE, 0.012), ("out", None, 3e-5))
    for kind, value_range, tol in kinds:
        if kind not in frames[step]:
            continue
        ref = read_case_field(DATA / name / f"{kind}_{step:06d}.png", value_range, grid)
        diff = frames[step][kind] - ref
        assert np.abs(diff).max() < tol, kind
        assert np.sqrt(np.mean(diff**2)) < tol / 5, kind
