"""Complete scenes, ready to run: a grid, initial fields and tested parameters.

Each recipe returns a ``dict`` of the arguments of :class:`~vicflow.Simulation`
(``grid`` included), so a scene is one line, and any parameter can be
overridden::

    from vicflow import Simulation, recipes

    scene = recipes.stripes(1024, seed=3)
    sim = Simulation(**scene, backend="torch")
    sim = Simulation(**{**scene, "viscosity": 1e-7}, backend="torch")
    sim.run_until(recipes.DURATIONS["stripes"])

``n`` is the number of cells along the longer side. Lengths, times and the
random patterns do not depend on it (see ``vicflow.scenes``), so the initial
fields are the same at every resolution, down to the finest detail the
coarse grid can hold. A coarse run previews a fine one while the flow is
young, then the two drift apart, as turbulent flows do: between 256 and 1024
cells, the colors stay correlated above 0.9 up to t = 1 for
``rayleigh_taylor`` and 1.3 for ``turbulence``. ``stripes`` keeps its
layering of colors from bottom to top (correlated above 0.9 up to t = 6),
but not its plumes: the noise that starts them is finer than a 256 grid,
which leaves it out, so a 256 run starts from another disturbance.
The viscosity and diffusivities are given in cell sizes (``1e-3 * h``, ``2e-3 * h``), so
they are as small next to a cell at every resolution: the grid, not the
viscosity, sets the finest detail and a finer grid shows finer detail. At
these values the viscosity hardly shows. With ``turbulence`` at 1024 cells
and the viscosity fixed at its 512-cell value, the colors stay 0.99
correlated with the scaled run up to t = 2, then the two drift apart like
any two turbulent runs. A viscosity large enough to be seen, the same at
every resolution, is a plain number instead.

The time step follows the flow (``courant``): the fastest fluid moves at
most ``COURANT`` cells per step, the same at every resolution, so the
accuracy of a step does not depend on it either; ``dt`` is the largest step,
reached on coarse grids and while the flow is slow. A finer grid takes more
steps: about twice as many each time the grid doubles, once the flow is
fast. (Up to version 0.3, ``dt`` was fixed, so a finer grid moved more
cells per step: up to 20 for ``stripes`` at 8192.) Steps vary, so run to a
time rather than a number of steps: ``DURATIONS`` gives the time each recipe
was tested to, ``sim.run_until(recipes.DURATIONS["stripes"])``, and
``sim.frames(interval, until)`` gives evenly spaced images.

This module is experimental: recipes may still be adjusted between minor
versions, which changes the images they make.
"""

from __future__ import annotations

import numpy as np

from . import scenes
from .grid import Grid
from .scenes import PaletteLike

COURANT = 2.0
"""Cells per step of the fastest fluid in every recipe (``Simulation(courant=)``).

Chosen on 2048^2 runs of each recipe against a reference at 0.25. A quarter
of the way through, before the flows' own chaos takes over, the color
differs from the reference by 9-12 % (rms over std) at 2, against 2-5 % at
0.5 and 9-14 % with the fixed steps of version 0.3, which 2 costs 1.5 to 4.4
times as many steps as. Later, the runs differ by their chaos at any step.
None blew up.
"""


def _seeds(seed, count: int) -> list[np.random.SeedSequence]:
    return [scenes._child(seed, scenes._RECIPES, i) for i in range(count)]


def stripes(
    n: int = 1024,
    *,
    palette: PaletteLike = "dusk",
    width: tuple[float, float] = (0.001, 0.012),
    jitter: float = 0.15,
    contrast: float = 4.0,
    seed=None,
) -> dict:
    """Hundreds of thin color stripes in a box, overturned by their own buoyancy.

    The density follows the brightness of each stripe (bright is light), so
    some layers are stable and some overturn, and plumes rise and sink
    through the stack. Mark J. Stock's recipe for his run19 and run27 vic2d
    images. Walls all round. Tested at 256², 1024² and 2048² to t = 6.
    """
    grid = Grid.square(n, "wall")
    s_color, s_noise = _seeds(seed, 2)
    color = scenes.stripes(grid, palette, width=width, jitter=jitter, seed=s_color)
    density = scenes.density_from_luminance(color, contrast)
    density += 1e-3 * scenes.noise(grid, 1 / 256, seed=s_noise)  # seeds the instability
    nu = 1e-3 * grid.h
    return {
        "grid": grid,
        "vorticity": np.zeros(grid.shape),
        "density": density,
        "color": color,
        "viscosity": nu,
        "density_diffusivity": nu,
        "color_diffusivity": nu,
        "dt": 4.0 / 1024,
        "courant": COURANT,
    }


def rayleigh_taylor(
    n: int = 1024,
    *,
    aspect: float = 2.0,
    palette: PaletteLike = "dusk",
    wavy: float = 0.003,
    thickness: float = 0.003,
    seed=None,
) -> dict:
    """Heavy fluid over light in a channel, painted with horizontal color bands.

    The interface sits halfway up, with a random perturbation of ``wavy``
    rms amplitude and a ``tanh`` profile ``thickness`` thick; the bands (one
    per palette color) are passive. Periodic in x, walls at the bottom and
    top; ``aspect`` is width over height, rounded to whole cells: for the same
    channel at every resolution, make ``n / aspect`` a whole number. Tested
    256, 1024 and 2048 cells wide to t = 3.
    """
    if not aspect >= 1:
        raise ValueError(f"aspect must be at least 1 (width over height), got {aspect!r}")
    grid = Grid(n, max(4, round(n / aspect)), "periodic", "wall")
    (s_interface,) = _seeds(seed, 1)
    height = grid.ny * grid.h / 2
    line = scenes.interface(grid, height, wavy, seed=s_interface)
    _, y = grid.coords()
    return {
        "grid": grid,
        "vorticity": np.zeros(grid.shape),
        "density": np.tanh((y - line[:, None]) / thickness),
        "color": scenes.bands(grid, palette),
        "viscosity": 2e-3 * grid.h,
        "density_diffusivity": 1e-3 * grid.h,
        "color_diffusivity": 1e-3 * grid.h,
        "dt": 0.002,
        "courant": COURANT,
    }


def turbulence(
    n: int = 1024,
    *,
    palette: PaletteLike = "ocean",
    bands: int = 8,
    wavenumber: float = 6.0,
    speed: float = 0.3,
    seed=None,
) -> dict:
    """Decaying two-dimensional turbulence stirring horizontal bands of dye.

    Random eddies about ``1 / wavenumber`` across, with an rms speed of
    ``speed``, merge into ever larger vortices and wind the ``bands`` colors
    sampled along the palette into spirals. Doubly periodic. Tested at 256²,
    1024² and 2048² to t = 4.
    """
    grid = Grid.square(n)
    (s_flow,) = _seeds(seed, 1)
    return {
        "grid": grid,
        "vorticity": scenes.turbulence(grid, wavenumber, speed, seed=s_flow),
        "color": scenes.bands(grid, palette, count=bands),
        "viscosity": 1e-3 * grid.h,
        "color_diffusivity": 1e-3 * grid.h,
        "dt": 0.005,
        "courant": COURANT,
    }


DURATIONS = {"stripes": 6.0, "rayleigh_taylor": 3.0, "turbulence": 4.0}
"""The time each recipe was tested to."""
