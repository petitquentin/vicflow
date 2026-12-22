# Vicflow

[![PyPI](https://img.shields.io/pypi/v/vicflow)](https://pypi.org/project/vicflow/)
[![Python](https://img.shields.io/pypi/pyversions/vicflow)](https://pypi.org/project/vicflow/)
[![Downloads per month](https://static.pepy.tech/badge/vicflow/month)](https://pepy.tech/projects/vicflow)
[![Total downloads](https://static.pepy.tech/badge/vicflow)](https://pepy.tech/projects/vicflow)
[![CI](https://github.com/petitquentin/vicflow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/petitquentin/vicflow/actions/workflows/ci.yml?query=branch%3Amain)
[![Docs](https://img.shields.io/badge/docs-petitquentin.github.io%2Fvicflow-blue)](https://petitquentin.github.io/vicflow/)
[![License](https://img.shields.io/pypi/l/vicflow)](https://github.com/petitquentin/vicflow/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25234167.svg)](https://doi.org/10.5281/zenodo.25234167)
[![GitHub stars](https://img.shields.io/github/stars/petitquentin/vicflow)](https://github.com/petitquentin/vicflow/stargazers)

GPU-accelerated 2D vortex-in-cell fluid simulator for generative art. High-Reynolds flows on NVIDIA GPUs and Apple Silicon. Inspired by Mark J. Stock's [vic2d](https://github.com/markstock/vic2d), whose numerical method it uses.

[![Jardin: grey and moss-green stripes swept past stones by a current, rolled into wakes and eddies](https://raw.githubusercontent.com/petitquentin/vicflow/main/docs/assets/gallery/jardin.webp)](https://petitquentin.github.io/vicflow/gallery/)

*Jardin*, 16 384 × 8 192 cells on one GPU. More in the [gallery](https://petitquentin.github.io/vicflow/gallery/).

**Documentation: https://petitquentin.github.io/vicflow/** (user guide, scene files, API reference).

> **Status: stable (1.0).** The stable API is kept within 1.x (see
> [Compatibility](https://petitquentin.github.io/vicflow/compatibility/)).
> The solver runs on periodic domains and between no-slip walls, with
> density, buoyancy and color, tested against vic2d reference runs, with a NumPy
> reference backend and a PyTorch backend (CUDA, Apple Silicon, CPU) whose
> advection runs as a fused native kernel on GPUs (Triton, Metal). Runs can
> be saved and resumed. Sources stir or feed the flow while it runs, past
> obstacles and through open boundaries. Particles and trails are experimental. So are scene
> files run by the `vicflow` command (with a live preview).

## Installation

```bash
pip install vicflow            # NumPy backend (CPU)
pip install "vicflow[torch]"   # adds the PyTorch backend: CUDA, Apple Silicon (MPS), CPU
```

Vicflow needs Python 3.11 or later. With an NVIDIA driver older than 580
(CUDA 12.x), install PyTorch from https://download.pytorch.org/whl/cu126
before Vicflow: the PyTorch wheels on PyPI need CUDA 13.

## Method

The flow is described by its vorticity ω. Each time step:

1. diffuses ω (explicit 5-point scheme),
2. advects it semi-Lagrangially: every grid node traces its fluid back with
   RK4 and interpolates ω there with the 4th-order M4′ kernel,
3. recovers the velocity by solving ∇²ψ = −ω with FFTs, u = ∂ψ/∂y, v = −∂ψ/∂x.

Each axis is periodic, bounded by no-slip walls or open. Walls carry ψ = 0
(a sine transform, done as an FFT of the odd extension) and create
vorticity: at every step the wall vorticity is set from the slip velocity
next to it, then diffuses into the fluid. Open axes are a window on an
unbounded plane: ψ is the convolution of ω with the Green's function of the
discrete Laplacian on an infinite lattice, done as an FFT of twice the size
(Hockney and Eastwood's method), so nothing is imposed on the edges.
Obstacles anywhere in the flow are penalized (Brinkman): the velocity is
zeroed in the solid after each solve. The vorticity that removes is
added to the flow.

This is vic2d's scheme. Its low numerical diffusion is what makes
Reynolds numbers in the millions possible.

## Example

```python
import numpy as np
from vicflow import Grid, Simulation

grid = Grid.square(256)
x, y = grid.coords()
vorticity = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)

sim = Simulation(grid, vorticity, viscosity=1e-4, dt=0.01)
sim.run(100)
print(sim.time, sim.kinetic_energy())
```

Fields have shape `(nx, ny)` and are indexed `[ix, iy]`, with y pointing up,
like vic2d. Images and matplotlib put rows (y) first and y down, so plot a
field transposed: `plt.imshow(sim.vorticity.T, origin="lower")`. The domain's
longest side has length 1.

Fields can be replaced between steps, e.g. to add a vortex in the middle of a
run: `sim.vorticity = sim.vorticity + extra`. The velocity is recomputed from
the new vorticity. Changing a field in place (`sim.vorticity[...] += ...`)
does not update the velocity: assign the whole field.

A box with walls all round or a channel periodic in x:

```python
box = Grid.square(256, "wall")  # 257 x 257 nodes, wall nodes included
channel = Grid(512, 128, "periodic", "wall")  # 512 x 129 nodes
```

A density field is carried by the flow and drives it through buoyancy
(Boussinesq). With the default gravity, pointing down, heavy fluid sinks
(vic2d's points up).
At a sharp interface the M4′ interpolation overshoots and leaves grid-scale
ripples. The default `limiter="scalars"` clips the advected density and color
to their local range and leaves the vorticity alone.
Rayleigh-Taylor instability, heavy fluid over light:

```python
grid = Grid(512, 256, "periodic", "wall")
x, y = grid.coords()
density = np.tanh((y - 0.25 - 0.01 * np.cos(2 * np.pi * 4 * x)) / 0.01)
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=1e-5,
    dt=0.002,
    density=density,
    density_diffusivity=1e-5,
    buoyancy=1.0,
)
```

Color is a stack of passive scalars of shape `(channels, nx, ny)`, usually
RGB, carried and diffused (`color_diffusivity`) in the same advection pass.
`vicflow.image` reads and writes PNGs (8 or 16 bits per channel) with y
pointing up, like vic2d. With `grid=`, an image of any size is resampled to
the grid's nodes (stretched if its proportions differ). Without it, the image
needs one pixel per node:

```python
from vicflow.image import read_color, write_image

color = read_color("start.png", grid=grid)  # (3, *grid.shape), values in [0, 1]
sim = Simulation(
    grid,
    vorticity,
    viscosity=1e-5,
    dt=0.002,
    color=color,
    color_diffusivity=1e-6,
)
sim.run(500)
write_image("frame.png", sim.color, bits=16)
```

The time step can follow the flow: with `courant`, `dt` becomes the largest
step and each step is shortened so that the fastest fluid moves at most
`courant` cells. This suits runs that start at rest and speed up, such as
Rayleigh-Taylor. `run_until(t)` shortens the last steps to land exactly on
`t`. `frames(interval)` steps to every multiple of `interval`, for the
images of an animation, evenly spaced in time:

```python
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=1e-5,
    dt=0.01,  # the largest step
    density=density,
    courant=2.0,  # at most 2 cells per step
)
for frame in sim.frames(0.05, until=5.0):  # frame k at t = 0.05 k
    write_image(f"frame{frame:03d}.png", sim.density, vmin=-1, vmax=1)
print(sim.step_count, sim.last_dt)
```

## Open boundaries and obstacles

An open axis lets the fluid flow in and out: a `freestream` can cross it
and vortices that reach the edge leave the domain. There is no vorticity
outside. Density and color flow in with the values on the edge, so color
bands on the inflow side keep feeding in.
`obstacle` is a solid fraction on the nodes (1 solid, 0 fluid, a smoothed
edge in between). The velocity vanishes in it and its surface sheds
vorticity. A von Kármán vortex street behind a cylinder:

```python
from vicflow import Grid, Simulation, scenes

grid = Grid(1024, 512, "open", "open")  # 1025 x 513 nodes
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=0.05 / 140,  # Re = 140 for a cylinder 0.05 across in a unit stream
    dt=0.001,
    courant=0.5,
    freestream=(1.0, 0.0),
    obstacle=scenes.disk(grid, (0.2, 0.25), 0.025),
    color=scenes.bands(grid, "ocean", count=12),
)
sim.run_until(7.0)
p1 = sim.obstacle_impulse()  # momentum taken from the fluid since t = 0
sim.run_until(8.0)
p2 = sim.obstacle_impulse()
drag, lift = p2[0] - p1[0], p2[1] - p1[1]  # mean force over t = 7..8, per unit density
```

[`validation/cylinder_wake.py`](https://github.com/petitquentin/vicflow/tree/main/validation/cylinder_wake.py)
measures the shedding frequency and the drag at Re = 140: Strouhal number
0.179 and drag coefficient 1.35 at 51 cells per diameter, 0.182 and 1.33 at
102, against 0.181 and 1.33-1.35 in the literature. Any axis can be open, the other one periodic
or walled (a channel). The fluid slips slightly along obstacles, by about
`sqrt(viscosity * dt)`: keep that below a cell for accurate forces. Open
boundaries need the default `poisson="fd2"`. Building the solver for a grid
open on both axes takes about 1 GB of host memory at 2048² and 4 GB at
4096², once (1.7 GB at 4096² with one open axis).

## Particles

`vicflow.particles` adds particles carried by the flow and the trails they
draw, after vic2d's. Tracers (`tau=0`) follow the fluid exactly. Heavy
particles relax towards its velocity over their response time `tau`, so
they lag behind turns and are flung out of vortices. `settling` makes them
fall along gravity (which may be set without a density field then). They
bounce off walls, wrap around periodic edges, leave through open ones and
come to rest on obstacles. A `Trails` image fades a little at each `draw()`
and takes each particle's color along the path it travelled since:

```python
from vicflow import palettes, recipes
from vicflow.particles import Particles, Trails, uniform
from vicflow.image import write_image

scene = recipes.turbulence(1024, seed=1)
grid = scene["grid"]
start = uniform(grid, 200_000, seed=2)  # (n, 2) positions
colors = palettes.get("ember")(start[:, 1] / 1.0).T  # by height: (n, 3)
particles = Particles(start, tau=0.02, color=colors)
sim = Simulation(**scene, particles=particles, backend="torch")
trails = Trails(sim, fade=30)  # one pixel per node
for k in sim.frames(0.01, until=4.0):
    trails.draw()
    if k % 10 == 0:
        write_image(f"trails{k:04d}.png", trails.image, bits=16)
```

Particles with a `mass` act on the flow: the fluid takes the opposite of
their drag. A cloud of settling particles then sinks like a dense blob,
dragging the fluid along: [`examples/sediment.py`](https://github.com/petitquentin/vicflow/tree/main/examples/sediment.py)
lets a layer of heavy particles break into plunging fingers. `mass` is a
particle's excess mass over the fluid's density (an area) and needs
`tau > 0`. A light loading of settling particles, of total mass `M` per unit
area, weighs like a density `M * settling / tau` (with the default gravity
and buoyancy and `speed` 1). The drag is shared between the particles and
the fluid around them exactly over a step, so heavy loadings stay stable. It
costs about 9 ms per step for a million particles on an Apple M5 Max.

One `Trails` draws a simulation's particles at a time. It starts from where
they are when it is created (`reset()` starts again).
`sim.particles.add(...)` and `sim.particles.remove(...)` change the set
between steps. vic2d's other particle options have their counterparts:
`Release(times, counts)` is a callback that adds and removes particles on a
schedule (`-pa`, `-pr`). `colors_from(image, count)` picks colors from random
pixels of an image (`-cl`, `-ca`). `speed` makes particles move faster or
slower than the flow (`-ps`). `Trails(blur=)` blurs the trails a little at
each draw (`-pid`) and `Trails(obstacle_shade=)` darkens them in obstacles
(`-mcm`). A million particles add about 0.6 ms per step at 1024² on an
Apple M5 Max (a fused kernel samples the velocity). A draw takes a few
milliseconds. The particles are saved with the simulation. The trails
image is not (save it as an array if needed).

## Long runs: saving, resuming, blow-ups

`sim.save(path)` writes the whole state to a file (NumPy's `.npz`, with a
JSON header: grid, parameters, time, fields). `Simulation.load(path)`
resumes from it, by default where it ran: same backend, device, dtype and
fused kernel. There the resumed run is bit for bit the one that would have
carried on (with the same versions of Vicflow, NumPy and PyTorch).
`backend=`, `device=` and `dtype=` move it elsewhere (a GPU run finished on
the CPU, say). A warning says so when the saved device or kernel is
missing. A save is written under a temporary name, flushed to disk and then
renamed, so a crash mid-save leaves the previous file whole. Files of a
version of Vicflow load in all later ones:

```python
for frame in sim.frames(0.01, until=10.0):
    write_image(f"frame{frame:04d}.png", sim.color, bits=16)
    if frame % 50 == 0:
        sim.save("checkpoint.npz")

sim = Simulation.load("checkpoint.npz")  # later, or on another machine
for frame in sim.frames(0.01, until=10.0):  # numbering goes on from the saved time
    ...
```

`run` and `run_until` also take a `callback(sim)`, called every `every`
steps of the simulation's count (`sim.run(10_000, callback=report, every=100)`).

A run that blows up stops with `vicflow.SimulationDiverged` (a
`FloatingPointError`), which names the fields with NaNs or infinities, the
step and the last step at which all was finite. The fields are checked
every 100 steps (`check_finite_every=`, where `None` turns it off), at the cost of
one read back from the GPU per check. With `courant`, a blow-up is caught at
the next step. `save` refuses a state that is not finite, so it never overwrites a
good checkpoint with a broken one.

## Sources: stirring, injecting, feeding

Sources add to the flow while it runs: a vortex dropped at some time, dye or
heat poured in, noise that keeps the fluid stirred, colors fed back from an
image. They enter each step together with the buoyancy, before diffusion and
advection, so they cost no extra solve (assigning `sim.vorticity` between
steps does). Like the buoyancy, they act on the flow from the next step on.
`vicflow.sources` has ready-made ones (experimental):

```python
from vicflow import scenes, sources

sim = Simulation(
    grid,
    vorticity,
    viscosity=1e-5,
    dt=0.002,
    color=color,
    sources=[
        sources.Impulse("vorticity", scenes.vortex(grid, (0.3, 0.5), 0.02, 50.0), at=1.0),
        sources.Noise(0.5, seed=7, end=2.0),  # white noise on the vorticity
        sources.Relax("color", color, rate=0.2, where=edge_band),  # keep the edges colored
    ],
)
```

`Rate` (a constant input: vic2d's heat source `-qf`), `Impulse` (all at once,
at a given time, where the velocity is then not extrapolated across the jump),
`Noise` (vic2d's `-va`, as a white noise whose effect does not depend on the
step), `Suppress` (wears the strongest
vortices down: vic2d's `-vr`) and `Relax` (towards a target: vic2d's `-cr`).
Each acts over a time window, `start` to `end`. `sim.sources` is a list that
can change between steps. A source of your own is any function
`source(sim, dt)` returning the change it makes over the step, as a dict of
arrays for `"vorticity"`, `"density"` or `"color"`:

```python
def stir(sim, dt):  # a vortex that turns at the center, then fades
    return {"vorticity": dt * np.exp(-sim.time) * spot}
```

Sources are code, so they are not saved with the simulation (the file
records what they were): pass them again, `Simulation.load(path,
sources=[...])`. `Noise` draws from its seed, its field and the step number,
so a run resumed on the same backend, device and dtype gets the same noise.

## Scenes, palettes and recipes

*Experimental: these modules may still change between minor versions and
with them the images they make.*

`vicflow.recipes` holds complete scenes with tested parameters. Each recipe
returns the arguments of `Simulation`, grid included, so any of them can be
overridden:

```python
from vicflow import Simulation, recipes

scene = recipes.rayleigh_taylor(1024, palette="ink", seed=3)
sim = Simulation(**scene, backend="torch")
sim.run_until(recipes.DURATIONS["rayleigh_taylor"])
```

The recipes are `stripes` (thin buoyant color stripes, after Mark J. Stock's
run19 and run27 images), `rayleigh_taylor` and `turbulence`. Their time step
follows the flow (`courant=2`: the fastest fluid moves at most 2 cells per
step), so they are as accurate at 4096 cells as at 256. They run to a time
rather than a number of steps (`DURATIONS`, the time each was tested to). The
[`examples/`](https://github.com/petitquentin/vicflow/tree/main/examples)
scripts render them.

`vicflow.scenes` has the building blocks: color `bands` and `stripes`,
wavy `interface`s and `layers`, `density_from_luminance`, `vortex`, `dipole`,
`shear_layer`, random `turbulence` and smooth `noise`. They return
NumPy arrays to combine freely. Lengths are in domain units and random
patterns depend on the seed only, so a scene starts the same at 256 cells as
at 4096: the coarse run is a quick preview of the fine one while the flow is
young, before turbulence makes them drift apart.

`vicflow.palettes` has the color lists they paint with: built-in palettes
(`palettes.names()`), your own (`["#15161d", "#23356b", ...]` or RGB
triples) or a matplotlib colormap (`Palette.from_matplotlib("magma")`).
Colors are interpolated in Oklab, so gradients look even.

`palettes.colorize` paints a scalar field with a palette. A step that carries
only a density, rendered afterwards, is about twice as fast as one that
also carries RGB color, though writing many images can cost more than the
steps. The palette of such a run can change without running it again:

```python
from vicflow import palettes

rgb = palettes.colorize(sim.density, "ocean", vmin=-1, vmax=1)  # (3, nx, ny)
write_image("frame.png", rgb, bits=16)
```

Pass a fixed `vmin` and `vmax` for an image sequence: by default they are the
field's own minimum and maximum, which change from frame to frame.

## Scene files and the `vicflow` command

*Experimental: the format may still change between minor versions.*

A whole run can be written as a TOML scene file and run, resumed, rendered
again or previewed live from the command line:

```toml
# stripes.toml
n = 1024
seed = 3

[recipe]
name = "stripes"
palette = "dusk"

[run]
until = 6.0
frames = 120

[[images]]
field = "color"
bits = 16
```

```bash
vicflow run stripes.toml --n 256       # a quick look at 256 cells
vicflow run stripes.toml               # runs/stripes-<date>-<time>/
vicflow resume runs/stripes-20261209-143012 --until 8
vicflow render runs/stripes-20261209-143012 --field density --palette ocean
vicflow preview stripes.toml           # live, stirred with the mouse
```

Without a recipe, the initial fields are built from blocks (`vortex`,
`bands`, `interface`, `noise`, images, Python functions...). Sources and
particles are written the same way. A run directory keeps the scene with
every default filled in (seed included), copies of the files it reads, the
versions and device it ran on, per-frame statistics, the images, optionally
the raw fields (float32 or float16, for `vicflow render`) and checkpoints
for `vicflow resume`. The format is in
[`docs/scene-files.md`](https://github.com/petitquentin/vicflow/blob/main/docs/scene-files.md)
and [`examples/scenes/`](https://github.com/petitquentin/vicflow/tree/main/examples/scenes)
has a few scenes. The live preview needs matplotlib:
`pip install "vicflow[preview]"`.

## GPU

On a GPU, install the `torch` extra (`pip install "vicflow[torch]"`) and pick
the PyTorch backend. It uses CUDA or Apple's MPS when available, in float32,
with a fused advection kernel (Triton on NVIDIA, Metal on Apple Silicon). AMD/ROCm
should work through Triton but is untested.

```python
sim = Simulation(grid, vorticity, viscosity=1e-4, dt=0.01, backend="torch")
sim.run(100)
w = sim.to_numpy(sim.vorticity)
```

## Using vic2d's conventions

Vicflow is built on vic2d's method. A few of its defaults differ from
vic2d's. To use vic2d's conventions, pass them explicitly:

```python
sim = Simulation(
    grid,
    vorticity,
    viscosity=1e-4,
    dt=0.01,
    density=density,
    gravity=(0, 1),  # vic2d's gravity points up (only with a density field)
    vic2d_mean_flow=True,  # vic2d's mean velocity along periodic axes
    time_order=1,  # velocity frozen during the backtrace (default 2: extrapolated)
    limiter="none",  # no limiter (default "scalars")
)
```

vic2d's `-cn` is a fixed `dt = cn / n` on an `n`-cell grid. Its `-constcn` uses
the same units as `courant` (cells per step) but another rule to pick the
step, so adaptive steps are not reproduced exactly.

A run then stays close to the same run in vic2d: the two codes round
differently and small differences grow in unstable flows.
`vic2d_mean_flow` is experimental and may change in a minor version.

`time_order=1` is about 20 % faster, but its kinetic energy drifts upwards at
large time steps and it can blow up next to walls.

## Public API

`Grid`, `Simulation`, `SimulationDiverged`, the source protocol `Source`,
the type aliases exported by `vicflow` and the `vicflow.image` module
(the file format of `Simulation.save` included: later versions read the
files of earlier ones) are public and stable (kept within 1.x and the
package ships type information). `vicflow.scenes`,
`vicflow.palettes`, `vicflow.recipes`, `vicflow.sources`,
`vicflow.particles`, the scene file format and the `vicflow` command
(`vicflow.scenefile`, `vicflow.runs`, `vicflow.preview`) are public but
experimental. The other modules
(`vicflow.poisson`, `vicflow.advect`, `vicflow.backends`, ...) are internal and
may change between versions.

## Development

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create the environment
uv run pytest           # tests, including the comparison with vic2d
uv run ruff check .     # lint
uv run ruff format .    # format
uv run python benchmarks/step_time.py   # ms per step for every available backend
```

```bash
uv run --group docs mkdocs serve           # the documentation site, live on http://127.0.0.1:8000
uv run --group docs mkdocs build --strict  # as in CI
```

Work happens on `dev`. `main` only receives stable, tagged versions. The
documentation site is published to GitHub Pages from `main`.

[`tests/reference/`](https://github.com/petitquentin/vicflow/tree/main/tests/reference)
holds the vic2d runs used as an oracle and the scripts that regenerate them.
[`validation/turbulence_vs_legacy.py`](https://github.com/petitquentin/vicflow/blob/main/validation/turbulence_vs_legacy.py) runs a larger
case (decaying turbulence, 1024²) with both codes and draws them side by side.

## Citing

If you use Vicflow in your work, please cite it (GitHub's "Cite this
repository" gives the same from `CITATION.cff`, in APA and BibTeX):

```bibtex
@misc{vicflow2026,
  author       = {Quentin Petit},
  title        = {Vicflow: a {GPU}-accelerated {2D} vortex-in-cell fluid simulator for generative art},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25234167},
  howpublished = {\url{https://github.com/petitquentin/vicflow}},
  year         = {2026}
}
```

The DOI [10.5281/zenodo.25234167](https://doi.org/10.5281/zenodo.25234167)
stands for every version and resolves to the latest one.

## Credits

Vicflow owes its numerical method, many of its options and the `stripes`
recipe to [vic2d](https://github.com/markstock/vic2d) by Mark J. Stock. It
was inspired by the images he has made with it. If you use Vicflow, please
also cite vic2d:

```bibtex
@Misc{vic2d2004,
  author =       {Mark J.~Stock},
  title =        {vic2d:  A command-line two-dimensional fluid simulator using a novel semi-Lagrangian advection technique},
  howpublished = {\url{https://github.com/markstock/vic2d}},
  year =         {2004}
}
```

## License

GPL-3.0-or-later, like vic2d. See [`LICENSE`](https://github.com/petitquentin/vicflow/blob/main/LICENSE).
