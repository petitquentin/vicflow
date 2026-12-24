# Changelog

All notable changes to vicflow are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/): since 1.0, breaking the stable
API or changing the default results takes a new major version (see
[Compatibility](https://petitquentin.github.io/vicflow/compatibility/));
before 1.0, minor versions could.

## [Unreleased]

### Added
- `examples/galets.py` paints the stones of a run on its images after the
  run, with `examples/painters.py` (`pebbles`, `band`, `stone_rgba`): paint
  put into the starting colors leaks into the wakes.

### Fixed
- `vicflow render RUN --downsample K` without `--field` was silently
  ignored: it is now an error, like `--palette`, `--vmin`, `--vmax`,
  `--bits` and `--name` without `--field`.

## [1.0.0] - 2026-12-19

The first stable version: the API of 1.0.0rc1, unchanged. From now on,
breaking the stable API (`Grid`, `Simulation`, `SimulationDiverged`,
`vicflow.image`, the file format of `Simulation.save` and the source
protocol) or changing the default results takes a new major version; see
[Compatibility](https://petitquentin.github.io/vicflow/compatibility/).
Scenes, palettes, recipes, sources, particles, scene files and the `vicflow`
command stay experimental. The changes since 0.5.1 are those below and those
of [1.0.0rc1](https://github.com/petitquentin/vicflow/blob/v1.0.0/CHANGELOG.md#100rc1---2026-12-18).

### Changed
- `vicflow resume` on a run with nothing left to run (for instance one
  started with `vicflow run --until 1`: 1 became the run's end) now says so,
  with the command that runs further and a link to the documentation,
  instead of ending silently, and changes nothing in the run directory.
- The source distribution is a pax tar, as PyPI will require (built with
  `uv_build` 0.14; it was a GNU tar). Its files are the same.

## [1.0.0rc1] - 2026-12-18

The release candidate for 1.0: the API frozen in 0.5.0 (see "Migrating to
1.0" there), now marked stable. 1.0.0 will be the same unless using it
shows a problem.

### Changed
- Development status: production/stable (was beta).
- `recipes.stripes` uses the `dusk` palette by default (was `ember`), and the
  example scene `examples/scenes/stripes.toml` uses `dusk` and seed 3. The
  density follows the colors' lightness, so the default flow changes too, not
  only its colors.
- `Simulation(vic2d_mean_flow=...)` is experimental: it may change in a
  minor version, also after 1.0.
- The page "Replaying a vic2d run" is now "Vicflow and vic2d": what Vicflow
  takes from vic2d, how to use vic2d's conventions (runs stay close to
  vic2d's, not identical bit for bit), and how the two differ.

### Added
- A DOI on Zenodo, 10.5281/zenodo.25234167, for every final version (pre-releases
  are not archived; README badge, citing page, `CITATION.cff`).
- A gallery in the documentation: large runs, and the example scenes with the
  command that renders each (`examples/gallery.py` renders them all). An image
  at the top of the README and of the documentation's home page.

## [0.5.1] - 2026-12-15

Citation metadata, so that each release is archived on Zenodo with a DOI.

### Added
- `CITATION.cff`: citation metadata, shown by GitHub ("Cite this repository")
  and read by Zenodo, which archives each GitHub release with a DOI.

### Changed
- The documentation writes the project's name Vicflow (the package, the
  module and the command stay `vicflow`).

## [0.5.0] - 2026-12-14

The API that 1.0 will freeze, reviewed: a few names and behaviours change
now so that they need not change later. See "Migrating to 1.0" below.

### Migrating to 1.0
- `Simulation(diffusivity=...)` and `sim.diffusivity` are now
  `density_diffusivity` (save files and scene files keep reading the old
  name).
- `sim.backend` is the name of the backend, `"numpy"` or `"torch"`, instead
  of an internal object. Use `sim.device`, `sim.dtype` and `sim.fused_kernel`
  (the name of the fused kernel in use, or None) instead of
  `sim.backend.device`, `sim.backend.dtype` and
  `sim.backend.fused_kernel_name`, `Simulation(fused_kernel=False)` instead
  of `sim.backend.use_fused_kernel = False`, and `sim.asarray(a)` to put an
  array on the simulation's device (for sources).
- `grid`, `poisson`, `time_order`, `limiter`, `vic2d_mean_flow`, `time`,
  `step_count` and `last_dt` are read-only. `dt`, `courant`, `viscosity`,
  `density_diffusivity`, `color_diffusivity`, `buoyancy`, `gravity`,
  `freestream`, `sources` and `check_finite_every` may still change between
  steps, and each assignment is now checked like the constructor's argument.
- `vicflow.image`: `bits`, `vmin` and `vmax` are keyword-only
  (`write_image(path, f, bits=16)`, `read_image(path, vmin=-1, vmax=1)`).
- `SimulationDiverged.fields` names the particle arrays as save files do:
  `"particle_position"`, `"particle_velocity"`, `"particle_feedback"`.
- `buoyancy=` and `gravity=` without a density field (or, for `gravity`,
  particles) are refused whatever their value; they default to None, which
  means 1 and `(0, -1)` as before. Scene files that give gravity's default
  value without a density still load (it is dropped).
- `Grid` sizes must be integers (`Grid(256.0, 256)` used to make a broken
  grid).
- Fields with NaNs, infinities or complex values, and negative viscosities
  or diffusivities, are refused when given, instead of blowing up later.

### Added
- `vicflow.Source`, the protocol of sources (its `impulsive` attribute
  included), and the type aliases `Array`, `ArrayLike`, `DTypeLike`,
  `Boundary`, `Limiter`, `PoissonScheme` and `BackendName`, all exported from
  `vicflow`. The package ships type information (`py.typed`); the frozen API
  is type-checked with pyright in CI.
- `Simulation.__repr__`; `run(n)` returns the number of steps, like
  `run_until`; changing `sim.freestream` recomputes the velocity at once.
- `vicflow.particles` is imported with `vicflow`, like the other experimental
  modules.
- The save file policy is documented (what may change within a format
  version), and a file written by 0.4.0 in format 2 is tested to load.
- Python 3.14 is tested in CI and listed as supported.
- With a fixed `dt`, a run warns (once, at its finiteness checks) when the
  fastest fluid moves more than 4 cells per step: beyond that, a run can
  gain energy and blow up with finite fields, which the checks did not
  catch (a Rayleigh-Taylor scene with sharp density layers did; vic2d does
  the same). The advice is `courant=3`; the time-stepping guide explains it.
- A documentation site, https://petitquentin.github.io/vicflow/ (MkDocs with
  Material, API reference generated from the docstrings), built in CI and
  published to GitHub Pages from `main`.

### Changed
- On NumPy, `sim.u` and `sim.v` are read-only arrays (they could be changed
  in place, silently corrupting the run). An array read from a simulation is
  not changed by later steps: documented and tested.
- The advice of `SimulationDiverged` fits the run's settings (it no longer
  suggests `time_order=2` to a run that uses it).
- Docstrings for the whole frozen API (`max_speed` includes the freestream).
- The Triton kernel asks for fused multiply-add explicitly. Triton 3.10 turns
  it off by default, which would have changed results and speed; Triton 3.9
  no longer warns about it.

### Changed results
- Density and color diffuse at walls with a mirror image beyond the wall,
  `2 (f[1] - f[0])`, instead of vic2d's one-sided stencil, which could push a
  wall value out of the field's range (a density drifted 1 % beyond its
  extremes at a wall over a few thousand steps) and did not conserve the
  field. Runs with walls and a density or color diffusivity change slightly
  next to the walls. The vorticity keeps vic2d's stencil.

## [0.4.0] - 2026-12-09

Scenes beyond the periodic box and a way to run them without writing Python:
open boundaries, obstacles, particles and trails (one-way or two-way
coupled), and scene files with the `vicflow` command, run directories and a
live preview. Recipes now take an adaptive time step.

### Added
- Scene files and the `vicflow` command (experimental): a run described in
  TOML (`vicflow.scenefile`, format in `docs/scene-files.md`), from a recipe,
  from blocks (the functions of `vicflow.scenes`, PNG images, Python
  functions) or both, with sources, particles and trails; `--n` changes the
  resolution only, `--set key=value` any key. `vicflow run` writes a run
  directory (`vicflow.runs`): the scene with every default filled in, copies
  of its inputs, provenance (versions, git commit, device, command),
  per-frame statistics, images, optional raw fields (float32 or float16) and
  checkpoints at frame times. `vicflow resume` goes on from the last
  checkpoint (bit for bit, also to a later time), `vicflow render` draws the
  images again from the raw fields, `vicflow preview` runs a scene live in a
  matplotlib window, stirred and painted with the mouse
  (`vicflow.preview.Brush`, a source; `pip install "vicflow[preview]"`),
  `vicflow check` and `vicflow list`. Examples in `examples/scenes/`.
- Open boundaries: `Grid(..., x_boundary="open")` (`n + 1` nodes, like
  walls). The domain is a window on an unbounded plane: the Poisson solve
  is free-space (the lattice Green's function of the 5-point Laplacian,
  by FFT on a zero-padded grid), exact for the discrete system, with any
  combination of open, periodic and walled axes. A `freestream` may cross
  open edges; there is no vorticity outside, density and color flow in
  with their edge values, and what flows out leaves. `Grid.open`,
  `Grid.bounded` and `Grid.boundaries`.
- Obstacles: `Simulation(obstacle=chi)`, a solid fraction on the nodes, by
  Brinkman penalization (one correction per step, no extra Poisson solve);
  `sim.obstacle` can be replaced between steps; `sim.obstacle_impulse()`, the
  momentum taken from the fluid, gives the mean drag and lift between two
  times. `scenes.disk` makes a round obstacle with a smoothed edge.
- `validation/cylinder_wake.py`: flow past a cylinder at Re = 140 (Strouhal
  number and drag against the literature).
- Particles (`vicflow.particles`, experimental): `Particles` (tracers, or
  heavy particles with a response time `tau` and a `settling` speed, with
  optional colors), carried by `Simulation(particles=...)`: Heun's method
  with the velocity at both ends of a step, the drag integrated exactly.
  They wrap, bounce off walls, leave through open edges and rest on
  obstacles; `gravity` (their settling direction) no longer needs a density
  field when there are particles. `Trails` draws
  their paths into a fading image (vic2d's `-pa`, `-pb`, `-pf`, `-pd`,
  `-pnx`/`-pny`), `uniform` and `inside` place them. Fused Metal and Triton
  kernels sample the velocity at the particles. vic2d's other particle
  options: a `speed` per particle (`-ps`), `Trails(blur=)` (`-pid`) and
  `Trails(obstacle_shade=)` (`-mcm`), `colors_from` (`-cl`, `-ca`), and the
  `Release` callback, a particle count on a schedule (`-pa`, `-pr`).
  Particles with a `mass` act on the flow (two-way coupling, which vic2d
  does not have): the fluid takes the opposite of their drag, spread with
  the transpose of the interpolation (momentum kept exactly), summed in
  fixed point on GPUs so that runs repeat. `examples/sediment.py`.
- Save files: format 2, written only when a run has an obstacle, an open
  axis or particles (format 1 otherwise, which older versions read).

### Changed
- Recipes take an adaptive time step, `courant=recipes.COURANT` (2 cells per
  step), with their former fixed `dt` as the largest step. Results at 256
  and 1024 cells barely change; finer grids take more, shorter steps (1.5 to
  4.4 times as many at 2048), and no longer move fluid up to 20 cells per
  step at 8192. Run them to a time: `sim.run_until(recipes.DURATIONS[name])`.
  The examples now step with `Simulation.frames`.

## [0.3.0] - 2026-12-06

Long runs and live effects: saving and resuming, blow-up detection, sources
added during a run, callbacks and evenly spaced frames, plus `colorize` and
images of any size. A run that blows up now stops with an error.

### Added
- `Simulation.save(path)` and `Simulation.load(path, backend=, device=,
  dtype=)`: the whole state in an `.npz` file with a versioned JSON header.
  By default a file resumes where it ran (backend, device, dtype, fused
  kernel), and continues there bit for bit. Saves are atomic (written under
  a temporary name, flushed to disk, then renamed) and refuse a state that
  is not finite. Later versions read the files of earlier ones.
- `vicflow.SimulationDiverged` (a `FloatingPointError`): raised when a field
  has NaNs or infinities, with the step, the time, the fields and the last
  step known to be finite. `Simulation(check_finite_every=100)` sets how often
  the fields are checked (`None` turns it off); `Simulation.check_finite()`
  checks them at once.
- Sources: `Simulation(sources=[...])` and `sim.sources`, callables
  `source(sim, dt)` returning the change they make to the vorticity, density
  or color over a step. They enter the step with the buoyancy (first order
  in time, no extra Poisson solve); after an `impulsive` change of the
  vorticity, the next step does not extrapolate the velocity across it.
  `vicflow.sources` (experimental) has `Rate`, `Impulse`, `Noise`, `Suppress`
  and `Relax`, covering vic2d's `-qf`, `-va` (without its `-vas` ramp), `-vr`
  and `-cr`. Sources are not saved; `Simulation.load(path, sources=[...])`
  takes them again, and the file records their `repr`.
- `run(steps, callback=, every=)` and `run_until(time, callback=, every=)`
  call `callback(sim)` when the step count reaches a multiple of `every`.
- `Simulation.frames(interval, until=None, callback=, every=)` steps to every
  multiple of `interval` and yields its number: images evenly spaced in time,
  numbered from time 0 (a resumed run goes on with the next numbers).
- `palettes.colorize(field, palette, vmin, vmax)` paints a scalar field
  (density, vorticity) with a palette, as an RGB field ready for
  `write_image`. Experimental, like the rest of `vicflow.palettes`.
- `image.resample(field, grid)` resamples a field or an image of any size to
  the nodes of a grid, and `read_image` / `read_color` take `grid=` to do it
  on reading: a photo or a painting can start a run without being resized
  first. Linear interpolation when enlarging, an average when shrinking (no
  moiré), never outside the range of the image.

### Changed

- `run_until` takes a single step when the time left is a step to within
  rounding (10 steps of 0.01 do not sum to 0.1 exactly): it took two half
  steps there, one more step than planned.
- A run that blows up now stops with `SimulationDiverged` within 100 steps
  (`check_finite_every`), instead of carrying on with NaNs. With `courant`,
  the error raised at once is now `SimulationDiverged` (still a
  `FloatingPointError`).
- `read_image` and `read_color` keep the pixels in their integer type until
  the end: reading a PNG peaks at about the size of the float64 result,
  instead of 3.7 times that.
- `write_image` keeps float64 torch tensors in float64 (they were converted
  to float32 first).

### Fixed

- `read_image` and `read_color` close the PNG file (it was left to the
  garbage collector, with a `ResourceWarning`).

## [0.2.0] - 2026-12-04

Adaptive time step and experimental presets (palettes, scene building
blocks, recipes). Results with a fixed time step are unchanged.

### Added

- Adaptive time step: `Simulation(courant=...)` shortens each step so that
  the fastest fluid moves at most `courant` cells, `dt` being the largest
  step. The maximum speed is extrapolated in time to the end of the step,
  and the step grows by at most 1.4× per step. Reads the maximum speed back from the
  device at every step (+0.3 to 1.1 ms per step on an Apple M5).
- `Simulation.step(dt)` takes one step of a given size; `last_dt` is the
  size of the last step.
- `Simulation.run_until(time)` lands exactly on `time`, shortening the last
  one or two steps.
- Presets, experimental (they may change between minor versions, and with them
  the images they make):
  - `vicflow.palettes`: `Palette`, a list of colors interpolated in Oklab (or
    sRGB), and nine built-in palettes (`palettes.names()`); matplotlib
    colormaps through `Palette.from_matplotlib`.
  - `vicflow.scenes`: building blocks for initial fields, `bands`, `stripes`,
    `layers`, `interface`, `noise`, `turbulence`, `vortex`, `dipole`,
    `shear_layer`, `density_from_luminance`. Random patterns depend on the
    seed only, not on the resolution.
  - `vicflow.recipes`: complete scenes (`stripes`, `rayleigh_taylor`,
    `turbulence`) as the arguments of `Simulation`, and the time each was
    tested to (`DURATIONS`).
- `examples/`: one script per recipe.

### Changed

- `time_order=2` extrapolates the velocity with the actual ratio of the
  current to the previous step, so it stays second order with variable steps.
  Results with a fixed step are unchanged. A step shorter than a quarter of
  the planned one does not become the reference of the extrapolation (its
  velocity change is mostly round-off), and a step more than 4 times longer
  than the time since the reference velocity freezes the velocity instead.
- `dt <= 0` is rejected.

## [0.1.0] - 2026-12-03

First release.

### Solver

- 2D vortex-in-cell scheme of Mark J. Stock's vic2d: explicit diffusion,
  semi-Lagrangian advection (RK4 backtrace, 4th-order M4′ interpolation), FFT
  Poisson solve, either vic2d's second-order finite differences (`poisson="fd2"`,
  default) or spectral (`"spectral"`).
- Each axis periodic or bounded by no-slip walls; wall vorticity created from
  the slip velocity at every step. Uniform freestream along periodic axes.
- Density with Boussinesq buoyancy (`density`, `diffusivity`, `buoyancy`,
  `gravity`).
- Any number of passive color channels (`color`, `color_diffusivity`),
  advected in the same pass as the vorticity and density.
- `time_order=2` (default): velocity extrapolated in time during the
  backtrace, which keeps the kinetic energy from drifting at large time steps
  and stays stable next to walls. `time_order=1` is vic2d's frozen velocity.
- `limiter="scalars"` (default): M4′ interpolation of density and color
  clipped to the range of the surrounding nodes, so they cannot overshoot.
  `"all"` also limits the vorticity, `"none"` matches vic2d.

### Backends

- NumPy (default, float64): reference implementation, CPU only.
- PyTorch (`backend="torch"`, float32 by default) on CUDA, Apple Silicon (MPS)
  and CPU, installed with `pip install "vicflow[torch]"`. On GPUs, the
  advection runs as one fused kernel (Triton on CUDA, Metal on Apple Silicon),
  checked against plain PyTorch at start-up. ROCm is untested.

### API

- Public API: `Grid`, `Simulation` and `vicflow.image`. Other modules are
  internal.
- `Simulation.vorticity`, `density` and `color` can be replaced between steps;
  assigning the vorticity recomputes the velocity. `u` and `v` are read-only.
- `vicflow.image`: read and write 8/16-bit PNG images (gray, gray + alpha, RGB,
  RGBA), with y pointing up like the fields.
- Fields have shape `(nx, ny)`, indexed `[ix, iy]` with y up, like vic2d.

### Validation

- Compared in the tests with reference runs of vic2d (shear layer, elliptical
  vortex, Rayleigh-Taylor with and without color, channels between walls).
  The README shows how to replay a vic2d run with its conventions.

[Unreleased]: https://github.com/petitquentin/vicflow/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/petitquentin/vicflow/compare/v1.0.0rc1...v1.0.0
[1.0.0rc1]: https://github.com/petitquentin/vicflow/compare/v0.5.1...v1.0.0rc1
[0.5.1]: https://github.com/petitquentin/vicflow/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/petitquentin/vicflow/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/petitquentin/vicflow/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/petitquentin/vicflow/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/petitquentin/vicflow/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/petitquentin/vicflow/releases/tag/v0.1.0
