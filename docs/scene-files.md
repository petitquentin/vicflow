# Scene files and the `vicflow` command

*Experimental: the format may still change between minor versions. Files
say which version they follow (`vicflow = 1`, the default). Later versions
of Vicflow will read older files.*

A scene file is a [TOML](https://toml.io) file that describes a whole run:
the initial fields, the parameters, what is added during the run and what
to write. `examples/scenes/` has a few to start from.

```bash
vicflow run scene.toml                 # into runs/<scene>-<date>-<time>/
vicflow run scene.toml --n 256         # the same scene at 256 cells: a quick look
vicflow run scene.toml --set simulation.viscosity=1e-7 --set recipe.palette=ink
vicflow run scene.toml --until 1       # a shorter run, its frames as far apart as in the file
vicflow resume runs/scene-20261209-143012 --until 8
vicflow render runs/scene-20261209-143012 --field density --palette ocean --bits 16
vicflow preview scene.toml             # live, stirred with the mouse (needs vicflow[preview])
vicflow check scene.toml               # print the scene with every default filled in
vicflow list                           # recipes, palettes, kinds of block
```

`python -m vicflow` works too. A mistake in a scene file is reported in one
line that says where, before anything is written. From Python, `vicflow.scenefile.Scene` reads
a scene and builds its simulation. `vicflow.runs.Run` runs it into a
directory:

```python
from vicflow.scenefile import Scene

scene = Scene.from_file("stripes.toml", n=256, overrides=["recipe.palette=dusk"])
sim = scene.simulation(backend="torch")  # sources and particles included
sim.run_until(1.0, callback=scene.release())  # the particles' release schedule, or None
```

A scene file can run Python code (`python =`, `function =`): only run the
scene files you trust.

## Resolution and seeds

`n` is the number of cells along the longer side of the domain (1024 by
default, `--n` changes it). Lengths are in domain units (the longer side is
1). Random patterns depend on the seed only, so `n` changes the
resolution and nothing else, except that a grid leaves out the details of a
pattern finer than its cells. Values given in cell sizes, like
`viscosity = "2e-3 h"`, scale with it.

`seed` (an integer) seeds everything random in the scene: each block and
source derives its own stream from it, so adding a block does not change the
others. Without a seed, one is drawn and recorded in the run's `scene.json`.

## What to simulate

A recipe, a grid with blocks or both (blocks replace the recipe's
fields).

### `[recipe]`

```toml
[recipe]
name = "stripes"        # stripes, rayleigh_taylor or turbulence (vicflow.recipes)
palette = "dusk"        # any other key is an argument of the recipe
```

or your own, a Python function `build(n, *, seed, **options)` that returns
the arguments of `Simulation` like a recipe does (a `seed` argument is a
NumPy `SeedSequence`):

```toml
[recipe]
python = "my_scene.py:build"    # relative to the scene file
width = 0.02                    # passed to build()
```

A built-in recipe sets `[run] until` to the time it was tested to.

### `[grid]` (without a recipe)

```toml
[grid]
aspect = 2.0        # width over height (default 1), below 1 taller than wide
x = "periodic"      # periodic (default), wall or open
y = "wall"
```

### `[simulation]`

Any of `Simulation`'s parameters: `viscosity`, `dt`, `density_diffusivity`,
`color_diffusivity`, `buoyancy`, `gravity`, `freestream`, `poisson`,
`time_order`, `vic2d_mean_flow`, `limiter`, `courant`,
`check_finite_every`. `viscosity`, `dt`, `density_diffusivity` and
`color_diffusivity` may be given in cell sizes (`"2e-3 h"`, `"0.5 h"`).
`diffusivity`, the name of `density_diffusivity` before Vicflow 1.0, is
still read.
Without a recipe, the defaults are the recipes': `viscosity = "1e-3 h"`,
`dt = 0.005` (the largest step) and `courant = 2`. A scene file always
uses [adaptive steps](guide/time-stepping.md#adaptive-steps): `courant`
must be a positive number. Fixed steps are for the Python API
(`courant=None`, its default).

### Fields: `[vorticity]`, `[density]`, `[color]`, `[obstacle]`

A field is one block (a table) or a list of blocks (`[[density]]` repeated)
added together, the first on zero. Each block has a `kind` and that kind's
arguments (`vicflow list` shows them all), plus:

| key | default | |
|---|---|---|
| `factor`, `offset` | 1, 0 | the block's value times `factor` plus `offset` |
| `op` | `"add"` | `"multiply"` multiplies what the blocks before made |
| `color` | | a color (`"#e05020"` or `[r, g, b]`) that turns a scalar block into an RGB one |
| `seed` | derived | an explicit seed for this block |

| kind | arguments | |
|---|---|---|
| `constant` | `value` (1) | a uniform field |
| `noise` | `scale` | smooth noise, features `scale` across, standard deviation ~1 |
| `turbulence` | `wavenumber` (6), `speed` (0.3) | random eddies |
| `vortex` | `center`, `radius`, `strength`, `core` (0.8) | a round patch of vorticity |
| `dipole` | `center`, `radius`, `strength`, `angle` (0), `separation` | two opposite vortices |
| `shear_layer` | `height`, `speed`, `thickness`, `wavy`, `modes` | a horizontal shear layer |
| `disk` | `center`, `radius`, `edge` | 1 inside, 0 outside (an obstacle, a mask, a drop of dye) |
| `interface` | `position`, `thickness`, `amplitude` (0), `modes`, `axis` (1) | `tanh` across a wavy line: -1 below, +1 above |
| `layers` | `count`, `values` (-1 to 1), `edges`, `axis`, `wavy`, `modes` | stacked layers with the given values |
| `bands` | `palette`, `count`, `edges`, `axis`, `wavy`, `modes` | flat color bands (RGB) |
| `stripes` | `palette`, `width`, `jitter`, `axis` | thin color stripes (RGB) |
| `image` | `path`, `vmin` (0), `vmax` (1) | a PNG resampled to the grid: its colors in `[color]`, its brightness elsewhere |
| `luminance` | `contrast` (4) | in `[density]`: light where the color is bright (`scenes.density_from_luminance`) |
| `python` | `function = "file.py:f"`, its own arguments | `f(grid, *, seed, **arguments)`, an array on the grid's nodes |

The arguments are those of the functions of `vicflow.scenes`, in domain
units. A color field made only of scalar blocks has one channel (a single
dye).

```toml
[[color]]
kind = "bands"
palette = "ink"
count = 12

[[color]]           # a grain the flow stretches into filaments
kind = "noise"
scale = 0.004
factor = 0.06
offset = 1.0
op = "multiply"

[[vorticity]]
kind = "vortex"
center = [0.3, 0.5]
radius = 0.05
strength = 40.0
```

### `[[sources]]`

What is added during the run (`vicflow.sources`). `start` and `end` bound
each in time.

```toml
[[sources]]
kind = "rate"           # a field added at a rate, per unit time
field = "color"         # vorticity, density or color
start = 0.5
end = 2.0
rate = { kind = "disk", center = [0.5, 0.1], radius = 0.03, color = "#ff8000" }

[[sources]]
kind = "noise"          # random forcing: amplitude, field (vorticity), seed
amplitude = 2.0

[[sources]]
kind = "impulse"        # a field added at once, at time `at`
field = "vorticity"
at = 1.0
amount = { kind = "dipole", center = [0.5, 0.5], radius = 0.04, strength = 60.0 }

[[sources]]
kind = "relax"          # pulled towards `target` at `rate`, optionally only `where`
field = "density"
target = { kind = "constant", value = 1.0 }
rate = 5.0
where = { kind = "disk", center = [0.5, 0.9], radius = 0.05 }

[[sources]]
kind = "suppress"       # damps strong vorticity: coefficient
coefficient = 1e-4
```

`rate`, `amount`, `target` and `where` are fields, written as blocks.

### `[particles]` and `[trails]`

```toml
[particles]
count = 200000          # placed at random, uniformly ...
where = { kind = "disk", center = [0.5, 0.5], radius = 0.2 }   # ... or with these weights
tau = 0.02              # tau, settling, speed, mass: as vicflow.particles.Particles
palette = "ember"       # colored along the palette by position (by = "y", the default, or "x"),
                        # or color = "#ffffff", or colors_from = "field" (the color under them)
                        # or colors_from = "photo.png" (random pixels)
release = { times = [0, 1, 3], counts = [0, 50000, 50000] }   # a count on a schedule

[trails]                # their paths, drawn into a fading image (the "trails" field)
fade = 30.0             # draws to fade by 1/e (100)
draws = 10              # draws per frame (10)
blur = 0.0
background = 0.0        # a number or a color
obstacle_shade = 1.0
strength = 1.0
speed_power = 1.0
```

## What to write

### `[run]`

```toml
[run]
until = 6.0             # the time to run to
frames = 120            # frames evenly spaced in time (100), or interval = 0.05
backend = "auto"        # auto (torch if installed), torch or numpy
device = "cuda:1"       # optional
dtype = "float32"       # optional
checkpoint_every = 10   # frames between checkpoints (0: only at the end)
keep_checkpoints = false  # true keeps one per checkpoint, not only the latest
```

### `[[images]]`

```toml
[[images]]
field = "color"         # color, density, vorticity, speed, obstacle or trails
name = "color"          # the folder and file names (default: the field)
bits = 16               # 8 (default) or 16
palette = "ocean"       # scalar fields (default: gray, and blue-white-red for the vorticity)
vmin = -1.0             # the range (defaults: [0, 1] for color, obstacle and trails, [-1, 1] for density)
vmax = 1.0
every = 1               # every how many frames
downsample = 1          # averages k x k nodes into a pixel
```

Without `vmin` and `vmax`, the vorticity's range is `[-m, m]` and the
speed's `[0, m]`, `m` the largest magnitude seen so far in the run (so the
range only grows). Without `[[images]]`, the scene writes its trails or else
its color, density or vorticity.

### `[raw]`

```toml
[raw]
fields = ["color", "density"]   # default: the fields of the images
dtype = "float32"               # or "float16": half the size
every = 1
```

The fields of each frame, as `raw/frame_00000.npz` (one array per field,
plus `time`, `step` and `frame`). `vicflow render RUN` draws images again from
them, with the run's `[[images]]`, those of another scene file (`--scene`)
or one given on the command line (`--field`, `--palette`, `--vmin`,
`--vmax`, `--bits`, `--downsample`, `--name`). Raw fields are large (a 4096²
RGB color field is 200 MB per frame in float32): keep the ones you will
render again.

### `[preview]`

```toml
[preview]
n = 512                 # the preview's resolution (default: n, at most 512)
image = "color"         # the [[images]] shown first
brush_radius = 0.03
brush_color = "#ffffff" # the paint
brush_density = 1.0     # optional: paint this density too (heavy paint sinks)
brush_colors = ["#8e3b24", "#23356b"]  # optional: the colors `c` goes through
spin = 50.0             # vorticity per unit time of the spin brush
max_speed = 2.0         # the push brush's top speed
```

`vicflow preview scene.toml` runs the scene in a window. The mouse pushes the
fluid along a drag (push brush), paints the brush color (dye brush) or spins
up a vortex while held (spin brush, the right button spins the other way).

| key | |
|---|---|
| `p`, space | pause / go on (paused, the brush still works) |
| `.` | one step |
| `+` / `-` | faster / slower: more steps between two images or slow motion |
| `1` `2` `3` | push, dye, spin brush (`m`: the next one) |
| `[` / `]` | smaller / larger brush |
| `c` | next paint color: `brush_colors` or `brush_color` then the scene's palette |
| `n` / `b` | next / previous image |
| `z` | stop the flow (vorticity set to zero, the paint stays) |
| `r` | restart from time 0 |
| `s` | save the image shown (a PNG at the simulation's resolution) |
| `h` | show the keys in the window |
| `q`, esc | quit |

Nothing the brush does is recorded in the scene.

## The run directory

```
runs/stripes-20261209-143012/
    scene.toml        the scene file, as written
    scene.json        the scene with every default filled in, seed included:
                      itself a scene file (`vicflow run scene.json` runs it again)
    inputs/           copies of the files the scene reads: images, and Python files
                      with the other .py files of their folder (the modules they import;
                      not subfolders: packages are still imported from where they are)
    run.json          provenance: vicflow, Python, NumPy and torch versions, the
                      git commit when run from a source tree, platform, backend,
                      device, GPU, fused kernel, command line, start and end of
                      each session, status (finished, diverged, interrupted)
    stats.csv         per frame: time, steps, dt, max speed, max vorticity,
                      kinetic energy, particles, wall-clock seconds
    images/<name>/    <name>_00000.png, ...
    raw/              frame_00000.npz, ... (with [raw])
    checkpoints/      frame_00040/: state.npz, trails.npy (with trails), checkpoint.json
```

Checkpoints are written at frame times, each into a folder of its own that
appears whole or not at all: an interruption while writing one leaves the
previous one. `vicflow resume DIR` goes on from the
last one, to the run's end or to `--until`. The end of a run started with
`vicflow run --until` is that time: to go on to the end of the scene, give
it again (`vicflow resume DIR --until 8`). With nothing left to run,
`resume` says so. On the same machine, the result
is the same as a run that never stopped, bit for bit (except the trails on a
GPU, whose atomic sums vary in their last bits from run to run). After a
blow-up or Ctrl-C, `run.json` says so and the last checkpoint stays.
