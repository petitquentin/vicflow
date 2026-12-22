# Scenes, palettes and recipes

!!! warning "Experimental"
    These modules may still change between minor versions and with them the
    images they make.

## Recipes

[`vicflow.recipes`](../reference/recipes.md) holds complete scenes with
tested parameters. Each recipe returns the arguments of `Simulation`, grid
included, so any of them can be overridden:

```python
from vicflow import Simulation, recipes

scene = recipes.rayleigh_taylor(1024, palette="ink", seed=3)
sim = Simulation(**scene, backend="torch")
sim.run_until(recipes.DURATIONS["rayleigh_taylor"])
```

| Recipe | Scene | Tested to |
|---|---|---|
| [`stripes`][vicflow.recipes.stripes] | hundreds of thin color stripes in a box, overturned by their own buoyancy (bright is light), after Mark J. Stock's run19 and run27 images | t = 6 |
| [`rayleigh_taylor`][vicflow.recipes.rayleigh_taylor] | heavy fluid over light in a channel, painted with horizontal color bands | t = 3 |
| [`turbulence`][vicflow.recipes.turbulence] | decaying turbulence winding horizontal bands of dye into spirals | t = 4 |

Their time step follows the flow (`courant=2`: the fastest fluid moves at
most 2 cells per step), so they are as accurate at 4096 cells as at 256. They
run to a time rather than a number of steps (`DURATIONS`, the time each was
tested to). The [`examples/`](https://github.com/petitquentin/vicflow/tree/main/examples)
scripts render them.

## Building blocks

[`vicflow.scenes`](../reference/scenes.md) has the building blocks of
initial conditions. They return NumPy arrays to combine freely:

- color: `bands`, `stripes`
- density: wavy `interface`s and `layers`, `density_from_luminance`
- vorticity: `vortex`, `dipole`, `shear_layer`, random `turbulence` and
  smooth `noise`
- obstacles and masks: `disk`

Lengths are in domain units and random patterns depend on the seed only, so
a scene starts the same at 256 cells as at 4096, down to the finest detail
the coarse grid can hold. A coarse run is then a quick preview of a fine one
for what the scene placed (vortices, obstacles, a wavy interface of a few
waves), while the flow keeps to large shapes. It does not predict what grows
out of a pattern finer than its cells. A grid never draws such a pattern, so
the coarse run starts from another disturbance: the faint noise that starts
`stripes` is finer than a 256 grid and the plumes of a 256 run are not those
of a 1024 run.

```python
import numpy as np
from vicflow import Grid, Simulation, scenes

grid = Grid(1024, 512, "periodic", "wall")
color = scenes.bands(grid, "dusk", count=10, wavy=0.01, seed=4)
density = scenes.density_from_luminance(color)  # bright colors rise
vorticity = scenes.shear_layer(grid, 0.5, thickness=0.01, seed=4)
sim = Simulation(
    grid, vorticity, viscosity=1e-6, dt=0.005, courant=2.0, density=density, color=color
)
```

## Palettes

[`vicflow.palettes`](../reference/palettes.md) has the color lists the
scenes paint with:

- built-in palettes, listed by `palettes.names()`: ember, dusk, garnet, ink,
  sumi, ocean, earth, pastel, neon
- your own, as hex strings (`["#15161d", "#23356b", ...]`) or RGB triples
- a matplotlib colormap: `Palette.from_matplotlib("magma")`

Colors are interpolated in Oklab, so gradients look even. A
[`Palette`][vicflow.palettes.Palette] maps values in [0, 1] to colors.
[`colorize`][vicflow.palettes.colorize] paints a scalar field with one
(see [Coloring a density afterwards](density-and-color.md#coloring-a-density-afterwards)).

## Scene files

A whole run, from a recipe or from blocks, can also be written as a TOML
[scene file](../scene-files.md) and run by the `vicflow` command.
