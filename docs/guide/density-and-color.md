# Density, buoyancy and color

## Density and buoyancy

A `density` field is carried by the flow, diffuses with `density_diffusivity` and
drives the flow through buoyancy (Boussinesq):

$$
\frac{\mathrm{d}\omega}{\mathrm{d}t} \mathrel{+}= b \left( g_y \frac{\partial \rho}{\partial x} - g_x \frac{\partial \rho}{\partial y} \right)
$$

with $b$ = `buoyancy` (default 1) and $\mathbf{g}$ = `gravity` (default
`(0, -1)`, pointing down): positive density is heavy and sinks.
`density_diffusivity` defaults to the viscosity (a Prandtl number of 1).

The Rayleigh-Taylor instability, heavy fluid over light:

```python
import numpy as np
from vicflow import Grid, Simulation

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

!!! note "vic2d's convention"
    vic2d uses the same formula with gravity `(0, 1)`, so its positive `-t`
    scalar rises, like a temperature. Pass `gravity=(0, 1)` to use vic2d's
    convention. vic2d's `-td` defaults to 1e-3 rather than to the viscosity.

## The limiter

At a sharp interface the M4′ interpolation overshoots and leaves grid-scale
ripples. The default `limiter="scalars"` clips each interpolated value of
the density and the color to the range of the four nodes of its cell, so
sharp interfaces stay within their initial range. The vorticity is left
alone. `"all"` limits the vorticity too, at the price of extra numerical
dissipation. `"none"` is vic2d's behaviour. On a 512×256 Rayleigh-Taylor run,
the density stays within ±1.02 with the limiter, against ±9.5 and visible
striping without. The limiter costs nothing measurable on a GPU.

## Color

`color` is a stack of passive scalars of shape `(channels, nx, ny)`, usually
RGB: carried by the flow and diffused with `color_diffusivity` (default: the
viscosity), in the same advection pass as the density, without acting on
the flow. Any number of channels works, for example one per dye.

## Images

[`vicflow.image`](../reference/image.md) reads and writes PNGs (8 or 16
bits per channel) with y pointing up, like vic2d. With `grid=`, an image of
any size is resampled to the grid's nodes (stretched if its proportions
differ). Without it, the image needs one pixel per node:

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

`write_image` takes a `(channels, nx, ny)` stack or a single `(nx, ny)`
field. `vmin` and `vmax` map a field's values to black and white.

## Coloring a density afterwards

A step that carries only a density, colored when the images are written, is
about twice as fast as one that also carries RGB color (on an NVIDIA RTX 5000
Ada: 3.0 against 6.5 ms at 2048²). In a run that writes many images, writing
them can take more time than the steps. The palette of such a run can change
without running it again. [`palettes.colorize`][vicflow.palettes.colorize]
paints a scalar field with a [palette](recipes.md#palettes):

```python
from vicflow import palettes

rgb = palettes.colorize(sim.density, "ocean", vmin=-1, vmax=1)  # (3, nx, ny)
write_image("frame.png", rgb, bits=16)
```

Pass a fixed `vmin` and `vmax` for an image sequence: by default they are
the field's own minimum and maximum, which change from frame to frame.
