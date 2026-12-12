# First simulation

## A periodic box

A [`Grid`][vicflow.grid.Grid] sets the resolution and the boundaries, and a
[`Simulation`][vicflow.solver.Simulation] holds the fields and steps them in
time. The flow starts from a vorticity field:

```python
import numpy as np
from vicflow import Grid, Simulation

grid = Grid.square(256)  # 256 x 256 cells, periodic in x and y
x, y = grid.coords()  # node coordinates, each of shape (256, 256)
vorticity = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)

sim = Simulation(grid, vorticity, viscosity=1e-4, dt=0.01)
sim.run(100)  # 100 steps
print(sim.time, sim.kinetic_energy())
```

`viscosity` and `dt` are the only required parameters. The domain's longer
side has length 1, so `viscosity` is the inverse of the Reynolds number of a
flow of unit speed across the domain.

## Looking at a field

Fields have shape `(nx, ny)` and are indexed `[ix, iy]`, with y pointing up,
like vic2d. Images and matplotlib put rows (y) first and y down, so plot a
field transposed:

```python
import matplotlib.pyplot as plt

plt.imshow(sim.vorticity.T, origin="lower", cmap="RdBu_r")
plt.show()
```

`vicflow.image` writes PNGs with the same convention, no transposing needed:

```python
from vicflow.image import write_image
from vicflow import palettes

rgb = palettes.colorize(sim.vorticity, "ocean")  # (3, nx, ny), values in [0, 1]
write_image("vorticity.png", rgb, bits=16)
```

## Changing a field mid-run

The fields are properties. Assigning one replaces it, and assigning the
vorticity recomputes the velocity:

```python
extra = np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.01)
sim.vorticity = sim.vorticity + 50 * extra  # a vortex in the middle
```

Changing a field in place (`sim.vorticity[...] += ...`) does not update the
velocity: always assign the whole field. The velocity components `sim.u` and
`sim.v` are read-only.

## Something that looks like art

The [recipes](../guide/recipes.md) are complete scenes with tested
parameters. Each returns the arguments of `Simulation`, grid included:

```python
from vicflow import Simulation, recipes
from vicflow.image import write_image

scene = recipes.rayleigh_taylor(512, palette="ink", seed=3)
sim = Simulation(**scene)  # add backend="torch" on a GPU
for k in sim.frames(0.1, until=recipes.DURATIONS["rayleigh_taylor"]):
    write_image(f"rt{k:03d}.png", sim.color, bits=16)
```

[`frames`][vicflow.solver.Simulation.frames] steps to every multiple of the
interval and yields the frame number: the images of an animation, evenly
spaced in time even when the time step adapts to the flow.

## Next

- The [user guide](../guide/method.md) explains the method and every option.
- [Scene files](../scene-files.md) describe a whole run in TOML, run by the
  `vicflow` command.
- [Running on a GPU](../guide/gpu.md): pass `backend="torch"`.
