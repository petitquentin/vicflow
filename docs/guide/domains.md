# Domains, walls and obstacles

## Grids

A [`Grid`][vicflow.grid.Grid] is `nx` by `ny` square cells with a boundary
type per axis: `"periodic"` (the default), `"wall"` or `"open"`.

```python
from vicflow import Grid

Grid.square(256)  # periodic box: 256 x 256 nodes
Grid.square(256, "wall")  # a box with walls all round: 257 x 257 nodes
Grid(512, 128, "periodic", "wall")  # a channel, periodic in x: 512 x 129 nodes
Grid(1024, 512, "open", "open")  # a window on an unbounded plane: 1025 x 513 nodes
```

A periodic axis of `n` cells has `n` nodes (node `n` would wrap back onto
node 0). A walled or open axis has `n + 1`, the first and last ones on the
edges. `grid.shape` is the shape of every field. `grid.coords()` returns
the coordinates of the nodes:

```python
x, y = grid.coords()  # arrays of shape grid.shape
h = grid.h  # cell size: 1 / max(nx, ny)
```

## Walls

Walls are fixed, impermeable and no-slip. They create vorticity: at every
step the wall vorticity is set from the slip velocity next to it, then
diffuses into the fluid. A `freestream` component must be zero across walls.
In a channel, a `freestream` along the walls drives a boundary layer on each
of them:

```python
import numpy as np
from vicflow import Simulation

grid = Grid(512, 128, "periodic", "wall")
sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-5, dt=0.002, freestream=(1.0, 0.0))
```

## Open boundaries

An open axis lets the fluid flow in and out: a `freestream` can cross it and
vortices that reach the edge leave the domain. There is no vorticity
outside. Density and color flow in with the values on the edge, so color
bands on the inflow side keep feeding in.

Any axis can be open, the other one periodic, walled or open. Open
boundaries need the default `poisson="fd2"`. `vic2d_mean_flow` is not
available with them. Building the solver for a grid open on both axes takes
about 1 GB of host memory at 2048² and 4 GB at 4096², once (1.7 GB at 4096²
with one open axis).

## Obstacles

`obstacle` is a solid fraction on the nodes: 1 in the solid, 0 in the fluid,
a smoothed edge in between. `vicflow.scenes.disk` makes a round one. The
velocity vanishes in the solid and its surface sheds vorticity. The fluid
slips slightly along obstacles, by about `sqrt(viscosity * dt)`: keep that
below a cell for accurate forces. Replacing `sim.obstacle` between steps
moves it.

[`obstacle_impulse()`][vicflow.solver.Simulation.obstacle_impulse] is the
momentum the obstacle has taken from the fluid since time 0, per unit
density: its change over an interval divided by the interval is the mean
force (drag and lift).

The colors in a solid do not move: a stone keeps the colors it started with.
Paint put into the starting colors does not stay either, since the flow next
to the edge carries some of it off into the wake. To give stones a color of
their own, paint them on the images after the run: an image of the field
`obstacle` (`[[images]]` with `field = "obstacle"` in a scene file) is the
mask. [`examples/galets.py`](https://github.com/petitquentin/vicflow/tree/main/examples/galets.py)
does it for the round stones of `examples/painters.py`'s `pebbles`, shaded
as low domes with a soft shadow.

## A cylinder wake

A von Kármán vortex street behind a cylinder, in a uniform stream:

```python
import numpy as np
from vicflow import Grid, Simulation, scenes

grid = Grid(1024, 512, "open", "open")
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
p1 = sim.obstacle_impulse()
sim.run_until(8.0)
p2 = sim.obstacle_impulse()
drag, lift = p2[0] - p1[0], p2[1] - p1[1]  # mean force over t = 7..8
```

[`validation/cylinder_wake.py`](https://github.com/petitquentin/vicflow/tree/main/validation/cylinder_wake.py)
measures the shedding frequency and the drag at Re = 140: a Strouhal number
of 0.179 and a drag coefficient of 1.35 at 51 cells per diameter, 0.182 and
1.33 at 102, against 0.181 and 1.33-1.35 in the literature.
