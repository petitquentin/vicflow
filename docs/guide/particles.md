# Particles and trails

!!! warning "Experimental"
    `vicflow.particles` may still change between minor versions.

[`vicflow.particles`](../reference/particles.md) adds particles carried by the
flow, and the trails they draw, after vic2d's.

## Kinds of particles

- **Tracers** (`tau=0`, the default) follow the fluid exactly.
- **Heavy particles** relax towards the fluid velocity over their response
  time `tau`, so they lag behind turns and are flung out of vortices.
- **Settling particles** (`settling`) also fall along `gravity`, which may be
  set without a density field then.
- `speed` makes particles move faster or slower than the flow (vic2d's `-ps`).

They bounce off walls, wrap around periodic edges, leave through open ones
and come to rest on obstacles. They move at the end of each step, with the
velocity at its start and at its end: second order in time.

## Trails

A [`Trails`][vicflow.particles.Trails] image fades a little at each
[`draw()`][vicflow.particles.Trails.draw] and takes each particle's color
along the path it travelled since:

```python
from vicflow import Simulation, palettes, recipes
from vicflow.image import write_image
from vicflow.particles import Particles, Trails, uniform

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

One `Trails` draws a simulation's particles at a time. It starts from where
they are when it is created ([`reset()`][vicflow.particles.Trails.reset]
starts again). `Trails(blur=)` blurs the trails a little at each draw
(vic2d's `-pid`) and `Trails(obstacle_shade=)` darkens them in obstacles
(`-mcm`).

## Placing and changing particles

- [`uniform(grid, count)`][vicflow.particles.uniform] spreads particles
  uniformly over the domain, and
  [`inside(grid, mask, count)`][vicflow.particles.inside] inside a mask or
  with weights.
- [`colors_from(image, count)`][vicflow.particles.colors_from] picks colors
  from random pixels of an image (vic2d's `-cl`, `-ca`).
- `sim.particles.add(...)` and `sim.particles.remove(...)` change the set
  between steps. [`Release(times, counts)`][vicflow.particles.Release] is a
  callback that adds and removes particles on a schedule (`-pa`, `-pr`).

## Particles that act on the flow

Particles with a `mass` act on the flow: the fluid takes the opposite of
their drag. A cloud of settling particles then sinks like a dense blob,
dragging the fluid along:
[`examples/sediment.py`](https://github.com/petitquentin/vicflow/tree/main/examples/sediment.py)
lets a layer of heavy particles break into plunging fingers.

`mass` is a particle's excess mass over the fluid's density (an area), and
needs `tau > 0`. A light loading of settling particles, of total mass `M`
per unit area, weighs like a density `M * settling / tau` (with the default
gravity and buoyancy, and `speed` 1). The drag is shared between the
particles and the fluid around them exactly over a step, so heavy loadings
stay stable. On GPUs the deposit onto the grid is done in fixed point, so a
coupled run repeats and resumes bit for bit.

## Cost

A million particles add about 0.6 ms per step at 1024² on an Apple M5 Max (a
fused kernel samples the velocity), and a draw takes a few milliseconds.
With a mass, a million particles cost about 9 ms per step.

The particles are saved with the simulation. The trails image is not (save
it as an array if needed).
