# Time stepping and animations

## Fixed steps

`dt` is the time step. [`run(n)`][vicflow.solver.Simulation.run] makes `n`
steps, [`step()`][vicflow.solver.Simulation.step] one. `sim.time` and
`sim.step_count` say where the run is.

Semi-Lagrangian advection has no stability limit from the flow speed, but
accuracy has: a step of more than a few cells blurs the flow, and the
explicit diffusion is sub-stepped when the step is too long for it.

## Adaptive steps

With `courant`, `dt` becomes the largest step, and each step is shortened
so that the fastest fluid moves at most `courant` cells. This suits runs
that start at rest and speed up, such as Rayleigh-Taylor, and keeps a scene
as accurate at 4096 cells as at 256. The step grows by at most a factor 1.4
from one step to the next.

```python
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=1e-5,
    dt=0.01,  # the largest step
    density=density,
    courant=2.0,  # at most 2 cells per step
)
```

`sim.last_dt` is the length of the last step.

## Running to a time

[`run_until(t)`][vicflow.solver.Simulation.run_until] shortens the last
steps to land exactly on `t`. [`frames(interval)`][vicflow.solver.Simulation.frames]
steps to every multiple of `interval` and yields the frame number, for the
images of an animation, evenly spaced in time whatever the steps:

```python
from vicflow.image import write_image

for frame in sim.frames(0.05, until=5.0):  # frame k at t = 0.05 k
    write_image(f"frame{frame:03d}.png", sim.density, vmin=-1, vmax=1)
print(sim.step_count, sim.last_dt)
```

Frame numbers count from time 0, so a run [resumed from a
file](saving.md) goes on with the next numbers.

## Callbacks

`run`, `run_until` and `frames` take a `callback(sim)`, called every `every`
steps of the simulation's count:

```python
def report(sim):
    print(f"t = {sim.time:.3f}  max |u| = {sim.max_speed():.3f}")


sim.run(10_000, callback=report, every=100)
```

## Diagnostics

`sim.kinetic_energy()`, `sim.max_speed()` and `sim.max_vorticity()` give
quick numbers about the flow, and `sim.to_numpy(field)` copies any field to
a NumPy array (from a GPU too).
