# Sources: stirring, injecting, feeding

!!! warning "Experimental"
    The ready-made sources of `vicflow.sources` may still change between
    minor versions. The source protocol itself is part of the stable API.

Sources add to the flow while it runs: a vortex dropped at some time, dye or
heat poured in, noise that keeps the fluid stirred, colors fed back from an
image. They enter each step together with the buoyancy, before diffusion and
advection, so they cost no extra Poisson solve (assigning `sim.vorticity`
between steps does one). Like the buoyancy, they act on the flow from the
next step on.

## Ready-made sources

```python
from vicflow import Simulation, scenes, sources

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

| Source | Does | vic2d |
|---|---|---|
| [`Rate`][vicflow.sources.Rate] | a constant input per unit time | `-qf` (heat source) |
| [`Impulse`][vicflow.sources.Impulse] | all at once, at a given time | |
| [`Noise`][vicflow.sources.Noise] | white noise, whose effect does not depend on the step | `-va` |
| [`Suppress`][vicflow.sources.Suppress] | wears the strongest vortices down | `-vr` |
| [`Relax`][vicflow.sources.Relax] | relaxes a field towards a target | `-cr` |

Each acts over a time window, `start` to `end`. A step that overlaps it in
part gets the matching part of the change, so the result does not depend on
how the steps fall. `sim.sources` is a list that can change between steps.

## Writing your own

A source is any function `source(sim, dt)` returning the change it makes
over the step, as a dict of arrays for `"vorticity"`, `"density"` or
`"color"`, or `None` when it does nothing this step:

```python
def stir(sim, dt):  # a vortex that turns at the center, then fades
    return {"vorticity": dt * np.exp(-sim.time) * spot}
```

The source sees the fields and time of the start of the step. The arrays
have the field's shape, or broadcast to it (a `(nx, ny)` array adds the same
to every color channel). Every source sees the same state, and their changes
add up.

They may be NumPy arrays or arrays of the simulation's backend (torch
tensors on its device). NumPy arrays are copied to the device at every step,
which costs time on large GPU grids: keep a copy on the device, made once
with `sim.asarray(...)`, as the ready-made sources do:

```python
class Stir:
    def __init__(self, spot):
        self.spot = spot  # a NumPy array
        self._spot = None

    def __call__(self, sim, dt):
        if self._spot is None:
            self._spot = sim.asarray(self.spot)  # on the simulation's device, once
        return {"vorticity": dt * np.exp(-sim.time) * self._spot}
```

For type checkers, sources follow the [`Source`][vicflow.Source] protocol.

A change made at once rather than at a rate is a jump in time, which the
velocity extrapolation of `time_order=2` must not cross: give such a source
a true `impulsive` attribute.

## Saving and resuming

Sources are code, so they are not saved with the simulation (the file
records what they were): pass them again,
`Simulation.load(path, sources=[...])`. `Noise` draws from its seed, its field
and the step number, so a run resumed on the same backend, device and dtype
gets the same noise.
