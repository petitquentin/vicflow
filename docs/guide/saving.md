# Saving, resuming, blow-ups

## Checkpoints

[`sim.save(path)`][vicflow.solver.Simulation.save] writes the whole state
to a file (NumPy's `.npz`, with a JSON header: grid, parameters, time,
fields, particles), and [`Simulation.load(path)`][vicflow.solver.Simulation.load]
resumes from it:

```python
from vicflow import Simulation
from vicflow.image import write_image

for frame in sim.frames(0.01, until=10.0):
    write_image(f"frame{frame:04d}.png", sim.color, bits=16)
    if frame % 50 == 0:
        sim.save("checkpoint.npz")

sim = Simulation.load("checkpoint.npz")  # later, or on another machine
for frame in sim.frames(0.01, until=10.0):  # numbering goes on from the saved time
    ...
```

By default, `load` resumes where the run ran: same backend, device, dtype
and fused kernel. There the resumed run is bit for bit the one that would
have carried on (with the same versions of Vicflow, NumPy and PyTorch).
`backend=`, `device=` and `dtype=` move it elsewhere (a GPU run finished on
the CPU, say), and a warning says so when the saved device or kernel is
missing.

A save is written under a temporary name, flushed to disk and then renamed,
so a crash mid-save leaves the previous file whole. The format is versioned:
files of a version of Vicflow load in all later ones.

The file is a NumPy `.npz` archive: one array per field, and a `header`
entry holding a JSON object (the format and its version, the grid, every
parameter, the state of the time stepping, where it ran). A file is written
in the oldest format that holds it, so that older versions read it when they
can. A later version that needs more in the file writes a new format
version. Within a format version, the `grid` and `parameters` sections are
read strictly (an unknown or missing key is an error), while `state` and
`saved_from` may gain keys that older versions ignore. Parameter names in the
file are those of the version that defined the format: the
`density_diffusivity` of a simulation is stored as `diffusivity`, its name
before 1.0.

[Sources](sources.md) are code and are not saved: pass them again with
`Simulation.load(path, sources=[...])`.

## Blow-ups

A run that blows up stops with [`SimulationDiverged`][vicflow.solver.SimulationDiverged]
(a `FloatingPointError`), which names the fields with NaNs or infinities, the
step and the last step at which all was finite:

```python
from vicflow import SimulationDiverged

try:
    sim.run_until(10.0)
except SimulationDiverged as e:
    print(e)  # which fields, at which step, last finite step
```

The fields are checked every 100 steps (`check_finite_every=`, where `None` turns
it off), at the cost of one read back from the GPU per check. With `courant`,
a blow-up is caught at the next step. `save` refuses a state that is not
finite, so it never overwrites a good checkpoint with a broken one.

Common causes are a time step too long for the flow (use `courant`), and
`time_order=1` next to walls.

## Run directories

The [`vicflow` command](../scene-files.md) does all of this for you: it
writes checkpoints at frame times into a run directory, records the
versions and device, and `vicflow resume` goes on from the last one.
