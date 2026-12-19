# API reference

These pages are generated from the docstrings of the source code.

## Stability

| | Status |
|---|---|
| [`Grid`](core.md#vicflow.Grid), [`Simulation`](core.md#vicflow.Simulation), [`SimulationDiverged`](core.md#vicflow.SimulationDiverged) | public, stable |
| [`vicflow.image`](image.md) | public, stable |
| the file format of `Simulation.save` | public, stable: later versions read the files of earlier ones |
| the source protocol, [`Source`](core.md#vicflow.Source): `source(sim, dt) -> dict of changes` | public, stable |
| the type aliases `Array`, `ArrayLike`, `DTypeLike`, `Boundary`, `Limiter`, `PoissonScheme`, `BackendName` | public, stable |
| [`vicflow.scenes`](scenes.md), [`vicflow.palettes`](palettes.md), [`vicflow.recipes`](recipes.md), [`vicflow.sources`](sources.md), [`vicflow.particles`](particles.md) | public, experimental |
| the [scene file format](../scene-files.md), the `vicflow` command and the run directory layout ([`vicflow.scenefile`, `vicflow.runs`](scenefile.md), `vicflow.preview`) | public, experimental |
| everything else (`vicflow.poisson`, `vicflow.advect`, `vicflow.backends`, ...) | internal |

The name of the `Simulation(particles=...)` parameter is stable, but the
`Particles` object it takes is experimental.

Experimental modules may change between minor versions, and with them the
images they make. Internal modules may change at any time. See
[Compatibility](../compatibility.md) for what 1.0 will promise.

## Conventions

- Fields have shape `(nx, ny)` and are indexed `[ix, iy]`, y pointing up,
  like vic2d. Color fields are `(channels, nx, ny)`.
- Node `(i, j)` sits at `(i h, j h)` with `h = 1 / max(nx, ny)`: the domain's
  longer side has length 1. Lengths, positions and times are in these units.
- NumPy arrays are float64 by default. The PyTorch backend's tensors are
  float32 by default.
