# Compatibility

Vicflow follows [Semantic Versioning](https://semver.org/) since 1.0.0.
1.0 is a promise about compatibility rather than a feature milestone:
breaking the stable API takes a new major version. The
[changelog](changelog.md) says what each version changes.

## What is stable

**Stable in 1.0**: [`Grid`, `Simulation`, `SimulationDiverged`](reference/core.md),
[`vicflow.image`](reference/image.md), the file format of `Simulation.save`
(later versions read the files of earlier ones) and the source protocol
(`source(sim, dt) -> dict of changes`). The name of the
`Simulation(particles=...)` parameter is stable. The `Particles` object it
takes is not.

**Still experimental in 1.0**: `vicflow.palettes`, `vicflow.scenes`,
`vicflow.recipes`, `vicflow.sources`, `vicflow.particles`, the
[scene file format](scene-files.md), the `vicflow` command, the run
directory layout and `Simulation(vic2d_mean_flow=...)`, which is there to
compare with [vic2d](guide/vic2d.md). They may change in minor versions. Scene files keep being
readable by later versions. The scene file format and the command are the
first candidates for 1.1, once they have been used for real pieces.

Everything else (`vicflow.poisson`, `vicflow.advect`, `vicflow.backends`,
...) is internal and may change at any time.

## Results

Within 1.x:

- Changing a default value or the default method (anything that gives
  another image from the same script) waits for a major version. New
  methods come as options first.
- A bug fix that changes results can come in a minor version, listed under
  "Changed results" in the changelog.
- Results are not reproducible bit for bit across versions, backends or
  GPUs (rounding differences). Pin the version to replay a run exactly: run
  directories record the version that made them.

The experimental modules are not bound by this. Changes to their results
are noted in the changelog.

Within one version, on the same backend, device and dtype, a run
[resumed from a file](guide/saving.md) is bit for bit the one that would
have carried on.

## Supported versions

Supported versions follow CPython's: every Python version still maintained
upstream (3.11 to 3.14 today), NumPy ≥ 2.0, PyTorch ≥ 2.14.

See the [roadmap](https://github.com/petitquentin/vicflow/blob/main/ROADMAP.md)
for what comes next.
