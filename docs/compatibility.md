# Compatibility

Vicflow 1.0.0rc1 is the release candidate for 1.0 (`pip install --pre
vicflow`): 1.0.0 will be the same unless using it shows a problem, and the
[changelog](changelog.md) will say so if it does. 1.0 is a promise about
compatibility rather than a feature milestone: from then on, breaking the
stable API takes a new major version.

## What is stable

**Stable in 1.0**: [`Grid`, `Simulation`, `SimulationDiverged`](reference/core.md),
[`vicflow.image`](reference/image.md), the file format of `Simulation.save`
(later versions read the files of earlier ones) and the source protocol
(`source(sim, dt) -> dict of changes`). The name of the
`Simulation(particles=...)` parameter is stable; the `Particles` object it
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

- changing a default value or the default method (anything that gives
  another image from the same script) waits for a major version; new
  methods come as options first;
- a bug fix that changes results can come in a minor version, listed under
  "Changed results" in the changelog;
- results are not reproducible bit for bit across versions, backends or
  GPUs (rounding differences). Pin the version to replay a run exactly: run
  directories record the version that made them.

The experimental modules are not bound by this; changes to their results
are noted in the changelog.

Within one version, on the same backend, device and dtype, a run
[resumed from a file](guide/saving.md) is bit for bit the one that would
have carried on.

## Supported versions

Supported versions follow CPython's: every Python version still maintained
upstream (3.11 to 3.14 today), NumPy ≥ 2.0, PyTorch ≥ 2.14.

See the [roadmap](https://github.com/petitquentin/vicflow/blob/main/ROADMAP.md)
for what comes before and after 1.0.
