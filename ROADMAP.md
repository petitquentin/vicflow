# Roadmap

Where vicflow is heading. The [CHANGELOG](CHANGELOG.md) lists what each
release actually did.

## Toward 1.0

1.0 is a promise about compatibility rather than a feature milestone: from
then on, breaking the stable API takes a new major version.

**Stable in 1.0**: `Grid`, `Simulation`, `SimulationDiverged`,
`vicflow.image`, the file format of `Simulation.save` (later versions read
the files of earlier ones) and the source protocol
(`source(sim, dt) -> dict of changes`).

**Still experimental in 1.0**: `vicflow.palettes`, `vicflow.scenes`,
`vicflow.recipes`, `vicflow.sources`, `vicflow.particles`, the scene file
format, the `vicflow` command and the run directory layout. They may change
in minor versions. Scene files keep being readable by later versions. The
scene file format and the command are the first candidates for 1.1, once
they have been used for real pieces.

**Results.** Within 1.x:

- changing a default value or the default method (anything that gives
  another image from the same script) waits for a major version; new
  methods come as options first;
- a bug fix that changes results can come in a minor version, listed under
  "Changed results" in the CHANGELOG;
- results are not reproducible bit for bit across versions, backends or
  GPUs (rounding differences). Pin the version to replay a run exactly: run
  directories record the version that made them.

The experimental modules are not bound by this; changes to their results
are noted in the CHANGELOG.

**Remaining steps**:

- review the whole public API (names, signatures, error messages,
  docstrings), ship type information (`py.typed`) and type-check it in CI;
- a documentation site with a user guide and an API reference;
- validate CUDA with the PyTorch and Triton versions that `pip` installs
  today, and the kernels on fields of more than 2³¹ elements;
- understand two anomalies: a palette scene that blows up around t = 6, and
  a discrepancy of up to 2.4 % of the maximum vorticity with vic2d at a few
  sharp interfaces in one 4096² case;
- a release candidate, `1.0.0rc1` (`pip install --pre vicflow`), used for
  real work for a while, then 1.0.0.

Supported versions follow CPython's: every Python version still maintained
upstream (3.11 to 3.14 today), NumPy ≥ 2.0, PyTorch ≥ 2.14.

## After 1.0

Additions that do not break anything, in no fixed order:

- stable scene files and `vicflow` command;
- performance and memory: fused or spectral diffusion, a real DST/DCT on
  walled axes instead of the odd extension, smaller Poisson symbols, so
  that 12288² fits in 16 GB;
- more of vic2d: moving and slip walls, variable diffusivity, heat sources,
  radial gravity, strong stratification, moving obstacles;
- color advection in Oklab, a no-flux wall condition for scalars;
- AMD GPUs (ROCm), once tested on real hardware.
