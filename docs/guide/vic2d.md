# Vicflow and vic2d

Vicflow comes from [vic2d](https://github.com/markstock/vic2d), Mark J.
Stock's vortex-in-cell simulator, and from the images he has made with it.
The numerical method, the order of operations, many of the options and the
`stripes` recipe (after his run19 and run27 images) are vic2d's. What
Vicflow adds is a Python library and a command-line tool around that
method, easy to install and running on GPUs. vic2d is also the reference
Vicflow's tests compare against. If you use Vicflow, please also
[cite vic2d](../citing.md#vic2d).

## Using vic2d's conventions

A few of Vicflow's defaults differ from vic2d's (see
[Method](method.md#differences-from-vic2d)). To use vic2d's conventions,
pass them explicitly:

```python
sim = Simulation(
    grid,
    vorticity,
    viscosity=1e-4,
    dt=0.01,
    density=density,
    gravity=(0, 1),  # vic2d's gravity points up (only with a density field)
    vic2d_mean_flow=True,  # vic2d's mean velocity along periodic axes
    time_order=1,  # velocity frozen during the backtrace (default 2: extrapolated)
    limiter="none",  # no limiter (default "scalars")
)
```

A run then stays close to the same run in vic2d. The two codes round
differently (see [Differences](#differences)), and small differences grow
in unstable flows.

`vic2d_mean_flow` is experimental: it is there to compare with vic2d, and
may change in a minor version.

## Corresponding options

| vic2d | Vicflow |
|---|---|
| `-x 256 -y 256` (walls by default) | `Grid(256, 256, "wall", "wall")`, 257 × 257 nodes |
| `-px -py` | `Grid(256, 256)`, 256 × 256 nodes (vic2d stores a duplicate of the first node) |
| `-open` | `Grid(..., "open", "open")` (another method: an exact lattice Green's function) |
| `-cn` | a fixed `dt = cn / n` on an `n`-cell grid |
| `-constcn` | `courant`, same units (cells per step) but another rule, so steps differ |
| `-t` | `density`, with `gravity=(0, 1)` |
| `-td`, `-cd` | `density_diffusivity`, `color_diffusivity` (Vicflow's default: the viscosity, vic2d's: 1e-3) |
| `-m`, `-mf` | `obstacle` (one correction per step instead of up to 100 Poisson solves) |
| `-qf` | `sources.Rate` |
| `-va` | `sources.Noise` |
| `-vr` | `sources.Suppress` |
| `-cr` | `sources.Relax` |
| `-pb` | `Particles(tau=)` (a time, where vic2d's is a per-step fraction: `tau = f dt`) |
| `-ps` | `Particles(speed=)` |
| `-pa`, `-pr` | `particles.Release` |
| `-cl`, `-ca` | `particles.colors_from` |
| `-pd` | `Trails` |
| `-pid` | `Trails(blur=)` |
| `-mcm` | `Trails(obstacle_shade=)` |

## Validation against vic2d

The test suite compares Vicflow with vic2d runs stored in
[`tests/reference/`](https://github.com/petitquentin/vicflow/tree/main/tests/reference)
(a shear layer, an elliptical vortex, Rayleigh-Taylor), generated with
vic2d (see that folder's README for the build).
[`validation/turbulence_vs_legacy.py`](https://github.com/petitquentin/vicflow/blob/main/validation/turbulence_vs_legacy.py)
runs a larger case (decaying turbulence, 1024²) with both codes and draws
them side by side: they stay 0.999 correlated at t = 2. The reference cases
agree to the precision of vic2d's 16-bit images on their early frames, not
bit for bit.

## Differences

- Next to walls, Vicflow diffuses density and color with a mirror image
  beyond the wall, and vic2d with a one-sided stencil (which Vicflow keeps
  for the vorticity). Over long runs, the values next to the walls differ
  slightly.
- vic2d stores the advection's departure points in float32, in domain
  units. Vicflow stores them as node indices plus small offsets. The two
  round differently, and at sharp density jumps the buoyancy amplifies
  rounding: on the `img19` recipe at 4096², the runs differ by 2.4 % of the
  maximum vorticity after 10 steps, all of it from this rounding
  ([details](https://github.com/petitquentin/vicflow/tree/main/benchmarks/vic2d-comparison)).
