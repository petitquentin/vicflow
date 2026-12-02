# vic2d reference cases

Small, fast runs of the legacy C/Fortran solver
([vic2d](https://github.com/markstock/vic2d) by Mark J. Stock), used as an
oracle to validate vicflow. The results are committed in `data/`, so tests
do not need the legacy code; regenerate them only when the cases change.

```bash
# build vic2d (branch fix/macos-build of https://github.com/petitquentin/vic2d):
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_OMP=ON && cmake --build build
# then, from this directory:
./make_reference.sh ~/git/vic2d/build/vic2d      # rewrites ./data/ in about 15 s
```

`make_reference.sh` regenerates the input PNGs with `gen_inputs.py` (needs
[uv](https://docs.astral.sh/uv/)), runs every case single-threaded, and writes
`data/manifest.txt` with the vic2d commit, host and date. Input images are in
`data/inputs/`.

## Cases

All cases use 256 × 256 cells (257 × 257 nodes, domain [0,1]²), `-dt 0.01`
and 16-bit output.

| Case | Boundaries | Physics | Steps | Frames | What it exercises |
|---|---|---|---|---|---|
| `shear` | periodic x, y | double shear layer (Minion & Brown, thick, ρ = 30), Re = 10⁴ | 100 (t = 1) | every 25 | advection, periodic Poisson, diffusion |
| `ellipse` | walls on all sides | elliptical vortex (Koumoutsakos type I), Re = 10⁴ | 200 (t = 2) | every 50 | wall vorticity creation, Dirichlet Poisson |
| `rti` | periodic x, walls y | Rayleigh-Taylor, Boussinesq (`-b 1`), Re = Pe = 10⁴ | 200 (t = 2) | every 50 | baroclinic vorticity, scalar transport |
| `rticolor` | periodic x, walls y | `rti` plus three color channels (`-cf`, `-cd 3e-4`) | 100 (t = 1) | every 50 | color transport (passive: the flow is `rti`'s, bit for bit) |
| `channel` | periodic x, walls y | freestream (1, 0) from rest, Re = 10³ | 100 (t = 1) | every 50 | boundary layers, vic2d's mean-velocity shift |
| `ychan` | walls x, periodic y | freestream (0, 1) from rest, Re = 10³ | 100 (t = 1) | every 50 | the same, other axis |

Each `data/<case>/` holds `command.txt` (exact command line), `stat.dat`
(per step: step, time, kinetic energy, max |ω|, max |u|, Courant number,
timings), `vort_NNNNNN.png`, for `rti` and `rticolor` `temp_NNNNNN.png`, and
for `rticolor` the color `out_NNNNNN.png`.

## Decoding the images

Arrays are indexed `[ix][iy]` with `x = ix/256`, `y = iy/256`; image row 0 is
the top of the domain (`iy = 256`). 16-bit grayscale values `p` decode as

| Field | Formula |
|---|---|
| vorticity (`vort_*.png`, inputs `*_vort.png`) | ω = −100 + 200 · p / 65534 |
| density input (`rti_temp.png`, 16-bit) | ρ = −1 + 2 · p / 65534 |
| density output (`temp_*.png`, 8-bit: vic2d ignores `-16` there) | ρ = −1 + 2 · p / 254 |
| color input and output (`rti_color.png`, `out_*.png`, 16-bit RGB) | c = p / 65535 per channel |

The precision is about 3·10⁻³ for vorticity, 8·10⁻³ for the output density and
1.5·10⁻⁵ for color (the tests allow 0.01, 0.012 and 3·10⁻⁵), so
compare with tolerances, and prefer early frames: the flows are unstable and
small differences grow.

## Known behaviour of the legacy solver

- `shear`: kinetic energy decreases until t ≈ 0.5, then rises by about 1 %
  by t = 1, even though viscosity should only remove energy. This is the
  numerical energy growth mentioned in the top-level `TODO`; a new solver
  should not reproduce it.
- `ellipse`: max |ω| jumps to about 56 on the first step because no-slip
  vorticity is created at the walls.
