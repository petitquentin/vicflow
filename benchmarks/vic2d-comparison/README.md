# vic2d vs vicflow at 4096²: performance comparison

A first, single-machine comparison of the legacy C solver
[vic2d](https://github.com/markstock/vic2d) and vicflow on CPU and GPU, kept as a
record for a possible paper. **The machine is a laptop: see
[Limitations](#limitations); this must be redone on a server.**

Recorded 2026-12-02 on the RTX machine.

> [!WARNING]
> **The CPU timings below are wrong: vic2d was run in a pathological thread setting.**
> On Linux, vic2d's CMake build compiles the MUDPACK multigrid solver with OpenMP (macOS
> builds do not), which opens about 90 000 small parallel regions per step. With
> `OMP_NUM_THREADS=32` on a 32-thread laptop, every hardware thread was taken, so each
> region's barrier waited for threads preempted by other processes. vicflow CPU was slowed
> too, much less. Measured again on the same machine on 2026-12-13 (one run each, mean of
> steps 3 and 4), with each program at its best thread count:
>
> | Time per step | 2048² | 4096² |
> |---|---|---|
> | vic2d, 8 threads on the performance cores | 0.41 s | 2.60 s |
> | vic2d, 24 threads | 0.64 s | 3.17 s |
> | vicflow CPU, 8 threads | 1.94 s | 8.45 s |
> | vicflow CPU, 32 threads (the setting used below) | 4.85 s | 13.0 s |
>
> **On these 8 laptop cores, vic2d is 3 to 5× faster than vicflow, not 20 to 36× slower.**
> On a 48-core server socket, with long runs, vicflow CPU is 1.2 to 1.4× faster than the
> best vic2d: see [`../vic2d-comparison-server/`](../vic2d-comparison-server/), which
> replaces the CPU part of this page (and shows that vic2d's cost per step varies by up to
> 2× from step to step, so short runs like these are only indicative). vicflow on the GPU
> (52 ms per step at 4096²) is about 50× faster than the best laptop vic2d, not 5 000 to
> 9 000×. The field comparison below is unaffected (vic2d gives the same results at every
> thread count).

## Case

Mark Stock's recipe for his buoyant color images (his img19 command, scaled to
4096²): a walled box, hundreds of thin horizontal color stripes, density from the
stretched luminance of the color (partly stable, partly unstable stratification),
Boussinesq buoyancy, three passive color channels. The initial condition is that
of `stripes.py` (seed 19); `gen_inputs.py` writes it to the PNGs vic2d reads.

```sh
vic2d -x 4096 -y 4096 -vd 1.e-8 -t -tf temp.png -td 1.e-8 -c -cf color.png -cd 1.e-8 -cn 50 -step 10
```

- 4097² nodes, walls on all four sides, ν = κ_density = κ_color = 1e-8;
- fixed time step dt = 50/4096 (vic2d's `-cn 50`: 50 cells of a unit speed);
- buoyancy 1, gravity (0, 1) (vic2d's sign convention: positive density rises);
- 5 advected fields: vorticity, density, red, green, blue.

vicflow runs the same scheme (`bench_vicflow.py`): `time_order=1` (vic2d's frozen
velocity), `limiter="none"`, float32 (vic2d computes in float32 too), the torch
backend on `cpu` or `cuda`. Both read the same input PNGs.

## Machine and software

Run 1: 2026-12-02, about 18:45–19:30 CET; run 2: 20:33–21:54 CET. The machine is shared
(other users logged in, load average 0.2–0.8 before the runs); nothing else heavy
was seen running, but it was not reserved.

| | |
|---|---|
| CPU | Intel Core i9-13950HX (laptop), 24 cores (8 P + 16 E), 32 threads, 1 socket |
| RAM | 125 GiB |
| GPU | NVIDIA RTX 5000 Ada Generation **Laptop** GPU, 16 GiB, 76 SMs (9 728 CUDA cores), max SM clock 3105 MHz |
| OS | Ubuntu 22.04.5, NVIDIA driver 550.163.01 |
| vic2d | fork branch `fix/macos-build` at 1b4dcec (upstream plus build and bug fixes), gcc/gfortran 11.4, its own Release flags `-O2 -funroll-loops -ffast-math -fomit-frame-pointer -fopenmp` (no `-march=native`), libpng 1.6.37 |
| vicflow | dev at 1172216, Python 3, torch 2.14.1+cu126 (CUDA 12.6), Triton 3.8.0, NumPy 2.5.5 |
| Threads | `OMP_NUM_THREADS=32` (vic2d), `torch.set_num_threads(32)` (vicflow CPU) |

## Method

`run.sh` runs the three programs one after the other on an otherwise idle
machine:

- **total time, peak host memory, CPU use**: `/usr/bin/time -v` (elapsed wall
  clock, maximum resident set size, "Percent of CPU this job got");
- **time per step**: vic2d's own per-step wall time (`stat.dat`, column 7),
  vicflow's `time.time()` around `sim.step()` with a device synchronization; the
  mean over steps 3 to 10 (the first two include warm-up);
- **peak GPU memory**: `nvidia-smi` sampled every 200 ms (includes the CUDA
  context), and `torch.cuda.max_memory_allocated/reserved`;
- **same physics**: max |u| after the last step, and (run 2) the final fields
  compared with `compare.py`.

## Results

### Run 1 (timing only)

| | vic2d | vicflow CPU | vicflow GPU |
|---|---|---|---|
| Wall time, 10 steps (incl. init) | 2489 s (41 min 29 s) | 140.9 s | 5.06 s |
| Initialization (read PNGs, set up) | ≈ 66 s | 4.3 s | 4.3 s (incl. Triton compilation) |
| **Time per step** (mean, steps 3–10) | **271.8 s** (min 207, max 372) | **13.68 s** | **52.3 ms** |
| Speed-up vs vic2d (per step) | 1 | 19.9 | 5 194 |
| **Peak host memory** (max RSS) | **1.28 GiB** | 6.14 GiB | 3.81 GiB |
| **Peak GPU memory** | none | none | 4.32 GiB (nvidia-smi); torch: 3.00 GiB allocated, 4.03 GiB reserved |
| **Parallelism** | 32 OpenMP threads | 32 torch threads | 76 SMs, one GPU thread per node per kernel (16.8 M nodes) |
| Average CPU use | 2837 % (28.4 cores busy) | 2540 % (25.4 cores) | 246 % (2.5 cores: Python, kernel launches, init) |
| max \|u\| after 10 steps | 2.7251e-4 | 2.7288e-4 | 2.7288e-4 |

vic2d's step times (s), steps 1 to 10: 183 (first step, includes setup),
65, 197, 308, 284, 232, 207, 372, 343, 232.

### Run 2 (timing and final fields)

Same command with image output at steps 0 and 10 (`EVERY=10 VIC2D_EXTRA="-vprint
-vscale 3 -tprint -16"`, `SAVE=1`); the step times exclude the output.

| | vic2d | vicflow CPU | vicflow GPU |
|---|---|---|---|
| Wall time, 10 steps (incl. init and output) | 4704 s (1 h 18 min 24 s) | 141.0 s | 5.29 s |
| Initialization | ≈ 50 s | 4.2 s | 4.3 s |
| **Time per step** (mean, steps 3–10) | **495.1 s** (min 393, max 572) | **13.70 s** | **52.4 ms** |
| Speed-up vs vic2d (per step) | 1 | 36 | 9 440 |
| **Peak host memory** (max RSS) | 1.36 GiB | 6.17 GiB | 3.81 GiB |
| **Peak GPU memory** | none | none | 4.32 GiB (nvidia-smi); torch: 3.00 / 4.03 GiB |
| Average CPU use | 2813 % | 2533 % | 237 % |
| max \|u\| after 10 steps | 2.7251e-4 | 2.7288e-4 | 2.7288e-4 |

vic2d's step times (s): 451, 242, 543, 533, 565, 443, 456, 572, 455, 393.

**vic2d ran 1.8× slower than in run 1 on the same machine, with the same CPU
use (28 cores busy), while vicflow CPU reproduced its step time to 0.2 %.** The
cause is not known (thermal or power state of the laptop, scheduling on its
mixed P/E cores, memory placement); it is the main reason these numbers cannot
be published as they are. Over the two runs, vic2d / vicflow CPU is 20× to 36×
per step, vic2d / vicflow GPU 5 200× to 9 400×, vicflow CPU / GPU 261×.

### Same computation

Final fields after 10 steps (`compare.py`, `results/run2/fields.json`).
vic2d's fields are read from its 16-bit images (vorticity with `-vscale 3`:
half a quantization level is 4.6e-5; color: 7.6e-6) and its 8-bit density image
(half a level: 3.9e-3); vicflow's are the float32 arrays.

| Field | vicflow GPU − vic2d: max \|Δ\| | rms | vicflow GPU − CPU: max \|Δ\| | rms |
|---|---|---|---|---|
| Vorticity (max \|ω\| = 2.53) | 0.060 (2.4 % of max \|ω\|) | 8.2e-4 | 2.9e-4 | 1.6e-5 |
| Density (range ±1) | 4.3e-3 (≈ the 8-bit image quantization) | 2.1e-3 | 2.1e-6 | 1.1e-7 |
| Color (range 0–1) | 2.6e-4 | 2.5e-6 | 1.6e-6 | 9.6e-8 |

The vorticity fields correlate at 0.999997. The differences with vic2d sit on a
few sharp stripe interfaces (the largest at y = 2453, where the color differs
most too); elsewhere they are at the level of the image quantization. CPU and
GPU agree to float32 rounding.

**Cause: vic2d's float32 positions** (investigated 2026-12-13, `float32_gap.py`).
vic2d computes the departure points of the advection in domain units (0 to 1)
in float32, then `(n - 1) * x` in float32: near index i the interpolation offset
is only known to about i · 2⁻²⁴ cells, 2.4e-4 cells at 4096². vicflow works with
integer node indices plus small offsets, so its float32 run stays within 9e-5 of
float64. At a sharp density jump, a position error moves the interpolated density
by up to the jump times that error; the baroclinic term turns a density error δ
into a vorticity error of order (dt / h) δ = 50 δ per step here (dt / h is fixed by
`-cn 50`), and the unstable stratification amplifies it. With vic2d patched to
dump its raw float32 fields (`vic2d-raw-dump.patch`), after 10 steps:

| n | vicflow float64 − vic2d | vicflow float64 − (float64 with vic2d's float32 positions) | the latter − vic2d (rms) | vicflow float32 − float64 |
|---|---|---|---|---|
| 512 | 0.11 % | 0.11 % | 3.4e-6 (rms ÷ 7) | 0.003 % |
| 1024 | 0.30 % | 0.30 % | 5.3e-6 (÷ 11) | 0.003 % |
| 2048 | 0.82 % | 0.82 % | 7.7e-6 (÷ 20) | 0.005 % |
| 4096 | 2.41 % | 2.41 % | 1.2e-5 (÷ 28) | 0.009 % |

(max |Δω| / max |ω| unless noted.) Emulating vic2d's position rounding in vicflow
reproduces the gap exactly, at the same node (y = 2453 at 4096²), and grows ~2.8×
per doubling of n. Restarted from vic2d's own fields, one vicflow step agrees
with vic2d to ~1e-5 of max |ω| at every step (checked at 512²): the schemes are the same, the
difference is vic2d's float32 rounding, amplified. vicflow is the more accurate of
the two; nothing to fix. The other reference cases have smooth fields or few
steps, where this rounding stays below the precision of the images.

![comparison](comparison.png)

`comparison.png` (`make_figure.py`): timings of both runs, the vorticity of the
three programs around its peak, and the differences. The full-size images (vic2d
and vicflow, steps 0 and 10) are not in the repository: they are 100 MB.

## Observations

- (Wrong, see the warning at the top: the slowness was vic2d's OpenMP setting.)
  vicflow on the CPU is 20× to 36× faster per step than vic2d on the same cores,
  both using nearly all of them: the gap is algorithmic or in the
  implementation, not in the parallelism. MUDPACK reports "solved in 0 cycles"
  at every step of this case, so the multigrid Poisson solve is probably not
  vic2d's bottleneck here; where its time goes has not been profiled.
- The GPU is 261× faster than vicflow on the 32 CPU threads. Over a full image
  (1500 steps) that is ≈ 80 s on the GPU, ≈ 5.7 h for vicflow CPU and 4.7 to 8.6
  days for vic2d (extrapolated from these 10 steps, not measured).
- vic2d uses ≈ 5× less host memory than vicflow on the CPU. vicflow keeps more
  temporaries: the FFT Poisson solve on an odd extension (twice the size on each
  walled axis), the stacked advected fields, float32 complex spectra. This is
  what limits vicflow to ≈ 8192² on a 16 GB GPU (12288² ran out of memory).

## Limitations

This comparison is a first indication, not a publishable measurement:

1. **Laptop hardware.** The CPU is a mobile part with thermal and power limits:
   vic2d's step time varied from 65 to 572 s with no change in the work, and its
   mean differed by 1.8× between the two runs (vicflow CPU: 0.2 %). The
   GPU is a laptop RTX 5000 Ada, power-limited compared with a data-center GPU.
2. **Few, short runs.** 10 steps, 2 runs (the second also wrote images); the flow barely moves (max |u| ≈ 3e-4),
   so the cost of a developed flow (larger departure distances, more multigrid
   cycles in vic2d) is not represented. No median or spread over many runs.
3. **One size.** Only 4096²; no scaling with size or with thread count.
4. **Compiler flags.** vic2d is built with its own default flags (`-O2`, no
   `-march=native`, no profile-guided optimization); a tuned build may be
   faster. vicflow CPU uses PyTorch's generic kernels (no fused advection on CPU).
5. **Not profiled.** Where vic2d spends its time is unknown, so the 20× CPU gap
   is not explained.
6. **Different Poisson solvers.** vic2d uses multigrid (MUDPACK), vicflow an FFT
   (odd extension on walled axes): same discretization of the problem, different
   cost and memory trade-offs; the results agree to the precision shown above.
7. **Memory metrics differ.** Max RSS counts everything the process touched
   (including Python and torch libraries for vicflow); nvidia-smi counts the
   CUDA context (≈ 0.4 GiB) and PyTorch's cache. Peak RSS of vicflow GPU includes
   reading the input PNGs.
8. **Thread placement.** No pinning (`OMP_PROC_BIND`, `taskset`) on a CPU mixing
   performance and efficiency cores.
9. **Initialization not comparable.** vic2d's ≈ 66 s of setup includes its PNG
   reading and the first Poisson solve; vicflow's 4.3 s includes Triton
   compilation (GPU) and PNG reading.

### To redo on a server

- a dual-socket server CPU (Xeon or EPYC) and a data-center GPU (A100 / H100 /
  L40S), the GPU with enough memory for 12288² (Mark's img19 size);
- several sizes (1024² to 12288²), several thread counts (strong scaling);
- at least 100 steps of a developed flow, 3 to 5 repetitions, median and spread;
- vic2d built with `-O3 -march=native`, threads pinned; profile it (perf) to
  explain the CPU gap;
- also vicflow on Apple silicon (MPS/Metal) and in float64 on the CPU;
- energy per step if the server exposes it (RAPL, `nvidia-smi --query-gpu=power.draw`).

## Reproduce

```sh
# on the machine: vicflow importable by $PY, vic2d built
PY=/path/to/python VIC2D=/path/to/vic2d ./run.sh 10          # timing only
SAVE=1 EVERY=10 VIC2D_EXTRA="-vprint -vscale 3 -tprint -16" \
  PY=... VIC2D=... ./run.sh 10                                # also the final fields
$PY compare.py 10                                             # field differences
uv run --with matplotlib python make_figure.py results figure_data.npz comparison.png
```

The scripts here were reformatted (ruff) after the runs and made configurable
by environment variables; the measured logic is the one that ran, except that
`bench_vicflow.py` now also reports RSS correctly on macOS (bytes there, KiB on
Linux).

`results/run*/` hold the raw logs: `bench.log` (summary), `stat.dat` (vic2d),
`time_*.log` (`/usr/bin/time -v`), `out_*.log` (program output; vicflow's
`RESULT` line), `gpu_*.csv` (nvidia-smi samples: MiB, utilization %).
