# vic2d vs vicflow on a server CPU

The CPU comparison of [vic2d](https://github.com/markstock/vic2d) and vicflow redone on one
socket of a server, with thread sweeps, pinned threads and repeated runs. It replaces the CPU
part of the laptop benchmark in [`../vic2d-comparison/`](../vic2d-comparison/), whose vic2d
timings were wrong (see [Why the laptop numbers were wrong](#why-the-laptop-numbers-were-wrong)).
Recorded 2026-12-13.

**Summary.** Each program at its best thread count on one 48-core socket, vicflow CPU is
as fast as vic2d at 2048² and 1.1× to 1.4× faster at 4096² and 8192². It gets there by
using all 48 cores, while vic2d stops gaining at about 16. Per core vic2d is about
3× more efficient, and on 8 laptop cores it is 3× faster than vicflow. vicflow uses 5 to 13×
more memory. vic2d's speed depends a lot on how it is built and run: on Linux its
default build parallelizes the multigrid Poisson solver with OpenMP, which helps up to 16
threads and hurts beyond.

![comparison](comparison.png)

## Case

As in `../vic2d-comparison/`: Mark Stock's img19 recipe (walls, density from the luminance
of hundreds of thin color stripes, Boussinesq buoyancy, three passive color channels), at
1024² to 8192², fixed time step dt = 50/n (vic2d's `-cn 50`), ν = κ = 1e-8. vicflow runs the
same scheme: `time_order=1`, `limiter="none"`, float32 (vic2d computes in float32), the
PyTorch backend on the CPU. Both read the same input PNGs (`gen_inputs.py` of
`../vic2d-comparison/`, seed 19).

```sh
vic2d -x N -y N -vd 1.e-8 -t -tf temp.png -td 1.e-8 -c -cf color.png -cd 1.e-8 -cn 50 -step S
```

## Machine and software

| | |
|---|---|
| CPU | 2 × Intel Xeon Platinum 8568Y+ (48 cores, 96 threads each), 2 NUMA nodes, 600 MiB L3 |
| RAM | 1 TiB |
| OS | RHEL 10.2, Linux 6.12, bare metal |
| Compilers | gcc and gfortran 14.3.1 |
| vic2d | fork `petitquentin/vic2d`, branch `fix/macos-build` at 1b4dcec (upstream plus build and bug fixes); libpng 1.6.44 (static) |
| vicflow | `dev` at a021a7d; Python 3.12.15, PyTorch 2.15.0 (CPU: OpenMP, MKL), NumPy 2.5.5 |

The machine is shared. During the runs another user had two single-threaded processes on
the **other** socket and jobs on both GPUs; each run records the CPUs other users kept busy
(`other_users_busy_cpus`, never on socket 0). All our runs used socket 0 only.

Three vic2d builds (`build_vic2d.sh`):

- **omp**: vic2d's own CMake Release build (`-O2 -funroll-loops -ffast-math`, `USE_OMP=ON`).
  On Linux its CMakeLists also adds `-fopenmp` to the Fortran flags, so the MUDPACK
  multigrid solver runs its 47 `!$OMP` loops in parallel. On macOS it does not.
- **serialmud**: the same, with `-fopenmp` removed from the Fortran flags only (MUDPACK
  serial, the C parts parallel), as vic2d builds on macOS.
- **native**: omp with `-O3 -march=native` (AVX-512).

## Method

- **Pinning**: `t` threads on the first `t` physical cores of socket 0 (`taskset`, one CPU per
  core, no hyperthreads), `OMP_PLACES=cores OMP_PROC_BIND=close`; memory lands on node 0 by
  first touch. vicflow: `torch.set_num_threads(t)` and the same `taskset`.
- **Time per step**: vic2d's own wall time per step (`stat.dat`, column 7, `gettimeofday`);
  vicflow's `time.time()` around `sim.step()`. Per run, the median of the steps from the
  third on. Peak memory and CPU use from `/usr/bin/time -v`.
- **Stages** (`stage_ab.sh`, `stage_c.sh`, `stage_d.sh`, driver `run.sh`, raw results one
  JSON line per run in `results/results.jsonl`, with every step's time):
  - **A**: does the cost per step change as the flow develops? 1500 steps at 1024², 8 threads.
  - **B**: thread sweep at 2048² (1 to 48 threads, 12 steps), all builds and vicflow.
  - **C**: sizes 1024² to 8192² (30, 20, 20, 10 steps), the best settings found in B,
    5 repetitions, programs interleaved.
  - **D**: thread sweep at 4096² and 8192² (C showed that the best setting depends on the
    size), then `perf record` of vic2d at 4096² (`results/perf/`).
- **Same physics**: max |u| at the last step of each run (the fields themselves were compared
  in `../vic2d-comparison/`).

## Results

### A. The cost per step does not grow as the flow develops

Median seconds per step at 1024², 8 threads:

| Steps | 2-20 | 20-50 | 50-100 | 100-130 | 130-300 | 300-800 | 800-1500 |
|---|---|---|---|---|---|---|---|
| vic2d (omp) | 0.232 | 0.199 | 0.185 | 0.185 | | | |
| vicflow | 0.178 | 0.186 | 0.196 | 0.205 | 0.212 | 0.214 | 0.201 |

Short runs are therefore representative (within ±20 %). With the fixed `-cn 50` step at
1024² (dt ≈ 0.05), this flow is not resolved in time: max |u| passes 1 around step 40 and
the Courant number reaches hundreds of cells. vic2d crashed (segmentation fault, likely a
departure point far outside the grid) at step 134, Courant number 1400; vicflow ran on.
Only the cost is meaningful past step 40.

### B. Thread scaling at 2048²

Seconds per step (one run of 12 steps each):

| Threads | vic2d omp | vic2d serialmud | vic2d native | vicflow |
|---|---|---|---|---|
| 1 | 1.72 | 1.68 | 1.69 | 5.34 |
| 2 | 1.61 | 1.05 | 1.03 | 2.92 |
| 4 | 1.02 | 0.71 | 0.73 | 1.63 |
| 8 | 0.73 | 0.54 | 0.60 | 0.97 |
| 16 | 0.66 | 0.46 | 0.63 | 0.86 |
| 24 | 0.73 | 0.49 | 0.80 | 0.65 |
| 32 | 0.85 | 0.46 | 0.92 | 0.56 |
| 48 | 1.10 | **0.43** | 1.23 | **0.42** |

`-O3 -march=native` brings nothing. vic2d serialmud stops gaining past 16 threads: its serial
Poisson solve keeps 3 to 8 cores busy whatever the thread count (CPU use 400-830 %).

### C. Sizes, each at its best setting (median of 5 runs, range in brackets)

| Seconds per step | 1024² | 2048² | 4096² | 8192² |
|---|---|---|---|---|
| vic2d omp, 16 threads | 0.227 [0.225-0.231] | 0.688 [0.665-0.697] | **1.794** [1.776-1.805] | 10.48 [10.43-10.55] |
| vic2d serialmud, 16 threads | 0.129 [0.129-0.130] | 0.530 [0.529-0.531] | 2.986 [2.963-3.030] | 23.44 [23.27-23.47] |
| vic2d serialmud, 48 threads | **0.095** [0.094-0.133] | **0.430** [0.430-0.432] | 2.642 [2.548-2.674] | 21.80 [21.65-22.14] |
| vicflow, 48 threads | **0.078** [0.075-0.080] | **0.426** [0.417-0.494] | **1.642** [1.636-1.672] | **7.32** [7.08-7.36] |
| Peak memory: vic2d / vicflow | 0.08 / 1.07 GiB | 0.32 / 2.11 GiB | 1.28 / 6.31 GiB | 5.11 / 23.4 GiB |

### D. Thread sweeps at 4096² and 8192² (vic2d omp, vicflow)

| Threads | 8 | 12 | 16 | 20 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|
| vic2d omp, 4096² | 3.01 | 2.70 | **1.79** (C) | 2.63 | 2.71 | 2.93 | 3.64 |
| vicflow, 4096² | | | 2.64 | | | 1.79 | **1.64** (C) |
| vic2d omp, 8192² | 11.28 | | 10.48 (C) | | **10.19** | 10.23 | |
| vicflow, 8192² | | | | | | 8.17 | **7.32** (C) |

vic2d's optimum at 16 threads and 4096² is sharp (12 and 20 threads are 50 % slower) and
reproducible (5 runs); its cause was not investigated (probably how the multigrid levels,
of size 2^k + 1, split over the threads).

### Best against best

| | 1024² | 2048² | 4096² | 8192² |
|---|---|---|---|---|
| vic2d, best setting (s/step) | 0.095 | 0.430 | 1.794 | 10.19 |
| vicflow CPU, 48 threads (s/step) | 0.078 | 0.426 | 1.642 | 7.32 |
| vic2d / vicflow | 1.2 | 1.0 | 1.1 | 1.4 |

For scale: vicflow on a laptop GPU (RTX 5000 Ada Laptop, `../vic2d-comparison/`) does 4096²
in 52 ms per step, about 30× the best CPU time here.

### Where vic2d's time goes (perf, 4096², 6 steps)

`perf record -F 499 -g` of the whole run (`results/perf/`, shares of CPU cycles):

- **omp, 16 threads**: 63 % in libgomp barrier waits, 15 % in the M4' interpolation of the
  advection, 12 % in MUDPACK's relaxation (`rmd2spp_`). The multigrid solver opens about
  90 000 parallel regions per step (counted with `gompcount.c`), each on a small grid, and
  pays a barrier for each.
- **serialmud, 48 threads**: 47 % in the advection interpolation and 30 % in MUDPACK. In
  time (sample counts at 499 Hz per running thread), the run lasted 21.9 s: MUDPACK took
  about 18 s on one core, the interpolation about 42 core-seconds, under 1 s of wall time
  over 48 cores. The serial solve is most of vic2d's step.

### Same physics

max |u| after the last step, vicflow vs vic2d: +1.3 % at 1024² (30 steps, a fast flow near
the time-step limit), +0.05 % at 2048², −0.3 % at 4096², +1.7 % at 8192² (10 steps of a flow
that barely moves, max |u| ≈ 1e-4). The three vic2d builds give identical results.

## Why the laptop numbers were wrong

`../vic2d-comparison/` ran vic2d's default Linux build with `OMP_NUM_THREADS=32` on a laptop
with 32 hardware threads (8 performance cores with hyperthreading and 16 efficiency cores).
With every hardware thread taken, any other process (desktop, browser) preempts one of
them, and the whole team waits at each of MUDPACK's ~90 000 barriers per step: 207 000
involuntary context switches in 4 steps at 2048² against 540 with 24 threads, and steps of
11 to 45 s instead of 0.6 s. On the same laptop (`results/laptop_phase0.txt`,
`laptop_run_*.sh`), at 4096²:

| | 32 threads (as in the laptop benchmark) | best setting |
|---|---|---|
| vic2d omp | 272-495 s/step (2026-12-02) | 2.60 s (8 threads on the performance cores) |
| vic2d, MUDPACK serial | 6.5 s | 6.5 s (any thread count) |
| vicflow CPU | 13.0 s | 8.45 s (8 threads) |

`OMP_PROC_BIND=true` alone brought 32 threads at 2048² from 24.7 s to 0.98 s per step,
and `OMP_WAIT_POLICY=passive` to 2.6 s. An Apple M5 (macOS build, MUDPACK serial, 6
threads) does 4096² in 4.1-5.1 s per step.

## Limitations

1. **Shared machine, one socket.** Socket 0 was free of other users' work, but the other
   socket was not (two busy cores, GPU jobs), so the memory system and power budget were
   shared. No 96-thread runs.
2. **Short runs** (10-30 steps per run, 5 runs in C); stage A shows the cost per step is
   flat as the flow develops, at 1024².
3. **vic2d's settings.** Thread counts were swept (1-48 at 2048², 8-48 at 4096², 8-32 at
   8192², not every value); other OpenMP schedules, compilers (clang, icx) or a tuned
   MUDPACK were not tried.
4. **vicflow CPU** uses PyTorch's generic operations (no fused kernel on the CPU) in float32;
   float64 was not measured.
5. **No GPU line** on this machine (both GPUs were busy) and **no energy** measurement
   (RAPL needs privileges).
6. **Physics checked through max |u| only** here; see `../vic2d-comparison/` for the fields.

## Reproduce

On a Linux machine with gcc/gfortran, CMake and a Python with PyTorch:

```sh
export BENCH=$HOME/vic2d-bench PY=/path/to/python VICFLOW_SRC=/path/to/vicflow/src
mkdir -p $BENCH && cp -r /path/to/vic2d $BENCH/vic2d-src      # sources, without build/
# libpng in $BENCH/deps if its headers are missing (./configure --prefix=$BENCH/deps)
./build_vic2d.sh
for n in 1024 2048 4096 8192; do (mkdir -p $BENCH/n$n && cd $BENCH/n$n &&
  PYTHONPATH=$VICFLOW_SRC $PY $OLDPWD/../vic2d-comparison/gen_inputs.py $n $OLDPWD/../vic2d-comparison/stripes.py); done
# cores_node0.txt: one CPU per physical core of NUMA node 0, comma-separated
setsid nohup bash -c './stage_ab.sh; ./stage_c.sh; ./stage_d.sh' > $BENCH/log 2>&1 &
uv run --with matplotlib python make_figure.py $BENCH/results.jsonl comparison.png
```

The stage scripts write their logs to `$BENCH/stage_*.log` when started as in the runs
(`stage_d.sh` waits for `stage_c.log` to say "all done"). The scripts are the ones that ran,
with their paths made configurable afterwards and the user names of other processes removed
from the results.
