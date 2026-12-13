# vic2d vs vicflow on a server CPU

The CPU comparison of [vic2d](https://github.com/markstock/vic2d) and vicflow redone on one
socket of a server, with thread sweeps, pinned threads, long and repeated runs. It replaces
the CPU part of the laptop benchmark in [`../vic2d-comparison/`](../vic2d-comparison/), whose
vic2d timings were wrong (see [Why the laptop numbers were wrong](#why-the-laptop-numbers-were-wrong)).
Recorded 2026-12-13.

**Summary.** Each program at its best thread count on one 48-core socket, averaged over long
runs, vicflow CPU is 1.2× to 1.4× faster than vic2d from 1024² to 8192². It gets there by
using all 48 cores; vic2d gains little past 16. Single-threaded, vic2d is 3.1× faster, and on
8 laptop cores it was 3 to 5× faster in short runs. vicflow uses 4.6 to 13× more memory.

Two things about vic2d matter for any timing of it:

- its cost per step varies by up to 2× from step to step, because its multigrid Poisson
  solver (MUDPACK) iterates to a tolerance, 1 to 10 cycles (vic2d's log line "solved in 0
  cycles" is wrong: the count is not passed back to C). Short runs can land on cheap or
  expensive steps, so the headline numbers are means over 30 to 100 steps;
- on Linux its default build parallelizes MUDPACK with OpenMP, which helps up to about 16
  threads and hurts beyond, and is catastrophic when every hardware thread is taken.

![comparison](comparison.png)

## Case

As in `../vic2d-comparison/`: Mark Stock's img19 recipe (walls, density from the luminance
of hundreds of thin color stripes, Boussinesq buoyancy, three passive color channels), at
1024² to 8192², fixed time step dt = 50/n (vic2d's `-cn 50`), ν = κ = 1e-8. vicflow runs the
same scheme: `time_order=1`, `limiter="none"`, float32 (vic2d computes in float32), the
PyTorch backend on the CPU. vicflow's Poisson solve is an FFT, with a fixed cost. Both read
the same input PNGs (`gen_inputs.py` of `../vic2d-comparison/`, seed 19).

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

The machine is shared. All our runs used socket 0, which no one else used during them; each
run records the CPUs that other users' processes kept busy (`other_users_busy_cpus`: a few on
socket 1 during stages A to D, none during E).

Three vic2d builds (`build_vic2d.sh`):

- **omp**: vic2d's own CMake Release build (`-O2 -funroll-loops -ffast-math`, `USE_OMP=ON`).
  On Linux its CMakeLists also adds `-fopenmp` to the Fortran flags, so MUDPACK runs its 47
  `!$OMP` loops in parallel. On macOS it does not.
- **serialmud**: the same, with `-fopenmp` removed from the Fortran flags only (MUDPACK
  serial, the C parts parallel), as vic2d builds on macOS.
- **native**: omp with `-O3 -march=native` (AVX-512).

## Method

- **Pinning**: `t` threads on the first `t` physical cores of socket 0 (`taskset`, one CPU per
  core, no hyperthreads), `OMP_PLACES=cores OMP_PROC_BIND=close`; memory lands on node 0 by
  first touch. vicflow: `torch.set_num_threads(t)` and the same `taskset`.
- **Time per step**: vic2d's own wall time per step (`stat.dat`, column 7, `gettimeofday`);
  vicflow's `time.time()` around `sim.step()`. Every step's time is kept
  (`results/results.jsonl`, one JSON line per run). Peak memory and CPU use from
  `/usr/bin/time -v`.
- **Stages** (`stage_ab.sh`, `stage_c.sh`, `stage_d.sh`, `stage_e.sh`, driver `run.sh`):
  - **A**: 1500 steps at 1024², 8 threads: does the cost change as the flow develops?
  - **B**: thread sweep at 2048² (1 to 48 threads, 12 steps), all builds and vicflow.
  - **C**: sizes 1024² to 8192², short runs (30, 20, 20, 10 steps), 5 repetitions.
  - **D**: thread sweeps at 4096² (12 steps) and 8192² (6 steps), and `perf record` of vic2d.
  - **E**: long runs (100, 100, 60 steps at 1024², 2048², 4096²; 30 steps at 8192²), the
    best settings from B to D, 3 repetitions (1 at 8192²), programs interleaved. **The
    headline numbers**: per run, the mean time of steps 3 to the end; across runs, the median.
- Stages B to D report, per run, the median of the steps from the third on. With vic2d's
  step-to-step variation, they are good for comparing settings within one stage (same steps,
  deterministic runs) but not for absolute timings.

## Results

### E. Each program at its best setting, long runs

Mean seconds per step (median of the runs; in brackets, the fastest and slowest single steps,
steps 3 on):

| | 1024² (100 steps) | 2048² (100) | 4096² (60) | 8192² (30) |
|---|---|---|---|---|
| vic2d omp, 16 threads | 0.207 [0.16-0.27] | 0.513 [0.40-0.82] | **2.033** [1.44-2.81] | 9.17 [6.07-10.45] |
| vic2d omp, 24 threads | | | 2.384 [1.70-3.27] | **8.92** [5.52-10.30] |
| vic2d serialmud, 48 threads | **0.107** [0.08-0.25] | **0.509** [0.29-0.79] | 2.799 [1.55-3.32] | |
| **vicflow, 48 threads** | **0.077** [0.06-0.11] | **0.418** [0.40-0.45] | **1.688** [1.62-1.98] | **7.18** [7.10-7.40] |
| vic2d best / vicflow | 1.4 | 1.2 | 1.2 | 1.2 |
| Peak memory: vic2d / vicflow | 0.08 / 1.07 GiB | 0.32 / 2.11 GiB | 1.28 / 6.31 GiB | 5.11 / 23.4 GiB |

The three runs of each setting agree within 4 % (one vic2d serialmud run at 1024²: 24 %
slower).
At 8192², one run each. The middle panel of the figure shows one run at 4096²: vic2d's steps
jump between levels (MUDPACK's cycle count), vicflow's settle after about 10 steps.

### A. The cost per step as the flow develops

Median seconds per step at 1024², 8 threads, by range of steps:

| Steps | 2-20 | 20-50 | 50-100 | 100-130 | 130-300 | 300-800 | 800-1500 |
|---|---|---|---|---|---|---|---|
| vic2d (omp) | 0.232 | 0.199 | 0.185 | 0.185 | | | |
| vicflow | 0.178 | 0.186 | 0.196 | 0.205 | 0.212 | 0.214 | 0.201 |

No trend beyond 25 %. With the fixed `-cn 50` step at 1024² (dt ≈ 0.05), this flow is not
resolved in time: max |u| passes 1 around step 40 and the Courant number reaches hundreds of
cells. vic2d crashed (segmentation fault) at step 134, at a Courant number of 1400; vicflow
ran on. Only the cost is meaningful past step 40. The same holds, later, for the long runs at
1024² and 2048² in stage E.

### B. Thread scaling at 2048² (one run of 12 steps per point)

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

`-O3 -march=native` gives no consistent gain (faster than omp at 2 to 8 threads, slower from
16 on) and is never better than serialmud. With MUDPACK serial, from 8 threads on, vic2d's
CPU use stays at 3 to 8 cores (312-826 %): the serial solve dominates.

### C and D. Short runs

Median of 5 runs (C; 30, 20, 20, 10 steps), seconds per step:

| | 1024² | 2048² | 4096² | 8192² |
|---|---|---|---|---|
| vic2d omp, 16 threads | 0.227 | 0.688 | 1.794 | 10.48 |
| vic2d serialmud, 16 threads | 0.129 | 0.530 | 2.986 | 23.44 |
| vic2d serialmud, 48 threads | 0.095 | 0.430 | 2.642 | 21.80 |
| vicflow, 48 threads | 0.078 | 0.426 | 1.642 | 7.32 |

Repetitions mostly agree within 3 % (outliers: one vic2d serialmud run at 1024², +41 %; one
vicflow run at 2048², +18 %): vic2d's cheap and expensive steps fall at the same steps in
every repetition. But the values depend on which steps the window covers:
compare the 4096² row with stage E. Thread sweeps of vic2d omp (D, one run each, 12 steps at
4096² and 6 at 8192²; the 16-thread values are from C, over 20 and 10 steps):

| Threads | 8 | 12 | 16 | 20 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|
| vic2d omp, 4096² | 3.01 | 2.70 | 1.79 (C) | 2.63 | 2.71 | 2.93 | 3.64 |
| vic2d omp, 8192² | 11.28 | | 10.48 (C) | | 10.19 | 10.23 | |
| vicflow, 4096² | | | 2.64 | | | 1.79 | 1.64 (C) |

16 threads was the best vic2d setting tried at 4096²; over the same 60 steps (E), 24
threads is 17 % slower. Why 16 does well was not investigated (perhaps how the multigrid
levels, of size 2^k + 1, split over the threads).

### Where vic2d's time goes (perf, 4096², 6 steps)

`perf record -F 499 -g` of a whole run (`results/perf/`: shares of CPU cycles in `*_n4096.txt`,
sample counts in `*_samples.txt`):

- **omp, 16 threads**: 62 % of the samples are in libgomp's barrier waits; the M4'
  interpolation of the advection takes 15 % of the cycles, MUDPACK's relaxation
  (`rmd2spp_`) 11 %. MUDPACK opens about 90 000 parallel regions per step on small grids
  (`results/gomp_counts_laptop_2048.txt`, counted with `gompcount.c`), each ending in a
  barrier.
- **serialmud, 48 threads**: of the run's 21.9 s, MUDPACK took about 18 s on one core
  (9031 samples at 499 Hz), the interpolation about 42 core-seconds spread over 48 cores
  (about 1 s). The serial solve is most of vic2d's step. (In cycles the shares are 30 % and
  47 %, probably because a core running alone runs at a higher clock.)

### Same physics

max |u| after the last step, vicflow vs vic2d: within 0.3 % after 20 steps at 2048² and
4096² (C), 2.2 % after 60 steps at 4096² and 30 at 8192² (E), 1.7 % after 10 steps at 8192².
Past the time-step limit (stage E at 1024² and 2048², Courant numbers above 100) the two
programs, and vic2d's own builds, part ways, as expected of a chaotic, under-resolved flow.
The fields themselves were compared in `../vic2d-comparison/`.

## Why the laptop numbers were wrong

`../vic2d-comparison/` ran vic2d's default Linux build with `OMP_NUM_THREADS=32` on a laptop
with 32 hardware threads (8 performance cores with hyperthreading and 16 efficiency cores).
With every hardware thread taken, any other process (desktop, browser) preempts one of
them, and the whole team waits at each of MUDPACK's ~90 000 barriers per step: 207 000
involuntary context switches in 4 steps at 2048² against 540 with 24 threads, and steps of
11 to 45 s instead of 0.6 s. On the same laptop (`results/laptop_phase0.txt`,
`laptop_run_*.sh`; runs of 4 or 5 steps, mean of steps 3 and 4), at 4096²:

| | 32 threads (as in the laptop benchmark) | best setting |
|---|---|---|
| vic2d omp | 272-495 s/step (2026-12-02) | 2.60 s (8 threads on the performance cores) |
| vic2d, MUDPACK serial | 6.5 s | 6.5 s (any thread count) |
| vicflow CPU | 13.0 s | 8.45 s (8 threads) |

`OMP_PROC_BIND=true` alone brought 32 threads at 2048² from 24.7 s to 0.98 s per step,
and `OMP_WAIT_POLICY=passive` to 2.6 s. An Apple M5 (macOS build, MUDPACK serial, 6
threads) does 4096² in 4.1-5.1 s per step.

## Limitations

1. **Shared machine, one socket.** Socket 0 was free of other users' work; socket 1 was not
   always, and the memory system and power budget are shared. No 96-thread runs.
2. **Run lengths.** 30 to 100 steps in E (3 runs; 1 at 8192²), from the same initial
   condition; the art runs this recipe is for last thousands of steps, over which MUDPACK's
   cycle count may differ.
3. **vic2d's settings.** Thread counts were swept (1-48 at 2048², 8-48 at 4096², 8-32 at
   8192², not every value); other OpenMP schedules, compilers (clang, icx), MUDPACK
   tolerances or a vic2d with a fixed number of cycles were not tried.
4. **vicflow CPU** uses PyTorch's generic operations (no fused kernel on the CPU) in float32;
   float64 was not measured.
5. **No GPU line** on this machine (both GPUs were busy) and **no energy** measurement
   (RAPL needs privileges). For scale: vicflow on a laptop GPU (RTX 5000 Ada Laptop,
   `../vic2d-comparison/`) does 4096² in 52 ms per step, about 30× faster than the best CPU
   time here, on a different machine.
6. **Physics checked through max |u| only** here; see `../vic2d-comparison/` for the fields.

## Reproduce

From this directory, on a Linux machine with gcc/gfortran, CMake and a Python with PyTorch:

```sh
export BENCH=$HOME/vic2d-bench PY=/path/to/python VICFLOW_SRC=/path/to/vicflow/src
here=$PWD
mkdir -p $BENCH && cp -r /path/to/vic2d $BENCH/vic2d-src      # sources, without build/
# if libpng's headers are missing: build libpng with ./configure --prefix=$BENCH/deps
./build_vic2d.sh
for n in 1024 2048 4096 8192; do
  mkdir -p $BENCH/n$n && (cd $BENCH/n$n && PYTHONPATH=$VICFLOW_SRC $PY \
    $here/../vic2d-comparison/gen_inputs.py $n $here/../vic2d-comparison/stripes.py)
done
# one CPU per physical core of NUMA node 0, comma-separated
python3 -c '
def cpus(s): return [c for p in s.strip().split(",") for a, _, b in [p.partition("-")] for c in range(int(a), int(b or a) + 1)]
node = cpus(open("/sys/devices/system/node/node0/cpulist").read())
first = sorted({min(cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read())) for c in node})
print(",".join(map(str, first)))' > $BENCH/cores_node0.txt
setsid nohup bash -c "./stage_ab.sh > $BENCH/stage_ab.log 2>&1; ./stage_c.sh > $BENCH/stage_c.log 2>&1;
  ./stage_d.sh > $BENCH/stage_d.log 2>&1; ./stage_e.sh > $BENCH/stage_e.log 2>&1" &
# when $BENCH/stage_e.log says "all done" (a few hours later):
uv run --with matplotlib python make_figure.py $BENCH/results.jsonl comparison.png
```

The scripts are the ones that ran, with their paths made configurable afterwards and the
user names of other processes removed from the results. The perf profiles (`stage_d.sh`)
need `perf` and `kernel.perf_event_paranoid` ≤ 2.
