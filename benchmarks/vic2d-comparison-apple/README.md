# vic2d vs vicflow on an Apple M5 Max (CPU threads, GPU, memory, energy)

[vic2d](https://github.com/markstock/vic2d) and vicflow compared on one machine, an Apple M5
Max, on a whole scenario: vic2d on one thread and in parallel, vicflow on the CPU (1 to 18
threads), on the GPU (Metal), and with NumPy. It records the time to solution, the time per
step, mean and peak memory, power and energy, and checks that the programs compute the same
fields. It complements [`../vic2d-comparison-server/`](../vic2d-comparison-server/) (CPU only,
a 48-core Xeon socket, no GPU). Recorded 2026-12-16 and 17.

**Summary.** On the scenario (4096², 164 steps, t = 2):

- **vicflow on the GPU takes 12 s**, against 7.2 min for vic2d at its best thread count
  (35× faster) and 19.6 min for vic2d on one thread (97×). It uses **14× less energy** than
  vic2d at its best setting (0.69 kJ against 9.8 kJ above idle).
- **vicflow on the CPU is faster than vic2d** on this machine at 4096², at every thread count:
  12.5 min against 19.6 min on one thread, 4.3 min against 7.2 min on 18 threads. Neither
  scales well past 6 threads (18 threads: 16 % parallel efficiency for both).
- **vicflow needs 6.4× (CPU) to 9× (GPU) more memory**: peak footprint 8.7 GiB on the CPU,
  12.0 GiB on the GPU, against 1.34 GiB for vic2d (86 bytes per cell against 550 to 770).
  The pure PyTorch GPU path (no fused kernel) needs 15.0 GiB and takes 7.4× longer (8.9× per step) than the
  Metal kernel.
- **Same physics while the flow is resolved in time**: after 30 steps, vorticity correlation
  0.99975 and max |u| within 0.15 % between vic2d and vicflow; every vicflow variant (NumPy
  float64, CPU float32, GPU) agrees with the others to 7e-5. Past the time-step limit (vic2d's
  Courant number reaches 176 at t = 2), the flow is chaotic and under-resolved and the runs
  decorrelate, vicflow's own float32 and float64 runs included.
- vic2d's Linux-style build (MUDPACK parallelized with OpenMP) is **counter-productive on
  macOS**: best at 2 threads, and 2.4× slower on 18 threads than on 1.

![comparison](comparison.png)

## Case

Mark Stock's img19 recipe, as in [`../vic2d-comparison/`](../vic2d-comparison/): walls,
density from the luminance of hundreds of thin color stripes, Boussinesq buoyancy, three
passive color channels, ν = κ = 1e-8, fixed time step dt = 50/n (vic2d's `-cn 50`). Both
programs read the same input PNGs (`gen_inputs.py` of `../vic2d-comparison/`, seed 19).

**The scenario**: 4096² up to t = 2, i.e. 164 steps of dt = 50/4096. No image is written
during timed runs (vic2d `-every 100000`; vicflow saves its final fields, when asked, after
its timed loop).

```sh
vic2d -x N -y N -vd 1.e-8 -t -tf temp.png -td 1.e-8 -c -cf color.png -cd 1.e-8 -cn 50 \
      -every 100000 -step S
```

vicflow runs the same scheme (`bench_vicflow.py`): `time_order=1`, `limiter="none"`,
`gravity=(0, 1)`, float32 (vic2d computes in float32) unless stated. One extra configuration
uses vicflow's defaults (`time_order=2`, `limiter="scalars"`), to show what they cost.

## Machine and software

| | |
|---|---|
| Machine | Apple Mac Studio, M5 Max: 18 CPU cores (6 "Super" + 12 "Performance"), 40-core GPU, 128 GB unified memory; on mains power |
| OS | macOS 27.2 |
| vic2d | fork `petitquentin/vic2d`, branch `fix/macos-build` at 6eab36e (upstream plus build and bug fixes); libpng 1.6.59 |
| Compilers | Apple clang 21.0.0 with Homebrew libomp 23.1.8; Homebrew gcc and gfortran 16.2.0 |
| vicflow | `dev` at 963473f; Python 3.12.16, PyTorch 2.15.0, NumPy 2.5.5 |
| Monitoring | `/usr/bin/time -l`, `proc_pid_rusage`, macmon 0.12.2 (no root needed) |

On the M5 Max, the "Super" cores are the fastest (4.6 GHz in these runs) and the
"Performance" cores the second tier (up to 3.4 GHz here). macOS schedules work on the Super
cores first: single-threaded runs use one Super core; with more than 6 threads the
Performance cores take the rest (macmon's per-cluster activity is in `results.jsonl`).

Three vic2d builds (`build_vic2d_macos.sh`):

- **macOS build** (`ser`): vic2d's own CMake Release build on macOS: Apple clang `-O3` with
  OpenMP for the C parts, gfortran `-O2 -funroll-loops -ffast-math` for MUDPACK, which stays
  serial (vic2d's CMakeLists adds `-fopenmp` to the Fortran flags only on Linux).
- **gcc build** (`gnuser`): everything with gcc/gfortran, as vic2d's Linux build, MUDPACK
  serial.
- **MUDPACK OpenMP** (`gnuomp`): the gcc build with `-fopenmp` in the Fortran flags, as
  vic2d's default Linux build: MUDPACK's OpenMP loops run in parallel.

## Method

- **One run at a time**, all programs interleaved, on an otherwise idle machine: the Podman
  VM was stopped, Spotlight indexing disabled in the work directory, and the machine kept
  awake (`caffeinate -i`). Before each run, the driver waits until no other process uses more
  than half a core; during the run, it samples every 20 s the processes above that threshold
  (`busy_during`). macOS has no thread pinning.
- **Threads**: `OMP_NUM_THREADS` (vic2d), `torch.set_num_threads` (vicflow), and
  `VECLIB_MAXIMUM_THREADS=1` for the NumPy runs (truly single-threaded: CPU time = wall time).
- **Time**: the time to solution is the wall time of the whole process (start-up, reading
  the inputs, every step). Per step: vic2d's own wall time per step (`stat.dat`, column 7),
  vicflow's `time.time()` around `sim.step()`, with `torch.mps.synchronize()` on the GPU.
  Every step's time is kept. Step statistics exclude the first two steps.
- **Memory**: the *physical footprint* (what Activity Monitor calls Memory: on Apple
  silicon it includes the GPU memory a process allocates in unified memory), sampled every
  0.25 s through `proc_pid_rusage` (mean and peak), and the peaks from `/usr/bin/time -l`.
  On the GPU, `torch.mps.driver_allocated_memory()` is also recorded.
- **Power and energy**: `macmon pipe` every 0.5 s. "Power above idle" is macmon's
  `all_power` (the whole chip, including CPU, GPU and memory) during the step loop, minus its mean in a
  60 s idle measurement taken at the start of the same phase (0.42 to 0.65 W). "Energy above
  idle" = that power × the time of the step loop (the sum of the step times). The final
  fields of repetition 1 are saved after the timed loop, which adds about 0.04 s to its time
  to solution. macmon measures the whole machine, not
  the process; the machine was otherwise idle.
- **Phases** (`phase1.sh` to `phase4.sh`, chained by `campaign.sh`; driver `run.py`):
  1. calibration: 10 steps of every configuration at 4096²;
  2. thread scaling at 4096², 20 steps, 1 to 18 threads, all vic2d builds and vicflow CPU;
     the fastest thread count of each program is used afterwards (`best_threads.py`:
     18 threads for both serial-MUDPACK builds and vicflow, 2 for MUDPACK OpenMP);
  3. **the scenario**: 3 repetitions of each configuration (5 on the GPU), interleaved; the
     NumPy and MUDPACK OpenMP runs once;
  4. grid sizes, 1024² to 8192² (100 steps up to 2048², 30 beyond), 12288² on the GPU only.
- **Accuracy** (`accuracy.sh`, not timed): the final fields (vorticity, density, color) of
  every configuration at steps 30 and 60, and at the end of the scenario, against vic2d's
  images (16-bit vorticity and color, 8-bit density) and against vicflow's NumPy float64 run
  (`compare_fields.py`).

## Results

### The scenario: 4096², 164 steps (t = 2)

Median of the runs (in brackets: their range; s/step: mean over steps 3 to 164, and the 5th
to 95th percentiles of the single steps):

| Configuration | Runs | Time to solution | s/step [p5-p95] | Speed-up vs vic2d 1 thread | Peak memory | Mean memory | Power above idle | Energy above idle |
|---|---|---|---|---|---|---|---|---|
| **vicflow GPU (MPS + Metal kernel)** | 5 | **12 s** [12-12] | 0.060 [0.059-0.062] | **97×** | 12.0 GiB | 10.2 GiB | 69 W | **0.69 kJ** (4.2 J/step) |
| vicflow GPU, vicflow's defaults (order 2, limiter) | 5 | 13 s [13-13] | 0.063 [0.062-0.065] | 93× | 12.0 GiB | 10.2 GiB | 70 W | 0.73 kJ (4.4 J/step) |
| vicflow GPU, pure PyTorch (no fused kernel) | 5 | 90 s [90-90] | 0.534 [0.532-0.536] | 13× | 15.0 GiB | 14.7 GiB | 80 W | 7.0 kJ (43 J/step) |
| **vicflow CPU, 18 threads** | 3 | **4.3 min** [4.3-4.3] | 1.56 [1.52-1.66] | 4.5× | 8.7 GiB | 7.3 GiB | 50 W | 12.7 kJ (78 J/step) |
| **vic2d, macOS build, 18 threads** | 3 | **7.2 min** [7.2-7.2] | 2.59 [1.23-3.23] | 2.7× | 1.34 GiB | 1.34 GiB | 23 W | **9.8 kJ** (60 J/step) |
| vic2d, gcc build, 18 threads | 3 | 7.3 min [7.3-7.3] | 2.63 [1.24-3.24] | 2.7× | 1.34 GiB | 1.34 GiB | 23 W | 10.0 kJ (61 J/step) |
| **vicflow CPU, 1 thread** | 3 | **12.5 min** [12.5-12.5] | 4.55 [4.31-4.98] | 1.6× | 8.7 GiB | 7.2 GiB | 22 W | 16.5 kJ (101 J/step) |
| vic2d, MUDPACK OpenMP, 2 threads | 1 | 14.8 min | 5.38 [4.13-6.42] | 1.3× | 1.34 GiB | 1.34 GiB | 17 W | 15.4 kJ (94 J/step) |
| **vic2d, macOS build, 1 thread** | 3 | **19.6 min** [19.6-19.7] | 7.15 [5.78-7.80] | 1 | 1.34 GiB | 1.34 GiB | 13 W | 14.8 kJ (90 J/step) |
| vicflow NumPy, float64 (the reference) | 1 | 59.4 min | 21.7 [21.5-22.2] | 0.33× | 12.1 GiB | 9.7 GiB | 17 W | 58.9 kJ (359 J/step) |
| vicflow NumPy, float32 | 1 | 61.0 min | 22.3 [22.1-22.6] | 0.32× | 9.0 GiB | 7.4 GiB | 16 W | 58.4 kJ (356 J/step) |

The repetitions agree within 1.1 %. Start-up (imports, inputs, Metal kernel check) takes 2
to 3 s for vicflow, about 1 s for vic2d; the rest of vic2d's "init" column (time to
solution minus the sum of its step times) is about 0.02 s per step that vic2d's own step
timer leaves out (its statistics), so its s/step is underestimated by about 1 %. vic2d's
step cost varies by 2.6× from step to step (MUDPACK iterates to a tolerance: 1.2 to 3.2 s on
18 threads), vicflow's by 15 % (5th to 95th percentile).

Memory per grid cell (peak footprint / 4096²): vic2d 86 bytes; vicflow CPU 554; vicflow GPU
770 (of which 545 allocated by the Metal driver); pure PyTorch GPU 960; NumPy float64 777,
float32 573. vicflow's footprint is flat over the run: it is the working set of a step, not
a start-up peak. The defaults (second-order time stepping, limiter) cost 5 % on the GPU.

### Thread scaling at 4096² (20 steps)

Mean s/step over steps 3-20 (in brackets: parallel efficiency against 1 thread, CPU use =
user + sys / wall):

| Threads | vicflow CPU | vic2d, macOS build | vic2d, gcc build | vic2d, MUDPACK OpenMP |
|---|---|---|---|---|
| 1 | 4.30 (100 %, 100 %) | 7.08 (100 %, 100 %) | 7.00 (100 %, 100 %) | 6.97 (100 %, 100 %) |
| 2 | 3.23 (67 %, 155 %) | 4.65 (76 %, 151 %) | 4.67 (75 %, 150 %) | **5.03** (69 %, 168 %) |
| 4 | 2.22 (48 %, 248 %) | 3.49 (51 %, 207 %) | 3.53 (50 %, 203 %) | 5.73 (30 %, 217 %) |
| 6 | 1.94 (37 %, 332 %) | 3.07 (38 %, 236 %) | 3.12 (37 %, 230 %) | 6.24 (19 %, 256 %) |
| 8 | 1.80 (30 %, 410 %) | 2.85 (31 %, 253 %) | 2.91 (30 %, 247 %) | 8.93 (10 %, 297 %) |
| 12 | 1.60 (22 %, 566 %) | 2.64 (22 %, 274 %) | 2.70 (22 %, 267 %) | 11.96 (5 %, 381 %) |
| 18 | **1.54** (16 %, 773 %) | **2.50** (16 %, 290 %) | **2.57** (15 %, 284 %) | 16.60 (2 %, 412 %) |

- **vic2d** is limited by its serial part (MUDPACK, serial in these builds): it never uses
  more than 3 cores' worth of CPU. Apple clang and gcc builds are within 3 %.
- **vicflow CPU** keeps nearly 8 cores busy on 18 threads but gains little past 6 threads
  (the Super cores); memory bandwidth is the likely limit (not measured).
- **MUDPACK with OpenMP** (vic2d's default on Linux) slows down with every thread past 2:
  193 million involuntary context switches in 20 steps on 18 threads, against 27 000 for
  the macOS build. Do not use this build on macOS.

### Grid sizes

s/step and peak memory; 100 steps at 1024² and 2048², 30 at 4096² and beyond (the first,
cheaper steps of vic2d: compare 2.3 s at 4096² with 2.59 s over the scenario):

| Configuration | 1024² | 2048² | 4096² | 8192² | 12288² |
|---|---|---|---|---|---|
| vic2d, macOS build, 1 thread | 0.314 s, 0.09 GiB | 1.34 s, 0.34 GiB | 6.87 s, 1.34 GiB | 31.1 s, 5.4 GiB | |
| vic2d, macOS build, 18 threads | **0.054 s**, 0.09 GiB | **0.284 s**, 0.34 GiB | 2.30 s, 1.34 GiB | 12.6 s, 5.4 GiB | |
| vicflow CPU, 1 thread | 0.258 s, 0.68 GiB | 1.08 s, 2.3 GiB | 4.31 s, 8.7 GiB | 17.2 s, 34 GiB | |
| vicflow CPU, 18 threads | 0.111 s, 0.68 GiB | 0.391 s, 2.3 GiB | **1.53 s**, 8.7 GiB | **6.2 s**, 34 GiB | |
| vicflow GPU (Metal) | **0.0034 s**, 1.6 GiB | **0.0122 s**, 3.4 GiB | **0.060 s**, 12.0 GiB | **0.243 s**, 44 GiB | **0.661 s**, 94 GiB |
| vicflow NumPy float64 | 1.35 s, 0.83 GiB | 5.32 s, 3.2 GiB | | | |

On 18 threads vic2d is faster than vicflow CPU up to 2048² (2× at 1024²), slower from 4096²
on: its cost grows faster than the number of cells. vicflow's costs grow like the number of
cells. The GPU is 16 to 25× faster than the best CPU setting, and reaches 12288² (151
million cells) in 94 GiB.

### Same physics

Final fields against vic2d's images (vorticity and color in 16 bits, `-vscale 400` at steps
30 and 60: no clipping; density in 8 bits, which vic2d always uses for it)
and against vicflow's NumPy float64 run; correlation, and rms difference relative to the rms
of the reference. "vicflow" is every run with vic2d's scheme (NumPy, CPU, GPU with and
without the fused kernel); the run with vicflow's defaults is a different scheme and is left
out:

| | Courant number (vic2d) | max \|u\|: vic2d / vicflow | vicflow vs vic2d: vorticity | density | color | vicflow variants vs NumPy float64: vorticity |
|---|---|---|---|---|---|---|
| step 30 (t = 0.37) | 1.7 | 0.03305 / 0.03300 | corr 0.99975, 2.2 % | corr 0.99998, 0.6 % | corr 1.0000, 0.04 % | corr 1.0000, 0.007 % |
| step 60 (t = 0.73) | 7.7 | 0.1544 / 0.1510 | corr 0.874, 50 % | corr 0.996, 8.7 % | corr 0.9986, 3.2 % | corr 0.99996, 0.9 % |
| step 164 (t = 2) | 176 | 3.5 / 10.0-11.5 | not comparable (vic2d's image saturates) | corr 0.72-0.78 | corr 0.90-0.92 | corr 0.29-0.53 |

- **While the time step resolves the flow** (Courant number below a few cells), vicflow
  reproduces vic2d: at step 30 the fields agree to 2 % in vorticity (which lives in thin
  layers, where a small shift makes a large difference) and better in color; the density
  difference (0.6 %) is that of vic2d's 8-bit image (rms of the rounding: 0.0023, measured
  0.0021), so it only bounds the true difference. The
  vicflow variants agree with one another to roundoff (float32 against float64): CPU, GPU
  with and without the fused kernel give the same fields.
- **From step 60**, vic2d and vicflow drift apart in vorticity (correlation 0.87; density and
  color still 0.996 and 0.999) while the vicflow variants stay together: the difference is
  in the discretization, not in roundoff. Where it comes from is not established here;
  MUDPACK's iterative Poisson solve (to a tolerance) against vicflow's exact FFT solve is
  one candidate.
- **At t = 2** the fixed step is far beyond the stability of the flow (Courant number 176,
  vorticity maxima of 8 900 in vic2d, from its `stat.dat` in `results/`, and 32 000 to
  40 000 in vicflow): every run differs
  from every other, vicflow's float32 and float64 runs included. The color fields remain
  correlated (0.9), but numerically only the cost is meaningful there. vicflow's defaults (second-order time stepping and a limiter on
  the scalars) keep this flow bounded (max |u| = 1.05 at t = 2), which is why they are the
  defaults.

The per-pair numbers are in `results/fields-*.json`.

## Limitations

1. **No thread pinning on macOS.** The scheduler places threads (Super cores first);
   per-cluster activity is recorded, not controlled.
2. **Other processes.** macOS ran its own services during some runs; each run records them
   (`busy_during`: processes above 20 % of a core, sampled every 20 s, without the driver's
   own Python, which the before/after snapshots `busy_processes` do list). Notable: Spotlight
   (`corespotlightd`) at up to 2.6 cores in one sample of `p3-ser-t1-r2` and 1.3 cores in
   `p3-np64-r1`; a malware scan (`XProtect`, about one core in eight samples, plus `trustd`)
   during `p4-np64-n2048`; single samples of system services (`mediaanalysisd`, `launchd`,
   `PerfPowerServices`, Metal's shader compiler) at 0.2 to 0.7 core in seven other runs. All
   are single-threaded runs or short samples on an 18-core machine; where a repetition or the
   calibration exists, the times agree within 1 %, and the runs are kept (`p4-np64-n2048`
   has no counterpart to check against). `results/discarded.jsonl` holds three runs left out:
   `p2-gnuser-t6` and `p2-gnuomp-t6`, complete but run while another job used the machine
   (both redone in `phase2b.sh`), and `p3-np64-r1`, cut by a pause the user asked for and run
   again. The campaign was paused twice for other work on the machine.
3. **Run lengths.** The scenario is short on the GPU (12 s): the power and energy values of
   the GPU runs average over 20 macmon samples. Thread and size sweeps use 20 to 100 steps
   from the start of the flow; vic2d's step cost depends on which steps are measured.
4. **macmon measures the whole machine**, not the process; the idle value is subtracted, and
   memory power is included in `all_power` (the whole computer's `sys_power` is in
   `results/summary.csv`).
5. **vic2d's settings.** Only the three builds above; other compilers, OpenMP schedules or
   MUDPACK tolerances were not tried. vicflow CPU uses PyTorch's generic operations (no fused
   kernel on the CPU).
6. **No low-memory mode** exists in vicflow yet; the memory figures are those of the current
   code. Accuracy is compared on one scenario, at three times.

## Results files

- `results/results.jsonl`: one JSON line per run, every step's time, memory, CPU, power,
  per-cluster activity, other busy processes; `results/discarded.jsonl`: runs left out (see
  Limitations).
- `results/tables.md`, `results/summary.csv`: the tables, regenerated by `make_table.py`.
- `results/memory.csv.gz`, `results/power.csv.gz`: the memory (0.25 s) and power (0.5 s)
  series of every run (`pack_series.py`).
- `results/fields-*.json`: the field comparisons; `results/vic2d-stat-p3-ser-t18-r1.dat`: vic2d's
  own per-step log of one scenario run (time, kinetic energy, max vorticity, max velocity,
  Courant number, step time); `results/*.log`: the campaign logs.

## Reproduce

On an Apple silicon Mac with Homebrew and a vicflow checkout with its environment (`uv sync`):

```sh
brew install gcc cmake libpng libomp macmon
export BENCH=$HOME/vic2d-bench-apple VICFLOW_PY=/path/to/vicflow/.venv/bin/python
here=$PWD
mkdir -p $BENCH && touch $BENCH/.metadata_never_index      # no Spotlight indexing
git clone -b fix/macos-build https://github.com/petitquentin/vic2d $BENCH/vic2d-src
./build_vic2d_macos.sh
for n in 1024 2048 4096 8192 12288; do
  mkdir -p $BENCH/n$n && (cd $BENCH/n$n && $VICFLOW_PY \
    $here/../vic2d-comparison/gen_inputs.py $n $here/../vic2d-comparison/stripes.py)
done
nohup caffeinate -i bash -c "bash phase1.sh; bash phase2.sh; bash campaign.sh" > $BENCH/log 2>&1 &
# about 15 hours later, when the log says "campaign done":
SER_BEST=18 bash accuracy.sh
python3 make_table.py $BENCH/results.jsonl summary.csv
uv run --with matplotlib python make_figure.py $BENCH/results.jsonl comparison.png
```

`campaign.sh` runs `phase2b.sh` (the end of the thread sweep after an interruption) before
phases 3 and 4; on an uninterrupted run, `phase2.sh` alone covers it and `phase2b.sh`
repeats a few runs. These are the scripts that ran.
