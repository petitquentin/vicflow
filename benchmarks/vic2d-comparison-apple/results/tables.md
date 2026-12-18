## Scenario: 4096², 164 steps (t = 2)

| Configuration | Runs | Time to solution [range] | Init | s/step mean [p5-p95] | Speed-up vs vic2d 1 thread | Peak memory | Mean memory | Power above idle | Energy above idle | max \|u\| |
|---|---|---|---|---|---|---|---|---|---|---|
| vicflow, NumPy, float32 | 1 | 61.0 min [61.0 min-61.0 min] | 3.2 s | 22.312 [22.108-22.582] | 0.3× | 8.95 GiB | 7.43 GiB | 16.0 W | 58.43 kJ (356.3 J/step) | 10.7048 |
| vicflow, NumPy, float64 | 1 | 59.4 min [59.4 min-59.4 min] | 3.1 s | 21.712 [21.467-22.155] | 0.3× | 12.14 GiB | 9.67 GiB | 16.6 W | 58.93 kJ (359.3 J/step) | 11.2439 |
| vic2d (macOS build: clang, MUDPACK serial), 1 thread | 3 | 19.6 min [19.6 min-19.7 min] | 4.8 s | 7.149 [5.782-7.800] | 1.0× | 1.34 GiB | 1.34 GiB | 12.6 W | 14.82 kJ (90.4 J/step) | 3.5173 |
| vic2d (gcc, MUDPACK OpenMP, as on Linux), 2 threads | 1 | 14.8 min [14.8 min-14.8 min] | 4.2 s | 5.375 [4.125-6.420] | 1.3× | 1.34 GiB | 1.34 GiB | 17.4 W | 15.41 kJ (94.0 J/step) | 4.8060 |
| vicflow, PyTorch CPU, float32, 1 thread | 3 | 12.5 min [12.5 min-12.5 min] | 2.8 s | 4.554 [4.307-4.980] | 1.6× | 8.66 GiB | 7.22 GiB | 22.1 W | 16.52 kJ (100.7 J/step) | 11.4817 |
| vic2d (gcc, MUDPACK serial), 18 threads | 3 | 7.3 min [7.3 min-7.3 min] | 4.0 s | 2.625 [1.237-3.236] | 2.7× | 1.34 GiB | 1.34 GiB | 23.3 W | 10.04 kJ (61.2 J/step) | 3.5242 |
| vic2d (macOS build: clang, MUDPACK serial), 18 threads | 3 | 7.2 min [7.2 min-7.2 min] | 4.8 s | 2.593 [1.234-3.233] | 2.7× | 1.34 GiB | 1.34 GiB | 22.9 W | 9.76 kJ (59.5 J/step) | 3.5173 |
| vicflow, PyTorch CPU, float32, 18 threads | 3 | 4.3 min [4.3 min-4.3 min] | 2.6 s | 1.562 [1.517-1.655] | 4.5× | 8.66 GiB | 7.25 GiB | 49.7 W | 12.73 kJ (77.6 J/step) | 11.4817 |
| vicflow, GPU (MPS, pure PyTorch) | 5 | 90 s [90 s-90 s] | 2.0 s | 0.534 [0.532-0.536] | 13.1× | 15.02 GiB | 14.69 GiB | 80.1 W | 7.01 kJ (42.8 J/step) | 10.9807 |
| vicflow, GPU, vicflow's defaults (order 2, limiter) | 5 | 13 s [13 s-13 s] | 2.0 s | 0.063 [0.062-0.065] | 93.4× | 12.02 GiB | 10.19 GiB | 69.8 W | 0.73 kJ (4.4 J/step) | 1.0463 |
| vicflow, GPU (MPS + Metal kernel) | 5 | 12 s [12 s-12 s] | 2.0 s | 0.060 [0.059-0.062] | 97.1× | 12.02 GiB | 10.15 GiB | 69.3 W | 0.69 kJ (4.2 J/step) | 10.0301 |

## Thread scaling: 4096², 20 steps, s/step (mean of steps 3-20)

| Threads | vicflow, PyTorch CPU, float32 | vic2d (gcc, MUDPACK OpenMP, as on Linux) | vic2d (gcc, MUDPACK serial) | vic2d (macOS build: clang, MUDPACK serial) |
|---|---|---|---|---|
| 1 | 4.30 (100 %, 100 % CPU) | 6.97 (100 %, 100 % CPU) | 7.00 (100 %, 100 % CPU) | 7.08 (100 %, 100 % CPU) |
| 2 | 3.23 (67 %, 155 % CPU) | 5.03 (69 %, 168 % CPU) | 4.67 (75 %, 150 % CPU) | 4.65 (76 %, 151 % CPU) |
| 4 | 2.22 (48 %, 248 % CPU) | 5.73 (30 %, 217 % CPU) | 3.53 (50 %, 203 % CPU) | 3.49 (51 %, 207 % CPU) |
| 6 | 1.94 (37 %, 332 % CPU) | 6.24 (19 %, 256 % CPU) | 3.12 (37 %, 230 % CPU) | 3.07 (38 %, 236 % CPU) |
| 8 | 1.80 (30 %, 410 % CPU) | 8.93 (10 %, 297 % CPU) | 2.91 (30 %, 247 % CPU) | 2.85 (31 %, 253 % CPU) |
| 12 | 1.60 (22 %, 566 % CPU) | 11.96 (5 %, 381 % CPU) | 2.70 (22 %, 267 % CPU) | 2.64 (22 %, 274 % CPU) |
| 18 | 1.54 (16 %, 773 % CPU) | 16.60 (2 %, 412 % CPU) | 2.57 (15 %, 284 % CPU) | 2.50 (16 %, 290 % CPU) |

In brackets: parallel efficiency against 1 thread, CPU use (user + sys / wall).

## Grid sizes: s/step, peak memory

| Configuration | 1024² | 2048² | 4096² | 8192² | 12288² |
|---|---|---|---|---|---|
| vicflow, PyTorch CPU, float32, 1 thread | 0.258 s, 0.68 GiB | 1.08 s, 2.30 GiB | 4.31 s, 8.66 GiB | 17.2 s, 34.07 GiB |  |
| vicflow, PyTorch CPU, float32, 18 threads | 0.111 s, 0.68 GiB | 0.391 s, 2.30 GiB | 1.53 s, 8.66 GiB | 6.2 s, 34.07 GiB |  |
| vicflow, GPU (MPS + Metal kernel) | 0.0034 s, 1.57 GiB | 0.0122 s, 3.39 GiB | 0.0602 s, 12.02 GiB | 0.243 s, 43.54 GiB | 0.661 s, 94.42 GiB |
| vicflow, NumPy, float64 | 1.35 s, 0.83 GiB | 5.32 s, 3.24 GiB |  |  |  |
| vic2d (macOS build: clang, MUDPACK serial), 1 thread | 0.314 s, 0.09 GiB | 1.34 s, 0.34 GiB | 6.87 s, 1.34 GiB | 31.1 s, 5.43 GiB |  |
| vic2d (macOS build: clang, MUDPACK serial), 18 threads | 0.0538 s, 0.09 GiB | 0.284 s, 0.34 GiB | 2.3 s, 1.34 GiB | 12.6 s, 5.43 GiB |  |

