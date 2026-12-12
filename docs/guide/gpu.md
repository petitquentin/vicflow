# Running on a GPU

Install the `torch` extra (`pip install "vicflow[torch]"`, see
[Installation](../getting-started/installation.md)) and pick the PyTorch
backend:

```python
sim = Simulation(grid, vorticity, viscosity=1e-4, dt=0.01, backend="torch")
sim.run(100)
w = sim.to_numpy(sim.vorticity)  # a NumPy copy of a field on the GPU
```

The backend uses CUDA or Apple's MPS when available, otherwise the CPU;
`device=` picks one (`"cuda:1"`, `"cpu"`). Fields live on the device: the
properties `sim.vorticity`, `sim.density`, ... return torch tensors, and
`sim.to_numpy` copies them back. Fields given as NumPy arrays are copied to
the device.

## Precision

The PyTorch backend runs in float32 by default (Apple's MPS has no float64);
`dtype=torch.float64` works on CUDA and the CPU. The NumPy backend runs in
float64. The advection backtrace uses displacements from the nodes, so its
float32 error does not grow with the grid size.

## Fused kernels

The semi-Lagrangian advection, the most expensive part of a step, runs as
one fused native kernel on GPUs: Triton on NVIDIA (AMD/ROCm should work
through Triton but is untested), Metal on Apple Silicon. The kernel is
compiled and checked against plain PyTorch on a small case when the
backend starts. If it cannot be built or disagrees, vicflow warns
(`RuntimeWarning: fused advection kernel unavailable`) and runs the
advection in plain PyTorch, about 20 times slower. The same kernel samples
the velocity at particles. There is no fused kernel in float64 or on the
CPU.

## Step times

| Machine | 1024² | 4096² | 8192² |
|---|---|---|---|
| NVIDIA RTX 5000 Ada (Triton) | 0.32 ms | 10 ms | 43 ms |
| Apple M5 (Metal) | 2.2 ms | 45 ms | |
| vic2d on the Apple M5 (CPU, OpenMP) | ~140 ms | | |

Measured with `time_order=1`; the default `time_order=2` costs about 25 %
more. Density and color add to the advection's cost; carrying a density
and coloring it afterwards is about twice as fast as carrying RGB color.
`benchmarks/step_time.py` measures your machine:

```bash
uv run python benchmarks/step_time.py
```

## Memory

A field at 4096² takes 64 MB in float32, and each density or color channel
adds its own and its work arrays. Open boundaries need more host memory to
build their Green's function: see [Domains](domains.md#open-boundaries).
