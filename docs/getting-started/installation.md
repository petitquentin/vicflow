# Installation

vicflow needs Python 3.11 or later (tested up to 3.14). It is on [PyPI](https://pypi.org/project/vicflow/):

```bash
pip install vicflow            # NumPy backend (CPU)
pip install "vicflow[torch]"   # adds the PyTorch backend: CUDA, Apple Silicon (MPS), CPU
pip install "vicflow[preview]" # adds matplotlib, for the live window of `vicflow preview`
```

The extras combine: `pip install "vicflow[torch,preview]"`.

## Dependencies

| Package | Needed for | Oldest version tested |
|---|---|---|
| NumPy | always | 2.0.2 |
| pypng | always (reading and writing PNGs) | |
| PyTorch | the `torch` backend (GPU) | 2.14 |
| matplotlib | `vicflow preview` | 3.8 |

The NumPy backend works alone: PyTorch is optional.

## NVIDIA GPUs with an older driver

The PyTorch wheels on PyPI need CUDA 13, that is an NVIDIA driver 580 or
later. With an older driver (CUDA 12.x), install PyTorch from PyTorch's own
index first, then vicflow:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install vicflow
```

The fused advection kernel on NVIDIA GPUs uses [Triton](https://triton-lang.org),
which comes with the Linux wheels of PyTorch. AMD GPUs (ROCm) should work
through Triton too, but are untested.

## Apple Silicon

The PyTorch wheels for macOS include the MPS backend: `pip install
"vicflow[torch]"` is enough. vicflow compiles its Metal kernel at start-up.
MPS has no float64: runs on it are in float32.

## Checking the installation

```bash
vicflow --version
vicflow list          # recipes, palettes and kinds of scene block
```

To see which device and fused kernel the PyTorch backend picks:

```python
from vicflow import Grid, Simulation
import numpy as np

grid = Grid.square(64)
sim = Simulation(grid, np.zeros(grid.shape), viscosity=1e-4, dt=0.01, backend="torch")
print(sim.device, sim.fused_kernel)  # e.g. "mps metal", "cuda:0 triton"
```

`sim.fused_kernel` is `None` on the CPU, or when no fused kernel could be
built: the run still works, with plain PyTorch operations, about 20 times
slower, and a warning says so. `Simulation(..., fused_kernel=False)` turns
it off on purpose (the reference path, to compare). `vicflow run` records
the device and kernel in each run directory.

The next page runs a [first simulation](quickstart.md).

## From source

vicflow is developed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/petitquentin/vicflow
cd vicflow
uv sync          # creates .venv with vicflow, PyTorch and the test tools
uv run pytest
```

See [Development](../development.md).
