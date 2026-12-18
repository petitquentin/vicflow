"""vicflow side of the benchmark: same inputs and scheme as the vic2d command.

Reads temp.png and color.png from the current directory (``gen_inputs.py`` of
``../vic2d-comparison``), runs STEPS steps and prints one ``RESULT {json}`` line.

Usage: python bench_vicflow.py N STEPS [--backend numpy|torch] [--device cpu|mps]
           [--dtype float32|float64] [--threads T] [--no-fused] [--defaults] [--save F.npz]
"""

# ruff: noqa: E402  (the clock starts before the imports)

import time

t_start = time.time()
import argparse
import json
import resource
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("n", type=int)
p.add_argument("steps", type=int)
p.add_argument("--backend", default="torch", choices=["numpy", "torch"])
p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
p.add_argument("--threads", type=int, default=None)
p.add_argument("--no-fused", action="store_true", help="pure PyTorch path on the GPU")
p.add_argument("--defaults", action="store_true", help="vicflow's defaults: order 2, limiter")
p.add_argument("--save", default=None, help="write the final fields to this .npz")
a = p.parse_args()

torch = None
if a.backend == "torch":
    import torch

    if a.threads:
        torch.set_num_threads(a.threads)

from vicflow import Grid, Simulation
from vicflow.image import read_color, read_image

n = a.n
grid = Grid.square(n, "wall")
rho = -1 + 2 * read_image("temp.png")[0] * 65535 / 65534  # vic2d's -tf scale
color = read_color("color.png")
scheme = {} if a.defaults else {"time_order": 1, "limiter": "none"}
extra = {"device": a.device, "fused_kernel": not a.no_fused} if a.backend == "torch" else {}
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=1e-8,
    dt=50 / n,
    density=rho,
    density_diffusivity=1e-8,
    color=color,
    color_diffusivity=1e-8,
    buoyancy=1.0,
    gravity=(0.0, 1.0),
    backend=a.backend,
    dtype=np.dtype(a.dtype).type,
    **scheme,
    **extra,
)
mps = a.backend == "torch" and a.device == "mps"
sync = torch.mps.synchronize if mps else (lambda: None)
sync()
t_init = time.time() - t_start
times, gpu_driver, gpu_alloc = [], [], []
for _ in range(a.steps):
    t0 = time.time()
    sim.step()
    sync()
    times.append(time.time() - t0)
    if mps:
        gpu_driver.append(torch.mps.driver_allocated_memory())
        gpu_alloc.append(torch.mps.current_allocated_memory())
t_loop = time.time() - t_start - t_init
out = {
    "init_s": t_init,
    "loop_s": t_loop,
    "step_s": times,
    "t_final": sim.time,
    "max_speed": sim.max_speed(),
    "kinetic_energy": sim.kinetic_energy(),
    "backend": a.backend,
    "device": a.device if a.backend == "torch" else "cpu",
    "dtype": a.dtype,
    "threads": torch.get_num_threads() if torch else 1,
    "fused_kernel": getattr(sim, "fused_kernel", None),
    "scheme": "defaults" if a.defaults else "vic2d",
    "versions": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__ if torch else None,
    },
    # ru_maxrss is in bytes on macOS
    "rss_peak_gib_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30,
}
if mps:
    out |= {
        "gpu_driver_peak_gib": max(gpu_driver) / 2**30,
        "gpu_driver_mean_gib": float(np.mean(gpu_driver)) / 2**30,
        "gpu_alloc_peak_gib": max(gpu_alloc) / 2**30,
    }
if a.save:  # final fields, after the timing
    np.savez(
        a.save,
        vorticity=sim.to_numpy(sim.vorticity),
        density=sim.to_numpy(sim.density),
        color=sim.to_numpy(sim.color),
    )
print("RESULT " + json.dumps(out), flush=True)
