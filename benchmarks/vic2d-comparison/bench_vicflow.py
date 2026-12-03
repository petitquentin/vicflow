"""vicflow side of the benchmark: same inputs and scheme as the vic2d command.

Usage: python bench_vicflow.py N DEVICE STEPS THREADS [final_fields.npz]
"""

# ruff: noqa: E402  (the clock starts before the imports)

import json
import resource
import sys
import time

t_start = time.time()
import numpy as np
import torch

from vicflow import Grid, Simulation
from vicflow.image import read_color, read_image

n, device, steps, threads = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
save = sys.argv[5] if len(sys.argv) > 5 else None
torch.set_num_threads(threads)
grid = Grid.square(n, "wall")
rho = -1 + 2 * read_image("temp.png")[0] * 65535 / 65534  # vic2d's -tf scale
color = read_color("color.png")
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=1e-8,
    dt=50 / n,
    density=rho,
    diffusivity=1e-8,
    color=color,
    color_diffusivity=1e-8,
    buoyancy=1.0,
    gravity=(0.0, 1.0),
    time_order=1,
    limiter="none",
    backend="torch",
    device=device,
    dtype=np.float32,
)
sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
sync()
t_init = time.time() - t_start
times = []
for _ in range(steps):
    t0 = time.time()
    sim.step()
    sync()
    times.append(time.time() - t0)
t_total = time.time() - t_start
out = {
    "init_s": t_init,
    "total_s": t_total,
    "step_s_mean": float(np.mean(times[2:])),
    "step_s_first": times[0],
    "max_speed": sim.max_speed(),
    "threads": torch.get_num_threads(),
    "fused_kernel": getattr(sim.backend, "fused_kernel_name", None)
    if sim.backend.use_fused_kernel
    else None,
    # ru_maxrss is in KiB on Linux, in bytes on macOS
    "rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    / (2**30 if sys.platform == "darwin" else 2**20),
}
if device == "cuda":
    p = torch.cuda.get_device_properties(0)
    out |= {
        "gpu_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "sms": p.multi_processor_count,
    }
if save:  # final fields, float32, after the timing
    np.savez(
        save,
        vorticity=sim.to_numpy(sim.vorticity),
        density=sim.to_numpy(sim.density),
        color=sim.to_numpy(sim.color),
    )
print("RESULT " + json.dumps(out), flush=True)
