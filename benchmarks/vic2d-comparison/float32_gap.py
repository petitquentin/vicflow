"""Why vicflow and vic2d differ by 2.4 % of max |w| at 4096^2: vic2d's float32 positions.

Final vorticity of several vicflow variants vs vic2d's raw fields, after STEPS steps.
DIR holds the inputs of gen_inputs.py (temp.png, color.png) and raw/raw_NNNNNN.bin, written by
vic2d built with vic2d-raw-dump.patch and run with VIC2D_RAW=1 (the command of README.md,
N = 512 to 4096): float32 arrays w, rho, r, g, b, u, v of shape (N + 1, N + 1).

Usage: python float32_gap.py DIR N STEPS [--no-torch]
Variants: f64 (NumPy float64, the reference), f64+f32pos (the same with vic2d's float32
departure positions in domain units), torch32 (torch CPU float32, vicflow's own float32).
Prints max |dw| / max |w| (and rms / max |w|) for each pair, and where the largest is.
"""

import sys
from pathlib import Path

import numpy as np

import vicflow.advect as _adv
from vicflow import Grid, Simulation
from vicflow.image import read_color, read_image

d, n, steps = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
dt = 50 / n
grid = Grid.square(n, "wall")
rho0 = -1 + 2 * read_image(d / "temp.png")[0] * 65535 / 65534
color0 = read_color(d / "color.png")
_bt = _adv.backtrace_rk4


def backtrace_f32(u, v, dt, h, *args, **kwargs):
    """vic2d's departure points: domain units in float32, then nm1 * x in float32."""
    px, py = _bt(u, v, dt, h, *args, **kwargs)
    nx, ny = u.shape
    f, nm1 = np.float32, max(nx, ny) - 1
    x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij")
    dx = f(1.0) / f(nm1)
    out = []
    for p, node in ((px, x), (py, y)):
        phys = (node.astype(f) * dx - ((node - p) * h).astype(f)).astype(f)
        out.append((phys * f(nm1)).astype(float))
    return out[0], out[1]


def run(backend="numpy", dtype=np.float64, f32pos=False):
    _adv.backtrace_rk4 = backtrace_f32 if f32pos else _bt
    sim = Simulation(
        grid,
        np.zeros(grid.shape),
        viscosity=1e-8,
        dt=dt,
        density=rho0,
        density_diffusivity=1e-8,
        color=color0,
        color_diffusivity=1e-8,
        buoyancy=1.0,
        gravity=(0.0, 1.0),
        time_order=1,
        limiter="none",
        vic2d_mean_flow=True,
        backend=backend,
        dtype=dtype,
    )
    sim.run(steps)
    _adv.backtrace_rk4 = _bt
    return sim.to_numpy(sim.vorticity).astype(np.float64)


fields = {}
raw = d / "raw" / f"raw_{steps:06d}.bin"
if raw.exists():
    fields["vic2d"] = (
        np.fromfile(raw, dtype=np.float32).astype(np.float64)[: (n + 1) ** 2].reshape(n + 1, n + 1)
    )
fields["f64"] = run()
fields["f64+f32pos"] = run(f32pos=True)
if "--no-torch" not in sys.argv:
    import torch

    torch.set_num_threads(8)
    fields["torch32"] = run("torch", np.float32)
ref = fields["f64"]
scale = np.abs(ref).max()
print(
    f"n={n} steps={steps} max|w| f64 {scale:.4g}"
    + (f", vic2d {np.abs(fields['vic2d']).max():.4g}" if "vic2d" in fields else "")
)
for a, b in [("f64", "vic2d"), ("f64+f32pos", "vic2d"), ("f64", "f64+f32pos"), ("f64", "torch32")]:
    if a in fields and b in fields:
        dw = fields[a] - fields[b]
        i = np.unravel_index(np.argmax(np.abs(dw)), dw.shape)
        print(
            f"  {a:>10} - {b:<10}: max {np.abs(dw).max() / scale:.2e}  "
            f"rms {np.sqrt((dw**2).mean()) / scale:.2e}  at {tuple(int(t) for t in i)}"
        )
