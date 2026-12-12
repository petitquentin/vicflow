"""Mark Stock's recipe for his buoyant color images (run27/run19 on markjstock.org/vic2d):
hundreds of thin horizontal color stripes, density = stretched luminance of the color
(so some layers are stable, some unstable), walls all round, vic2d's gravity (bright rises)."""

import sys
import time
from pathlib import Path

import numpy as np

from vicflow import Grid, Simulation
from vicflow.image import write_image

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
nu = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6
frames = int(sys.argv[3]) if len(sys.argv) > 3 else 6  # 250 steps each
# order 1 (vic2d's frozen velocity) blows up at a side wall at 8192^2 with this dt (t ~ 1.75)
order = int(sys.argv[4]) if len(sys.argv) > 4 else 2
out = Path(__file__).parent
rng = np.random.default_rng(19)
grid = Grid.square(n, "wall")
nx, ny = grid.shape

# stripes 1 to 12 px thick (at 1024), colors from a random walk around a red palette
anchors = np.array(
    [
        [0.55, 0.42, 0.36],
        [0.30, 0.08, 0.10],
        [0.85, 0.15, 0.18],
        [0.60, 0.06, 0.10],
        [0.16, 0.08, 0.08],
        [0.45, 0.30, 0.32],
    ]
)  # top to bottom
rows = np.zeros((ny, 3))
j = 0
while j < ny:
    w = int(rng.integers(1, 13) * n / 1024) or 1
    s = j / ny * (len(anchors) - 1)
    k = min(int(s), len(anchors) - 2)
    base = anchors[k] + (s - k) * (anchors[k + 1] - anchors[k])
    rows[j : j + w] = np.clip(base * (1 + 0.15 * rng.standard_normal()), 0, 1)
    j += w
rows = rows[::-1]  # anchors listed top to bottom; iy = 0 is the bottom
color = np.broadcast_to(rows.T[:, None, :], (3, nx, ny)).copy()

lum = 0.3 * color[0] + 0.6 * color[1] + 0.1 * color[2]
density = np.clip(4 * (lum - lum.mean()), -1, 1)  # like the "bwspread" images
density += 1e-3 * rng.standard_normal(grid.shape)  # seeds the instability

sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=nu,
    dt=4.0 / 1024,  # the same physical dt at every size, like vic2d's -cn: ~20 cells/step at 8192
    density=density,
    density_diffusivity=nu,
    color=color,
    color_diffusivity=nu,
    buoyancy=1.0,
    gravity=(0.0, 1.0),  # vic2d: positive (bright) rises
    limiter="scalars",
    time_order=order,
    backend="torch",
)
write_image(out / f"stripes_{n}_0000.png", sim.color)
t0 = time.time()
for frame in range(1, frames + 1):
    sim.run(250)
    if not sim.max_speed() < 5:  # far above what the buoyancy can drive: a blow-up
        sys.exit(f"blow-up at t={sim.time:.2f}: max|u|={sim.max_speed():.3g}")
    write_image(out / f"stripes_{n}_{frame * 250:04d}.png", sim.color, bits=16)
    print(
        f"{time.time() - t0:.0f}s t={sim.time:.1f} max|u|={sim.max_speed():.3f} "
        f"cells/step={sim.max_speed() * sim.dt * n:.1f}",
        flush=True,
    )
