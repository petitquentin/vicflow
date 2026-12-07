"""A von Karman vortex street: color bands flowing past a cylinder in an open box.

    python examples/cylinder.py --n 1024 --re 1000 --palette ocean --out frames/

The box is open on all sides and the stream flows in from the left: the
color bands on the left edge keep feeding in, and the wake leaves on the
right. Writes 16-bit PNG frames, evenly spaced in time.
"""

import argparse
from pathlib import Path

import numpy as np

from vicflow import Grid, Simulation, palettes, scenes
from vicflow.image import write_image

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--n", type=int, default=1024, help="cells along x (the box is n x n/2)")
ap.add_argument("--re", type=float, default=1000.0, help="Reynolds number of the cylinder")
ap.add_argument("--palette", default="ocean", help=f"one of {palettes.names()}")
ap.add_argument("--bands", type=int, default=16)
ap.add_argument("--until", type=float, default=6.0)
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
ap.add_argument("--out", type=Path, default=Path("cylinder"))
args = ap.parse_args()

diameter, speed = 0.05, 1.0
grid = Grid(args.n, args.n // 2, "open", "open")
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=speed * diameter / args.re,
    dt=0.5 * grid.h / speed,
    courant=1.0,
    freestream=(speed, 0.0),
    obstacle=scenes.disk(grid, (0.2, grid.ny * grid.h / 2), diameter / 2),
    color=scenes.bands(grid, args.palette, count=args.bands),
    color_diffusivity=1e-6,
    backend=args.backend,
)
# a small push off the axis, so that the street starts at once
x, y = grid.coords()
sim.vorticity = 20 * np.exp(-((x - 0.26) ** 2 + (y - grid.ny * grid.h / 2 - 0.02) ** 2) / 1e-4)

args.out.mkdir(parents=True, exist_ok=True)
for frame in sim.frames(args.until / args.frames, until=args.until):
    write_image(args.out / f"cylinder{args.n}_{frame:03d}.png", sim.color, bits=16)
    print(f"t = {sim.time:.2f}, {sim.step_count} steps", flush=True)
