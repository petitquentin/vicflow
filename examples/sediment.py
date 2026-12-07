"""Settling-driven convection: a layer of heavy particles falls through still fluid.

    python examples/sediment.py --n 1024 --count 400000 --out frames/

The particles drag the fluid down with them (``mass``): the layer's lower
edge breaks into fingers that plunge as particle-laden plumes, much like a
heavy fluid over a light one, while each particle also falls through the
fluid at its own settling speed. Colors follow the starting height; frames
are the particles' trails.
"""

import argparse
from pathlib import Path

import numpy as np

from vicflow import Grid, Simulation, palettes
from vicflow.image import write_image
from vicflow.particles import Particles, Trails, uniform

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--n", type=int, default=1024, help="cells across the box")
ap.add_argument("--count", type=int, default=400_000)
ap.add_argument("--loading", type=float, default=2.0, help="the layer's weight (density units)")
ap.add_argument("--palette", default="dusk", help=f"one of {palettes.names()}")
ap.add_argument("--until", type=float, default=3.0)
ap.add_argument("--frames", type=int, default=30)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
ap.add_argument("--out", type=Path, default=Path("sediment"))
args = ap.parse_args()

grid = Grid(args.n, args.n, "periodic", "wall")
tau, settling = 0.002, 0.02
# a layer between y = 0.7 and 0.9: its weight per unit area is loading x thickness
start = uniform(grid, args.count, seed=args.seed) * [1.0, 0.2] + [0.0, 0.7]
colors = palettes.get(args.palette)((start[:, 1] - 0.7) / 0.2).T
rng = np.random.default_rng(args.seed)
start[:, 1] += 0.002 * rng.standard_normal(args.count)  # a little disorder
mass = args.loading * 0.2 * tau / settling / args.count  # each particle's share
particles = Particles(start, tau=tau, settling=settling, mass=mass, color=colors)
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=1e-3 * grid.h,
    dt=2e-3,
    courant=2.0,
    particles=particles,
    backend=args.backend,
)
trails = Trails(sim, fade=15)

draws = 5
args.out.mkdir(parents=True, exist_ok=True)
for k in sim.frames(args.until / args.frames / draws, until=args.until):
    trails.draw(speed_power=0.0, strength=0.3)
    if k % draws == 0:
        write_image(args.out / f"sediment{args.n}_{k // draws:03d}.png", trails.image, bits=16)
        print(
            f"t = {sim.time:.2f}, {sim.step_count} steps, max speed {sim.max_speed():.3f}",
            flush=True,
        )
