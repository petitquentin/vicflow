"""Particle trails in decaying turbulence.

    python examples/particles.py --n 1024 --count 200000 --palette ember --out frames/

Heavy particles (response time --tau) are released at random, colored by
their starting height along the palette, and draw their paths into a fading
image; the eddies wind the colors together and fling the particles out of
their cores into thin filaments. Writes 16-bit PNG frames of
the trails, evenly spaced in time.
"""

import argparse
from pathlib import Path

from vicflow import Simulation, palettes, recipes
from vicflow.image import write_image
from vicflow.particles import Particles, Trails, uniform

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--n", type=int, default=1024, help="cells along each side")
ap.add_argument("--count", type=int, default=200_000, help="number of particles")
ap.add_argument("--tau", type=float, default=0.02, help="response time (0: tracers)")
ap.add_argument("--palette", default="ember", help=f"one of {palettes.names()}")
ap.add_argument("--fade", type=float, default=30.0, help="draws to fade by 1/e")
ap.add_argument("--until", type=float, default=4.0)
ap.add_argument("--frames", type=int, default=40)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
ap.add_argument("--out", type=Path, default=Path("particles"))
args = ap.parse_args()

scene = recipes.turbulence(args.n, seed=args.seed)
grid = scene["grid"]
start = uniform(grid, args.count, seed=args.seed + 1)
colors = palettes.get(args.palette)(start[:, 1] / (grid.ny * grid.h)).T  # (count, 3)
particles = Particles(start, tau=args.tau, color=colors)
sim = Simulation(**scene, particles=particles, backend=args.backend)
trails = Trails(sim, fade=args.fade)

draws_per_frame = 10
interval = args.until / args.frames
args.out.mkdir(parents=True, exist_ok=True)
for k in sim.frames(interval / draws_per_frame, until=args.until):
    trails.draw()
    if k % draws_per_frame == 0:
        frame = k // draws_per_frame
        write_image(args.out / f"particles{args.n}_{frame:03d}.png", trails.image, bits=16)
        print(f"t = {sim.time:.2f}, {sim.step_count} steps", flush=True)
