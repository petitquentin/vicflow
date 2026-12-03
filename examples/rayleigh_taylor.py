"""Rayleigh-Taylor instability painted with color bands.

    python examples/rayleigh_taylor.py --n 1024 --palette dusk --seed 1 --out frames/

Writes 16-bit PNG frames. Try a small --n first: the same seed starts the same
scene at every resolution.
"""

import argparse
from pathlib import Path

from vicflow import Simulation, palettes, recipes
from vicflow.image import write_image

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--n", type=int, default=1024, help="cells along the longer side")
ap.add_argument("--palette", default=None, help=f"one of {palettes.names()}")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--frames", type=int, default=6)
ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
ap.add_argument("--out", type=Path, default=Path("rayleigh_taylor"))
args = ap.parse_args()

options = {"palette": args.palette} if args.palette else {}
sim = Simulation(**recipes.rayleigh_taylor(args.n, seed=args.seed, **options), backend=args.backend)
steps = round(recipes.DURATIONS["rayleigh_taylor"] / sim.dt / args.frames)
args.out.mkdir(parents=True, exist_ok=True)
for frame in range(args.frames + 1):
    if frame:
        sim.run(steps)
    write_image(args.out / f"rayleigh_taylor{args.n}_{frame:03d}.png", sim.color, bits=16)
    print(f"t = {sim.time:.2f}, max speed {sim.max_speed():.3f}", flush=True)
