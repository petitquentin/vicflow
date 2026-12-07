"""Flow past a circular cylinder at Re = 140: shedding frequency and drag.

A cylinder of diameter D = 0.05 sits at (0.2, 0.25) in an open box of
1 x 0.5 (4 D upstream, 16 D downstream, 5 D on each side), in a uniform
stream U = 1. The box is open on all sides: the velocity is that of the
unbounded plane, with no blockage. The obstacle is penalized (``obstacle=``)
with an edge smoothed over one cell each way. A small vortex added at
t = 0.3 starts the shedding early. Forces come from
``Simulation.obstacle_impulse`` (the mean drag is its change over the second
half of the run divided by the time); the Strouhal number from the period of
the lift, each step's change of the impulse over its length.

    python validation/cylinder_wake.py --n 1024 [--re 140] [--until 8]

Reference values at Re = 140: St = 0.2175 - 5.1064 / Re = 0.181 (Williamson
1988, "Defining a universal and continuous Strouhal-Reynolds number
relationship for the laminar vortex shedding of a circular cylinder", Phys.
Fluids 31, 2742, fit to experiments for 49 < Re < 178); mean drag
coefficient 1.33-1.35 between Re = 100 and 200 in two-dimensional
simulations (Henderson 1995, "Details of the drag curve near the onset of
vortex shedding", Phys. Fluids 7, 2102: 1.35 at Re = 100, 1.34 at 200; the
exact value at 140 was not checked here).

Results (2026-12-07, Apple M5 Max, MPS float32, courant = 0.5, to t = 8,
i.e. 160 D / U):

    n      D / h   steps    Cd      St
    512    26      11323    1.401   0.171
    1024   51      22527    1.350   0.179
    2048   102     44949    1.331   0.182

Both converge to the reference values (St within 0.6 % of Williamson's
fit at the finest grid).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from vicflow import Grid, Simulation

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--n", type=int, default=1024, help="cells along x (the box is n x n/2)")
ap.add_argument("--re", type=float, default=140.0)
ap.add_argument("--until", type=float, default=8.0, help="end time (D / U = 0.05)")
ap.add_argument("--courant", type=float, default=0.5)
ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
ap.add_argument("--save", default=None, help="write the force history to this .npz")
args = ap.parse_args()

D, U = 0.05, 1.0
grid = Grid(args.n, args.n // 2, "open", "open")
x, y = grid.coords()
cx, cy = 0.2, grid.ny * grid.h / 2
chi = np.clip(0.5 - (np.hypot(x - cx, y - cy) - D / 2) / (2 * grid.h), 0, 1)
sim = Simulation(
    grid,
    np.zeros(grid.shape),
    viscosity=U * D / args.re,
    dt=0.5 * grid.h / U,
    courant=args.courant,
    freestream=(U, 0.0),
    obstacle=chi,
    backend=args.backend,
)
kick = 20 * np.exp(-((x - cx - 0.06) ** 2 + (y - cy - 0.02) ** 2) / 0.01**2)

t, px, py = [0.0], [0.0], [0.0]
start = time.time()
kicked = False
while sim.time < args.until:
    sim.step()
    if not kicked and sim.time > 0.3:
        sim.vorticity = sim.to_numpy(sim.vorticity) + kick
        kicked = True
    p = sim.obstacle_impulse()
    t.append(sim.time)
    px.append(p[0])
    py.append(p[1])
t, px, py = np.array(t), np.array(px), np.array(py)
# each step's force (for the lift's period), and the impulse at the start of the average
dt = np.diff(t)
t, cd, cl = t[1:], 2 * np.diff(px) / dt / (U**2 * D), 2 * np.diff(py) / dt / (U**2 * D)
half = np.searchsorted(t, args.until / 2)
mean_cd = 2 * (px[-1] - px[half]) / (t[-1] - t[half - 1]) / (U**2 * D)

late = t > args.until / 2
s = np.sign(cl[late])
up = t[late][1:][(s[1:] > 0) & (s[:-1] <= 0)]  # upward zero crossings of the lift
strouhal = (len(up) - 1) / (up[-1] - up[0]) * D / U if len(up) > 2 else float("nan")
print(
    f"n = {args.n} (D/h = {D / grid.h:.0f}), Re = {args.re:g}: {sim.step_count} steps in "
    f"{time.time() - start:.0f} s; Cd = {mean_cd:.3f}, "
    f"Cl amplitude = {0.5 * np.ptp(cl[late]):.3f}, St = {strouhal:.4f} "
    f"(Williamson: {0.2175 - 5.1064 / args.re:.4f})"
)
if args.save:
    np.savez(args.save, t=t, cd=cd, cl=cl)
