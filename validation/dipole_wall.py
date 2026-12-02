"""Normal collision of a vortex dipole with a no-slip wall, against Clercx & Bruneau (2006).

H.J.H. Clercx and C.-H. Bruneau, "The normal and oblique collision of a dipole
with a no-slip boundary", Computers & Fluids 35 (2006) 245-279. Their Table 2
gives the first two maxima of the enstrophy, a sensitive measure of the
vorticity the wall creates. Their domain [-1, 1]^2 maps to vicflow's [0, 1]^2:
lengths / 2 with velocities kept, so vorticity x 2, time / 2 and viscosity / 2,
while the energy is / 4 and the enstrophy is unchanged. Times and values
below are in their units.

    python validation/dipole_wall.py --re 1250 --n 2048 [--frames out_dir]

Results (2026-12, CUDA float32, n = 2048, time_order = 2, dt = h / 4):

    Re    first max: vicflow / CB06 spectral      second max: vicflow / CB06
    625     940.9 at 0.3711 /  933.6 at 0.3711       304.6 at 0.6504 /  305.2 at 0.6479
    1250   1919   at 0.3408 / 1899   at 0.3414       723.4 at 0.6182 /  725.3 at 0.6162
    2500   3358   at 0.3281 / 3313   at 0.3279      1353   at 0.6084 / 1418   at 0.6089

vic2d's wall treatment, which vicflow reproduces, is within about 1 % of the
spectral reference for the first collision at moderate Reynolds numbers.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from vicflow import Grid, Simulation

# Table 2 of Clercx & Bruneau (2006), pseudospectral runs: (t1, max1, t2, max2)
CB06 = {
    625: (0.3711, 933.6, 0.6479, 305.2),
    1250: (0.3414, 1899, 0.6162, 725.3),
    2500: (0.3279, 3313, 0.6089, 1418),
    5000: (0.3234, 5536, 0.6035, 3733),
}
OMEGA_E = 299.528385375226  # their monopole amplitude, chosen so that E(0) = 2


def dipole(grid: Grid) -> np.ndarray:
    """Two shielded monopoles at (0, +-0.1), radius 0.1, in their units, moving towards x = 1."""
    x, y = grid.coords()
    r0, we = 0.05, 2 * OMEGA_E

    def monopole(xc, yc, sign):
        r2 = ((x - xc) ** 2 + (y - yc) ** 2) / r0**2
        return sign * we * (1 - r2) * np.exp(-r2)

    return monopole(0.5, 0.55, 1) + monopole(0.5, 0.45, -1)


def trapezoid_mean(e) -> float:
    """Mean over the unit square of a field on a walled grid (trapezoidal rule)."""
    e = e[1:-1].sum(0) + 0.5 * (e[0] + e[-1])
    n = e.shape[0] - 1
    return float(e[1:-1].sum() + 0.5 * (e[0] + e[-1])) / n**2


def write_png(path: Path, w: np.ndarray, scale: float = 300.0) -> None:
    """Vorticity as an 8-bit RGB image: blue < 0 < red, with tanh contrast."""
    t = np.tanh(w / scale)[:, ::-1].T[..., None]  # rows top-down, x to the right
    neg, mid, pos = (np.array(c) for c in ([0.05, 0.2, 0.55], [0.97, 0.96, 0.93], [0.6, 0.05, 0.1]))
    a = np.abs(t) ** 0.7
    rgb = np.clip(np.where(t < 0, mid + (neg - mid) * a, mid + (pos - mid) * a), 0, 1) * 255
    rgb = rgb.astype(np.uint8)
    h, wd, _ = rgb.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in rgb)

    def chunk(kind, data):
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", wd, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6))
    path.write_bytes(png + chunk(b"IEND", b""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--re", type=int, default=1250, choices=sorted(CB06))
    ap.add_argument("--n", type=int, default=1024, help="cells per side")
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--tend", type=float, default=0.8, help="end time, their units")
    ap.add_argument("--frames", type=Path, help="write 10 vorticity images here")
    args = ap.parse_args()

    grid = Grid.square(args.n, "wall")
    dt = grid.h / 4  # half a cell per step at the peak speed, about 2
    sim = Simulation(
        grid, dipole(grid), viscosity=0.5 / args.re, dt=dt, time_order=2, backend=args.backend
    )
    print(
        f"E(0) = {4 * sim.kinetic_energy():.4f} (2), "
        f"enstrophy(0) = {0.5 * trapezoid_mean(sim.vorticity**2):.1f} (800)"
    )
    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=True)
    steps = int(round(args.tend / 2 / dt))
    t, z = [], []
    for k in range(1, steps + 1):
        sim.step()
        if k % 4 == 0:
            t.append(2 * sim.time)
            z.append(0.5 * trapezoid_mean(sim.vorticity**2))
        if args.frames and k % (steps // 10) == 0:
            write_png(args.frames / f"vort_{2 * sim.time:.2f}.png", sim.to_numpy(sim.vorticity))

    peaks = [i for i in range(1, len(z) - 1) if z[i - 1] < z[i] >= z[i + 1]][:2]
    ref = CB06[args.re]
    for j, i in enumerate(peaks):
        t_ref, z_ref = ref[2 * j], ref[2 * j + 1]
        print(
            f"max {j + 1}: {z[i]:7.1f} at t = {t[i]:.4f}   CB06: {z_ref:7.1f} at t = {t_ref:.4f}"
            f"   ({z[i] / z_ref - 1:+.1%})"
        )


if __name__ == "__main__":
    main()
