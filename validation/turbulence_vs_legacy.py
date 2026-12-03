"""Decaying 2D turbulence with vicflow and with the legacy vic2d, side by side.

    uv run python validation/turbulence_vs_legacy.py --vic2d ~/git/vic2d/build/vic2d --out OUT

Writes into OUT: the initial condition (ic.png), both runs (legacy/, vicflow/),
one comparison image per frame (legacy | vicflow | difference), overview.png
and metrics.txt. With the defaults (1024^2, 400 steps) vic2d takes about a
minute and the NumPy solver about 7 minutes on an Apple M5 (``--backend torch``:
seconds on a GPU, in float32).

Both codes start from the same 16-bit PNG, so their initial states are
identical. vicflow reproduces vic2d's discrete scheme, including the way it
sets the mean velocity (``vic2d_mean_flow=True``, set here); the remaining differences are
vic2d's iterative Poisson solve (MUDPACK stops at a ~4e-4 error) and float32
rounding, amplified by the chaotic flow.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import png

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from legacy import read_field  # noqa: E402

from vicflow import Grid, Simulation  # noqa: E402

VSCALE = 100.0  # vorticity range of the PNGs exchanged with vic2d: [-100, 100]
WSCALE = 40.0  # colour scale of the vorticity images
DSCALE = 10.0  # colour scale of the difference images


def make_initial_condition(path: Path, n: int, k0: float, peak: float, seed: int) -> None:
    """Smooth random vorticity peaked at wavenumber k0, as a vic2d input PNG."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, 1 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kk = np.hypot(kx, ky)
    spectrum = (kk / k0) ** 2 * np.exp(-((kk / k0) ** 2))
    w = np.real(np.fft.ifft2(spectrum * np.exp(2j * np.pi * rng.random((n, n)))))
    w -= w.mean()
    w *= peak / np.abs(w).max()
    w = np.pad(w, ((0, 1), (0, 1)), mode="wrap")  # vic2d: n + 1 nodes, last = first
    p = np.clip(np.rint((w + VSCALE) / (2 * VSCALE) * 65534), 0, 65535).astype(np.uint16)
    rows = np.flipud(p.T)
    with open(path, "wb") as f:
        png.Writer(rows.shape[1], rows.shape[0], greyscale=True, bitdepth=16).write(
            f, rows.tolist()
        )


def run_legacy(vic2d: Path, out: Path, ic: Path, args: argparse.Namespace) -> float:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(vic2d), "-x", str(args.n), "-y", str(args.n), "-px", "-py",
           "-dt", str(args.dt), "-vd", str(args.viscosity), "-vf", str(ic),
           "-vscale", str(VSCALE), "-vprint", "-16",
           "-step", str(args.steps), "-every", str(args.every), "-q"]  # fmt: skip
    t0 = time.perf_counter()
    with open(out / "stdout.log", "w") as so, open(out / "stderr.log", "w") as se:
        subprocess.run(cmd, cwd=out, stdout=so, stderr=se, check=True)
    return time.perf_counter() - t0


def run_vicflow(out: Path, ic: Path, args: argparse.Namespace) -> tuple[float, np.ndarray]:
    out.mkdir(parents=True, exist_ok=True)
    w0 = read_field(ic, -VSCALE, 2 * VSCALE)
    sim = Simulation(
        Grid.square(args.n),
        w0,
        viscosity=args.viscosity,
        dt=args.dt,
        backend=args.backend,
        vic2d_mean_flow=True,
        time_order=1,
        limiter="none",
    )
    energy = []
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        sim.step()
        energy.append(sim.kinetic_energy())
        if step % args.every == 0:
            np.save(out / f"vort_{step:06d}.npy", sim.to_numpy(sim.vorticity).astype(np.float32))
            print(f"  vicflow step {step}", flush=True)
    return time.perf_counter() - t0, np.array(energy)


def coolwarm(field: np.ndarray, scale: float) -> np.ndarray:
    """[ix, iy] field -> top-down uint8 RGB image, blue-white-red."""
    t = np.clip(np.flipud(field.T) / scale, -1, 1)[..., None]
    white, blue, red = (
        np.array([0.97, 0.97, 0.97]),
        np.array([0.23, 0.30, 0.75]),
        np.array([0.70, 0.02, 0.15]),
    )
    rgb = np.where(t < 0, white + (blue - white) * (-t), white + (red - white) * t)  # fmt: skip
    return np.rint(rgb * 255).astype(np.uint8)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    with open(path, "wb") as f:
        png.Writer(w, h, greyscale=False, bitdepth=8).write(f, rgb.reshape(h, -1).tolist())


def side_by_side(fields: list[tuple[np.ndarray, float]], gap: int = 8) -> np.ndarray:
    images = [coolwarm(f, s) for f, s in fields]
    spacer = np.full((images[0].shape[0], gap, 3), 255, np.uint8)
    parts = [images[0]]
    for img in images[1:]:
        parts += [spacer, img]
    return np.hstack(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--vic2d", type=Path, required=True, help="path to the vic2d binary")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--viscosity", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    ic = out / "ic.png"
    make_initial_condition(ic, args.n, k0=6.0, peak=60.0, seed=args.seed)
    print("running vic2d...", flush=True)
    t_legacy = run_legacy(args.vic2d.expanduser().resolve(), out / "legacy", ic, args)
    print(f"  done in {t_legacy:.0f} s\nrunning vicflow...", flush=True)
    t_vicflow, energy = run_vicflow(out / "vicflow", ic, args)
    print(f"  done in {t_vicflow:.0f} s")

    legacy_energy = np.loadtxt(out / "legacy" / "stat.dat")[:, 2]  # line k = after k + 1 steps
    lines = [
        f"vic2d {t_legacy:.0f} s, vicflow {t_vicflow:.0f} s, {args.n}^2, {args.steps} steps",
        f"{'step':>5} {'t':>5} | {'KE vic2d':>9} {'KE vicflow':>10} | "
        f"{'Z vic2d':>8} {'Z vicflow':>9} | {'rms diff':>8} {'rms w':>7} {'corr':>6}",
    ]
    rows = []
    for step in range(args.every, args.steps + 1, args.every):
        wl = read_field(out / "legacy" / f"vort_{step:06d}.png", -VSCALE, 2 * VSCALE)
        wv = np.load(out / "vicflow" / f"vort_{step:06d}.npy").astype(np.float64)
        diff = wv - wl
        lines.append(
            f"{step:5d} {step * args.dt:5.2f} | {legacy_energy[step - 1]:9.6f} "
            f"{energy[step - 1]:10.6f} | {0.5 * np.mean(wl**2):8.3f} {0.5 * np.mean(wv**2):9.3f} | "
            f"{np.sqrt(np.mean(diff**2)):8.3f} {np.sqrt(np.mean(wl**2)):7.3f} "
            f"{np.corrcoef(wl.ravel(), wv.ravel())[0, 1]:6.3f}"
        )
        panels = [(wl, WSCALE), (wv, WSCALE), (diff, DSCALE)]
        save_rgb(out / f"compare_{step:06d}.png", side_by_side(panels))
        small = [
            (f.reshape(args.n // 2, 2, args.n // 2, 2).mean(axis=(1, 3)), s) for f, s in panels
        ]
        rows.append(side_by_side(small))
    spacer = np.full((8, rows[0].shape[1], 3), 255, np.uint8)
    save_rgb(out / "overview.png", np.vstack([r for row in rows for r in (row, spacer)][:-1]))
    (out / "metrics.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"images in {out}")


if __name__ == "__main__":
    main()
