"""Time one simulation step for several backends and grid sizes.

    python benchmarks/step_time.py                       # every available backend
    python benchmarks/step_time.py --sizes 1024 4096 --configs torch:cuda

A config is ``numpy`` or ``torch:<device>`` (cpu, cuda, mps), optionally
followed by ``:pytorch`` to disable the fused native advection kernel, e.g.
``torch:cuda:pytorch``. Unavailable devices are skipped with a message. NumPy
runs in float64 and is skipped for grids larger than --numpy-max; torch runs
in float32. The table header tells which advection path each column used.
Prints milliseconds per step, and million grid nodes updated per second.
``--density`` adds a density field (a second advected field, and buoyancy),
``--color`` adds three color channels (three more advected and diffused
fields), ``--limiter`` sets the M4' limiter.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time

import numpy as np

from vicflow import Grid, Simulation


def smooth_random_vorticity(n: int, k0: float = 6.0, peak: float = 60.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    k = np.fft.fftfreq(n, 1 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kk = np.hypot(kx, ky)
    w = np.real(
        np.fft.ifft2(
            (kk / k0) ** 2 * np.exp(-((kk / k0) ** 2)) * np.exp(2j * np.pi * rng.random((n, n)))
        )
    )
    w -= w.mean()
    return peak * w / np.abs(w).max()


def available_devices() -> list[str]:
    devices = ["numpy"]
    try:
        import torch
    except ImportError:
        return devices
    devices.append("torch:cpu")
    if torch.cuda.is_available():
        devices.append("torch:cuda")
    if torch.backends.mps.is_available():
        devices.append("torch:mps")
    return devices


def parse(config: str) -> tuple[str, str | None, bool]:
    """'torch:cuda:pytorch' -> ('torch', 'cuda', fused=False)."""
    parts = config.split(":")
    valid = (parts == ["numpy"]) or (
        parts[0] == "torch"
        and len(parts) in (2, 3)
        and parts[1] in ("cpu", "cuda", "mps")
        and parts[2:] in ([], ["pytorch"])
    )
    if not valid:
        raise SystemExit(f"invalid config {config!r}: numpy, or torch:<cpu|cuda|mps>[:pytorch]")
    backend, device, path = (parts + [None, None])[:3]
    return backend, device, path != "pytorch"


def synchronizer(device: str | None):
    if device == "cuda":
        import torch

        return torch.cuda.synchronize
    if device == "mps":
        import torch

        return torch.mps.synchronize
    return lambda: None


def make_simulation(
    config: str,
    n: int,
    time_order: int,
    density: bool = False,
    color: bool = False,
    limiter: str = "none",
) -> Simulation:
    backend, device, fused = parse(config)
    grid = Grid.square(n)
    kwargs = {}
    if density:
        _, y = grid.coords()
        kwargs["density"] = np.tanh((y - 0.5) / (3 * grid.h))  # a sharp interface
    if color:
        x, y = grid.coords()
        stripes = [np.sin(2 * np.pi * k * (x + 0.3 * y)) > 0 for k in (2, 3, 5)]
        kwargs["color"] = np.stack(stripes).astype(float)  # sharp edges
    sim = Simulation(
        grid,
        smooth_random_vorticity(n),
        viscosity=1e-5,
        dt=0.5 / n,  # about one cell per step
        time_order=time_order,
        backend=backend,
        device=device,
        limiter=limiter,
        **kwargs,
    )
    if backend == "torch" and not fused:
        sim.backend.use_fused_kernel = False
    return sim


def describe(config: str) -> str:
    """Column label: config plus the advection path actually used."""
    sim = make_simulation(config, 16, 1)
    if sim.backend.name == "numpy":
        return "numpy f64"
    b = sim.backend
    path = b.fused_kernel_name if b.use_fused_kernel else "pytorch"
    return f"{b.device.type} {path}"


def time_step(config: str, n: int, seconds: float, time_order: int, **options) -> float:
    sim = make_simulation(config, n, time_order, **options)
    sync = synchronizer(parse(config)[1])
    sim.run(3)  # warm-up: allocations, kernel compilation
    sync()
    steps, t0 = 0, time.perf_counter()
    while True:
        sim.step()
        steps += 1
        if steps % 5 == 0 or n >= 2048:
            sync()
            if time.perf_counter() - t0 >= seconds:
                break
    sync()
    return (time.perf_counter() - t0) / steps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--configs", nargs="+", default=None, help="default: all available")
    ap.add_argument("--seconds", type=float, default=2.0, help="minimum timing per case")
    ap.add_argument("--numpy-max", type=int, default=1024)
    ap.add_argument("--time-order", type=int, default=1, choices=[1, 2])
    ap.add_argument("--density", action="store_true", help="add a density field")
    ap.add_argument("--color", action="store_true", help="add three color channels")
    ap.add_argument("--limiter", default="none", choices=["none", "scalars", "all"])
    args = ap.parse_args()
    options = {"density": args.density, "color": args.color, "limiter": args.limiter}

    available = available_devices()
    configs = []
    for c in args.configs or available:
        parse(c)  # exits on a malformed config
        if ":".join(c.split(":")[:2]) in available:
            configs.append(c)
        else:
            print(f"# skipping {c}: not available here", file=sys.stderr)
    print(
        f"# {platform.node()} {platform.machine()}, time_order={args.time_order}, "
        f"density={args.density}, color={args.color}, limiter={args.limiter}"
    )
    try:
        import torch

        line = f"# torch {torch.__version__}"
        if any(parse(c)[1] == "cuda" for c in configs):
            line += f", {torch.cuda.get_device_name(0)}"
        try:
            import triton

            line += f", triton {triton.__version__}"
        except ImportError:
            pass
        print(line)
    except ImportError:
        pass
    labels = [describe(c) for c in configs]
    print(f"{'n':>6} | " + " | ".join(f"{c:>18}" for c in labels) + "   (ms/step, Mnodes/s)")
    for n in args.sizes:
        cells = []
        for c in configs:
            if c == "numpy" and n > args.numpy_max:
                cells.append(f"{'-':>18}")
                continue
            dt = time_step(c, n, args.seconds, args.time_order, **options)
            cells.append(f"{dt * 1e3:9.2f} {n * n / dt / 1e6:8.1f}")
        print(f"{n:6d} | " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
