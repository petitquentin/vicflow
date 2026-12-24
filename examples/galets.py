"""Paint the stones of a run's ``pebbles`` obstacle over its images.

    python examples/galets.py runs/garden-20261217-111645        # every image folder
    python examples/galets.py RUN --images final --palette '#6e6a64,#8a857c,#3d3a37'
    python examples/galets.py RUN --shadow 0 --grain 0.2 --light -0.3 0.9

The run's scene places its stones with ``painters.py:pebbles`` (next to this
file) in its ``[obstacle]``.

The stones never move, so they are painted at render time: in the simulation
they keep the stripes they started with (whatever leaks from them into the
wakes is then the color of the incoming water), and here each image gets the
same stones, shaded as low domes, with a soft shadow on the water. The stones
are found again from the run's ``scene.json`` (the obstacle block's arguments
and seed), at the resolution of each image folder. Writes
``images/<name>-galets/`` next to each ``images/<name>/``, same bit depth.
Changing the look does not need the run again.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import painters  # noqa: E402

from vicflow.image import read_image, write_image  # noqa: E402
from vicflow.scenefile import _FIELD_KEYS, Scene, _grid  # noqa: E402

# grey and brown river stones
DEFAULT = ["#6e6a64", "#8a857c", "#4f5358", "#a39a8c", "#3d3a37", "#7d8580"]


def stones_of(run: Path):
    """The grid, and (x, y, r) of each stone, from the run's scene.json.

    Uses two helpers of vicflow.scenefile that are not part of its API (the
    grid of a scene and the seed of one of its blocks): the test
    tests/test_galets_example.py says when they change.
    """
    spec = json.loads((run / "scene.json").read_text())
    scene = Scene.from_dict(spec, base=run)
    blocks = scene.spec["obstacle"]
    block = next(b for b in blocks if b["kind"] == "python" and "pebbles" in b["function"])
    i = blocks.index(block)
    seed = scene._block_seed(block, _FIELD_KEYS["obstacle"], i)
    grid = _grid(scene.spec, scene.n)
    args = {k: block[k] for k in ("count", "radius", "box", "gap", "tries") if k in block}
    args = {
        "count": args.get("count", 24),
        "radius": args.get("radius", (0.006, 0.03)),
        "box": args.get("box", (0.15, 0.0, 0.7, 1.0)),
        "gap": args.get("gap", 0.012),
        "tries": args.get("tries", 4000),
    }
    return grid, painters._pebble_layout(grid, seed, **args)


def _rgb(color: str) -> np.ndarray:
    """``"#rrggbb"`` or ``"#rgb"`` as three floats in [0, 1]."""
    h = color.lstrip("#")
    h = "".join(c * 2 for c in h) if len(h) == 3 else h
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])


class _PixelGrid:
    """The pixels of an image downsampled k times, as a grid for painters._stamp."""

    def __init__(self, grid, shape, k):
        self.h = grid.h * k
        self.shape = shape
        self.nx, self.ny = shape
        self.bounded = grid.bounded


def paint(img, grid, stones, k, colors, light, grain, shadow):
    """``img`` (3, nx, ny) in [0, 1] with the stones painted over it."""
    pg = _PixelGrid(grid, img.shape[1:], k)
    shift = (
        0.5 * (k - 1) * grid.h
    )  # a pixel's center, in domain units, is this far from its first node
    edge = max(2 * grid.h, 1.2 * pg.h)
    out = img.copy()
    lx, ly = light
    ln = math.hypot(lx, ly) or 1.0
    for x, y, r in stones:
        rng = np.random.default_rng([int(abs(x) * 1e7), int(abs(y) * 1e7), int(r * 1e9)])
        base = _rgb(colors[rng.integers(len(colors))]) * (1 + 0.08 * rng.standard_normal())
        tilt = rng.uniform(0, 2 * np.pi)
        phase = rng.uniform(0, 2 * np.pi, 3)
        c = (x - shift, y - shift)
        if shadow > 0:  # a soft shadow on the water, away from the light
            sc = (c[0] - 0.22 * r * lx / ln, c[1] - 0.22 * r * ly / ln)
            soft = 0.45 * r
            hit = painters._stamp(
                pg,
                sc,
                1.05 * r + soft,
                lambda dx, dy, r=r, soft=soft: np.clip(
                    (1.05 * r + soft - np.hypot(dx, dy)) / (2 * soft), 0, 1
                ),
            )
            if hit is not None:
                idx, w = hit
                for ch in range(3):
                    out[ch][idx] *= 1 - shadow * w
        hit = painters._stamp(
            pg,
            c,
            r + edge,
            lambda dx, dy, r=r, base=base, tilt=tilt, phase=phase: painters.stone_rgba(
                dx, dy, r, base, light=light, grain=grain, edge=edge, tilt=tilt, phase=phase
            ),
        )
        if hit is None:
            continue
        idx, (rgb, alpha) = hit
        for ch in range(3):
            out[ch][idx] = out[ch][idx] * (1 - alpha) + rgb[ch] * alpha
    return out


def bits_of(path: Path) -> int:
    with open(path, "rb") as f:
        head = f.read(25)
    return 16 if head[24] == 16 else 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--images", nargs="*", help="image folders (default: every one)")
    ap.add_argument(
        "--palette", help="stone colors, comma-separated hex (default: greys and browns)"
    )
    ap.add_argument("--light", type=float, nargs=2, default=(-0.55, 0.65), metavar=("X", "Y"))
    ap.add_argument("--grain", type=float, default=0.12)
    ap.add_argument(
        "--shadow", type=float, default=0.3, help="darkening under the shadows (0: none)"
    )
    ap.add_argument("--frames", nargs="*", type=int, help="only these frame numbers")
    args = ap.parse_args()

    run = args.run
    grid, stones = stones_of(run)
    colors = args.palette.split(",") if args.palette else DEFAULT
    names = args.images or sorted(
        d.name for d in (run / "images").iterdir() if d.is_dir() and not d.name.endswith("-galets")
    )
    print(f"{run.name}: {len(stones)} stones, grid {grid.shape}")
    for name in names:
        src, dst = run / "images" / name, run / "images" / f"{name}-galets"
        dst.mkdir(exist_ok=True)
        files = sorted(src.glob("*.png"))
        if args.frames is not None:
            files = [f for f in files if int(f.stem.rsplit("_", 1)[1]) in args.frames]
        for f in files:
            img = read_image(f)[:3]
            k = max(1, round(grid.shape[0] / img.shape[1]))
            out = paint(img, grid, stones, k, colors, tuple(args.light), args.grain, args.shadow)
            write_image(dst / f.name, out, bits=bits_of(f))
        print(f"  {name}: {len(files)} images -> {dst.relative_to(run)}")


if __name__ == "__main__":
    main()
