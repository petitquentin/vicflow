"""Render the example images of the documentation's gallery.

    python examples/gallery.py render --n 2048 --out gallery/
    python examples/gallery.py web gallery/*.png --out docs/assets/gallery/

``render`` runs each scene of ``examples/scenes/`` with the ``vicflow`` command
to the time shown in the gallery and copies that frame to ``<out>/<name>.png``
(as the scene writes it, 8 or 16 bits). The runs themselves stay in
``<out>/runs/``. Turbulent flows are chaotic: another device or resolution
gives a different image of the same flow, not the same pixels.

``web`` makes the files the documentation shows (it needs Pillow): a WebP at
most --size pixels along the longer side, opened when the image is clicked, and
a thumbnail of the same height for every image in ``thumbs/``.
"""

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

from vicflow.scenefile import Scene

SCENES = Path(__file__).parent / "scenes"


# name: (scene file, time of the image, field, settings for `vicflow run --set`)
# A setting may depend on n: the particle count follows the number of cells
# (200 000 at 1024 in the file), so that the trails are as dense at every n.
def particle_count(n: int) -> int:
    return round(200_000 * (n / 1024) ** 2)


GALLERY = {
    "stripes": ("stripes.toml", 6.0, "color", {}),
    "rayleigh-taylor": ("rayleigh_taylor.toml", 1.8, "color", {}),
    "particles": ("particles.toml", 1.8, "trails", {"particles.count": particle_count}),
    "marbling": ("marbling.toml", 3.3, "color", {}),
    "cylinder": ("cylinder.toml", 1.5, "color", {}),
}


def render(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (scene, until, field, settings) in GALLERY.items():
        if args.only and name not in args.only:
            continue
        run = args.out / "runs" / name
        if run.exists():
            shutil.rmtree(run)
        command = [sys.executable, "-m", "vicflow", "run", str(SCENES / scene)]
        command += ["--n", str(args.n), "--until", str(until), "--out", str(run), "--quiet"]
        for key, value in settings.items():
            value = value(args.n) if callable(value) else value
            command += ["--set", f"{key}={value}"]
        # write the first and the last frame only: encoding every frame takes longer
        # than the simulation at 2048 cells
        spec = Scene.from_file(SCENES / scene).spec
        last = math.floor(until / spec["run"]["interval"] + 1e-9)  # as the runner does
        for i in range(len(spec["images"])):
            command += ["--set", f"images.{i}.every={last}"]
        if spec.get("raw"):
            command += ["--set", f"raw.every={last}"]
        print(" ".join(command[2:]), flush=True)
        subprocess.run(command, check=True)
        frame = run / "images" / field / f"{field}_{last:05d}.png"
        shutil.copy(frame, args.out / f"{name}.png")
        print(f"{name}: {frame.name} -> {args.out / f'{name}.png'}", flush=True)


def web(args) -> None:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    thumbs = args.out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        image = Image.open(path).convert("RGB")
        if max(image.size) > args.size:
            image.thumbnail((args.size, args.size), Image.LANCZOS)
        image.save(args.out / f"{path.stem}.webp", quality=args.quality, method=6)
        if image.height > args.thumb_height:
            width = round(image.width * args.thumb_height / image.height)
            image = image.resize((width, args.thumb_height), Image.LANCZOS)
        image.save(thumbs / f"{path.stem}.webp", quality=args.thumb_quality, method=6)
        full, thumb = (d / f"{path.stem}.webp" for d in (args.out, thumbs))
        kib = [p.stat().st_size >> 10 for p in (full, thumb)]
        print(f"{path.stem}: {kib[0]} KiB, thumbnail {kib[1]} KiB")


ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
sub = ap.add_subparsers(dest="command", required=True)
p = sub.add_parser("render", help="run the scenes and keep the gallery's frame of each")
p.add_argument("--n", type=int, default=2048, help="cells along the longer side")
p.add_argument("--only", nargs="*", choices=list(GALLERY), help="render these images only")
p.add_argument("--out", type=Path, default=Path("gallery"))
p = sub.add_parser("web", help="WebP versions and thumbnails for the documentation")
p.add_argument("images", nargs="+", type=Path)
p.add_argument("--out", type=Path, default=Path("docs/assets/gallery"))
p.add_argument("--size", type=int, default=2560, help="largest side of the full image")
p.add_argument("--quality", type=int, default=80, help="WebP quality of the full image")
p.add_argument("--thumb-height", type=int, default=720, help="height of the thumbnail")
p.add_argument("--thumb-quality", type=int, default=75)
args = ap.parse_args()
render(args) if args.command == "render" else web(args)
